import json
import numpy as np
import pytest
from types import SimpleNamespace

from play_runtime.vision_score_scene import Scene, Target
from play_runtime.vision_score_run import ScoreRun


def test_learned_combat_choice_uses_only_confirmed_outcomes_and_reverses_with_score(tmp_path):
    frame = np.full((576,960,3),25,np.uint8)
    def result(folder,sign):
        path=folder/"score_rl"
        path.mkdir(parents=True)
        records=[]
        for i in range(18):
            for j,name in enumerate(("mouse_right","wait")):
                row=dict(source="score_policy",event="result",ack=True,captured=i*2+j,
                         session="train",action=name,screen="field",bars=[[510,198,48]],aim_on_bar=(j==0),scores={})
                records.extend([row,dict(row,event="delayed_result",scores={"xp_progress":sign*(1-2*j)*.2}),
                                dict(row,captured=100.+2*i+j,ack=False,scores={"life":-sign}),
                                dict(row,captured=200.+2*i+j,bars=[],scores={"life":-sign})])
        (path/"decisions.previous.jsonl").write_text("".join(json.dumps(x)+"\n" for x in records))
        (path/"decisions.jsonl").write_text('{"event":')
        run=ScoreRun(folder,FakeEncoder(),"check")
        run.policy.rng=SimpleNamespace(choice=lambda count,p:0)
        def wait_probability(bars):
            scene=Scene("field",life=.8,bars=bars)
            choice=run.offer(frame,scene=scene,captured=3. if bars else 4.,zone="MapNew:5",kind="combat",
                             atlas=False,deaths=0,bound=("mouse_right",))
            assert choice.action.kind=="wait"
            return choice.probability
        measured=wait_probability(((510,198,48),)),wait_probability(())
        assert run.policy.updates==0
        run.close()
        return measured
    good,clear=result(tmp_path/"good",1)
    bad,after=result(tmp_path/"bad",-1)
    assert .25<good<.30 and .70<bad<.75
    assert clear==after==1.


def test_combat_correction_revises_one_outcome_without_recounting_it(tmp_path):
    from play_runtime.vision_score_policy import CombatValue
    memory=CombatValue(tmp_path/"decisions.jsonl")
    row=dict(source="score_policy",event="result",ack=True,captured=1.,session="test",
             action="move_up+mouse_right",screen="field",bars=[[490,181,28]],scores={"damage":.2})
    memory.observe(row)
    memory.observe(row)
    memory.observe(dict(row,captured=2.,action="wait",scores={}))
    a,b=memory.values(["mouse_right","wait"])
    assert a>b
    memory.observe(dict(row,event="terminal_correction",scores={"death":-4.}))
    a,b=memory.values(["move_left+mouse_right","wait"])
    assert a<b and memory.samples==2
    memory.observe(dict(row,event="delayed_result",captured=3.,scores={"kill":1.}))
    assert memory.samples==2


class FakeEncoder:
    def encode(self, frame):
        return [.02] * 96

    def predict(self, frame):
        raise AssertionError("no behavior-cloning decisions allowed")


def step(run, t, scene=None, deaths=0):
    scene = scene or Scene("field", life=.8)
    return run.offer(np.full((576,960,3), 25, np.uint8), scene=scene, captured=t, zone="G6_4:2",
                     kind="combat", atlas=False, deaths=deaths, bound=("move_up", "move_left", "mouse_right"))


def test_device_can_be_inspected_before_closing_and_does_not_trap_the_policy(tmp_path,monkeypatch):
    from play_runtime.vision_score_scene import options
    run = ScoreRun(tmp_path, FakeEncoder(), "device")
    frame = np.zeros((576,960,3),np.uint8)
    zone = run.book.private_hub = "HideoutA:1"
    run.book.stages.add("inserted")
    close = Target("close",(600,15))
    node = Scene("atlas",(Target("node",(395,147)),close),signals=("atlas",))
    occupied = Scene("atlas",(Target("unread",(398,287)),close),signals=("atlas","selected","occupied"))
    capture = []
    probabilities = run.policy.probabilities
    def record(*args):
        p = probabilities(*args)
        assert np.isfinite(p).all() and np.isclose(sum(p),1.)
        capture.append(p)
        return p
    monkeypatch.setattr(run.policy,"probabilities",record)
    def closed(scene,t):
        run.offer(frame,scene=scene,captured=t,zone=zone,kind="hideout",atlas=False,deaths=0,bound=())
        return sum(p for p,c in zip(capture[-1],options(scene,())) if c.label=="close")
    assert 0 < closed(node,1.) < 1
    run.selection = (zone,1.,2)
    assert 0 < closed(occupied,2.) < 1
    assert 0 < closed(occupied,3.) < 1
    assert 0 < closed(occupied,4.) < 1
    assert closed(occupied,5.) > 0
    closed(Scene("hideout"),6.)
    run.selection = None
    assert closed(occupied,6.5) > 0
    assert 0 < closed(node,7.) < 1
    for i,reason in enumerate(("tier_incompatible","travel_only","bag_unmarked")):
        assert closed(Scene("atlas",node.targets,signals=("atlas",reason)),8.+i) > 0
    assert closed(Scene("atlas",(close,),signals=("atlas",)),12.) > 0
    run.close()


def test_obscured_title_does_not_erase_slot_evidence_or_credit_an_opening(tmp_path):
    run = ScoreRun(tmp_path,FakeEncoder(),"covered")
    zone = run.book.zone = run.book.private_hub = "HideoutA:1"
    run.selection = (zone,1.,2)
    run.insertion = (zone,11.,1)
    run._device_receipt = zone
    covered = Scene("atlas",(Target("unread",(600,15)),),signals=("covered_title",))
    checked = run.verify_insertion(covered,zone,11.2)
    assert checked == covered
    assert run.selection == (zone,1.,2) and run.insertion == (zone,11.,1)
    frame = np.zeros((576,960,3),np.uint8)
    run._observe(frame,checked,11.2,zone,"hideout",False,0)
    assert not run.book.stages and not run.totals and not run.rewards.get("atlas")
    button = Target("activate",(414,381))
    panel = Scene("atlas",(button,),signals=("atlas","selected","occupied","slot_tier_1"))
    assert run.verify_insertion(panel,zone,11.5).targets == (button,)
    run.verify_insertion(covered,"HideoutB:2",12.)
    assert run._device_receipt is None
    run.close()


def test_first_pass_masks_unavailable_aim_once_per_frame_before_sampling(tmp_path,monkeypatch):
    from play_runtime import vision_io_core as bot
    from play_runtime.vision_score_scene import options
    f=np.zeros((576,960,3),np.uint8)
    mask=np.zeros((576,960),np.uint8)
    seen=[]
    def zones(frame):
        assert frame is f
        seen.append(frame)
        return SimpleNamespace(forbidden=mask.copy(),waypoint_mask=mask.copy(),attack_mask=None)
    monkeypatch.setattr(bot,"build_interaction_zones_bgr",zones)
    run=ScoreRun(tmp_path,FakeEncoder(),"mask")
    def read():
        return Scene("field",life=1.,bars=((480,151,46),(540,200,38)))
    mask[175,480]=255
    scene,encoded=run.read_parallel(f,1.,read)
    keys=("move_up","mouse_right","dodge")
    choices=options(scene,keys)
    assert len(seen)==1
    assert any(c.keys==("move_up",) for c in choices)
    assert any(c.point and "mouse_right" in c.keys for c in choices)
    mask.fill(0)
    scene,_=run.read_parallel(f,2.,read)
    assert len(seen)==2 and any(c.point==(480,175)for c in options(scene,keys))
    run.close()


def test_same_frame_encoding_overlaps_read_and_policy_is_evaluated_once(tmp_path,monkeypatch):
    from threading import Event
    started,scanned=Event(),Event()
    f=np.zeros((576,960,3),np.uint8)
    calls=[]
    class Encoder:
        def encode(self,frame):
            assert frame is f
            started.set()
            assert scanned.wait(2.)
            return [.03]*96
    run=ScoreRun(tmp_path,Encoder(),"parallel")
    def read():
        assert started.wait(2.)
        scanned.set()
        return Scene("field",life=1.)
    probability=run.policy.probabilities
    def count(*args):
        calls.append(1)
        return probability(*args)
    monkeypatch.setattr(run.policy,"probabilities",count)
    scene,embedding=run.read_parallel(f,1.,read)
    p=run.offer(f,scene=scene,captured=1.,zone="A",kind="combat",atlas=False,deaths=0,
                bound=("move_up",),encoded=embedding)
    assert len(calls)==1 and np.isclose(p.state[0],.03)
    run.ack(p,True,1.06)
    started.clear()
    assert run.read_parallel(f,1.13,lambda:scene)==(scene,None)
    assert not started.is_set()
    run.close()


def test_device_read_overlaps_encoding_without_field_masks(tmp_path,monkeypatch):
    from threading import Event
    from play_runtime import vision_io_core
    started,scanned = Event(),Event()
    frame = np.zeros((576,960,3),np.uint8)
    def encode(image):
        assert image is frame
        started.set()
        assert scanned.wait(2.)
        return [.03]*96
    def read():
        assert started.wait(2.)
        scanned.set()
        return Scene("atlas",signals=("atlas","selected","occupied"))
    def unexpected_field_mask(image):
        raise AssertionError("field mask requested in the map device")
    monkeypatch.setattr(vision_io_core,"build_interaction_zones_bgr",unexpected_field_mask)
    run = ScoreRun(tmp_path,SimpleNamespace(encode=encode),"device")
    scene,embedding = run.read_parallel(frame,1.,read,field=False)
    assert scene.screen=="atlas" and embedding==[.03]*96
    run.close()


def test_one_owner_rejected_or_outdated_worker_never_updates(tmp_path):
    run = ScoreRun(tmp_path, FakeEncoder(), "capture")
    first = step(run, 1.)
    run.ack(first, False, 1.05)
    second = step(run, 2.)
    assert run.policy.updates == 0
    run.ack(second, True, 2.15)
    assert step(run, 2.10) is None
    assert run.policy.updates == 0
    third = step(run, 5.)
    assert run.policy.updates == 1
    run.ack(third, False, 5.04)
    assert not run.pending
    assert run.snapshot()["source"] == "score_policy"
    run.close()


def test_death_and_actual_revival_score_once_with_gap_and_no_respawn_farming(tmp_path,monkeypatch):
    run=ScoreRun(tmp_path,FakeEncoder(),"respawn")
    living=Scene("field",life=.95)
    dead=Scene("death",(Target("revive",(480,420)),))
    monkeypatch.setattr(run.policy,"choose",lambda *a:0)
    walk=step(run,1.,living)
    run.ack(walk,True,1.05)
    monkeypatch.setattr(run.policy,"choose",lambda *a:1)
    first=step(run,2.,dead,deaths=1)
    assert run.totals["death"]==-12. and run.policy.replay[-1][2]==-12.
    run.ack(first,False,2.12)
    again=step(run,3.,dead)
    run.ack(again,True,3.1)
    run.unverified(3.43,again.zone,0)
    assert not run.totals["revive"]
    next_offer=step(run,4.,living)
    assert run.totals["revive"]==1.
    assert sum(row[2]>0 for row in run.policy.replay)==1
    assert any(np.array_equal(row[1],again.vector) and row[2]==1. for row in run.policy.replay)
    run.ack(next_offer,True,4.1)
    step(run,6.,living)
    assert run.totals["revive"]==1. and run.totals["death"]==-12.
    run.close()


def test_unattributed_verified_death_still_reports_same_session_without_moving_penalty(tmp_path,monkeypatch):
    from play_runtime import vision_death_review
    reports=[]
    monkeypatch.setattr(vision_death_review,"save_death_review",lambda root,report:reports.append(report))
    run=ScoreRun(tmp_path,FakeEncoder(),"expired-decision")
    run.ack(step(run,1.,Scene("field",life=.46,signals=("life_confirmed",))),True,1.15)
    run.unverified(7.4,"G6_4:2",0)
    dead=Scene("death",targets=(Target("revive",(480,420)),))
    for stamp in (8.,9.):
        p=step(run,stamp,dead)
        if p:
            run.ack(p,True,stamp+.03)
    assert not run.totals["death"]
    assert len(reports)==1 and reports[0]["death_verified"]
    assert reports[0]["session"]=="expired-decision"
    assert reports[0]["stats"]["accepted_inputs"]==1
    run.close()


def test_death_screen_without_log_resets_the_confirmed_injury_balance(tmp_path):
    run=ScoreRun(tmp_path,FakeEncoder(),"same-zone")
    run.ack(step(run,1.,Scene("field",life=1.)),True,1.05)
    run.ack(step(run,4.,Scene("field",life=.3)),True,4.05)
    assert run._life_lost==pytest.approx(.7)
    step(run,5.,Scene("death",targets=(Target("revive",(480,420)),)),deaths=0)
    step(run,6.,Scene("field",life=.3))
    assert run._life_lost==0.
    run.close()


def test_unconfirmed_revive_or_start_on_death_screen_has_no_bonus(tmp_path,monkeypatch):
    run=ScoreRun(tmp_path,FakeEncoder(),"already_dead")
    monkeypatch.setattr(run.policy,"choose",lambda *a:1)
    dead=Scene("death",(Target("revive",(480,420)),))
    p=step(run,1.,dead)
    run.ack(p,True,1.1)
    step(run,2.,Scene("field",life=1.))
    assert not run.totals["revive"] and not run.totals["death"]
    run.close()


def test_central_map_credit_requires_visual_change_in_the_same_instance_once(tmp_path,monkeypatch):
    frame = np.zeros((576,960,3),np.uint8)
    zone = "MapTrial:5"
    def take(t,flag,accepted=True,current=zone):
        scene = Scene("field",signals=(flag,),life=1.)
        monkeypatch.setattr(run.policy,"choose",lambda *a:int(flag=="tab_map_closed"))
        choice=run.offer(frame,scene=scene,captured=t,zone=current,kind="combat",atlas=True,
                         deaths=0,bound=("move_up",))
        if flag=="tab_map_closed":
            assert choice.action.label=="open_tab_map"
        run.ack(choice,accepted,t+.02)
    run=ScoreRun(tmp_path,FakeEncoder(),"map1")
    take(1.,"tab_map_closed",False)
    take(2.,"tab_map_visible")
    take(3.,"tab_map_closed")
    take(4.,"tab_map_closed")
    assert not run.totals["map_revealed"]
    take(5.,"tab_map_visible")
    credit=run.totals["map_revealed"]
    assert credit>0 and not run.totals["clear"]
    take(6.,"tab_map_closed")
    take(7.,"tab_map_visible")
    assert run.totals["map_revealed"]==credit
    run.close()
    run=ScoreRun(tmp_path,FakeEncoder(),"map2")
    take(8.,"tab_map_closed")
    take(9.,"tab_map_visible")
    take(10.,"tab_map_closed")
    take(11.,"tab_map_visible",current="MapOther:9")
    assert not run.totals["map_revealed"]
    run.close()


def test_map_time_recovery_requires_a_real_entry_and_omits_gaps_and_partial_logs(tmp_path):
    from play_runtime.vision_expedition import Expedition
    folder=tmp_path/"score_rl"
    book=Expedition(folder)
    book.zone=book.unfinished="MapCurrent:2"
    book.private_hub="HideoutA:1"
    book.seen.update(("MapTruncated:1","MapPast:1",book.zone))
    book.play_seconds[book.zone]=1.5
    book.save()
    rows=[]
    def record(t,zone,screen="field",session="a"):
        rows.append(dict(source="score_policy",event="decision",session=session,instance=zone,screen=screen,
                         captured=t,ack=True,action="click/ring" if screen=="hideout" else "move_left",labels=[]))
    record(1.,"MapTruncated:1")
    record(2.,"MapTruncated:1")
    record(4.,book.private_hub,"hideout")
    rows.append(dict(rows[-1],event="frame_gap",ack=False))
    record(4.5,book.private_hub,"hideout")
    rows[-1]["action"]="wait"
    for stamp in (5.,6.,7.,19.,20.):
        record(stamp,"MapPast:1")
    book.cleared.add("MapPast:1")
    book.save()
    rows.append(dict(rows[-1],event="result",scores={"clear":5.},decision_interval_ms=500))
    record(20.5,"MapPast:1")
    record(21.5,"MapPast:1")
    record(23.,book.private_hub,"hideout")
    record(25.,book.zone)
    record(26.,book.zone)
    record(27.,book.zone,session="b")
    record(29.,book.zone,session="b")
    (folder/"decisions.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
    for session in ("c","d"):
        run=ScoreRun(tmp_path,FakeEncoder(),session)
        assert run.book.play_seconds=={"MapPast:1":3.5,book.zone:3.}
        assert run.book.mean_duration()==3.5
        run.close()


def test_atlas_point_credit_requires_one_matching_verified_result(tmp_path,monkeypatch):
    run=ScoreRun(tmp_path,FakeEncoder(),"points")
    hub=run.book.zone=run.book.private_hub="HideoutA:1"
    def take(t,targets=(),signals=()):
        return run.offer(np.zeros((576,960,3),np.uint8),scene=Scene("atlas_tree",targets,signals=signals),
                         captured=t,zone=hub,kind="hideout",atlas=False,deaths=0,bound=())
    verified=("atlas_point_verified",)
    take(1.,signals=verified)
    assert not run.totals["atlas_point"]
    monkeypatch.setattr(run.policy,"choose",lambda *args:1)
    p=take(2.,(Target("atlas_allocate",(358,250)),))
    run.ack(p,True,2.05)
    assert not run.totals["atlas_point"]
    monkeypatch.setattr(run.policy,"choose",lambda *args:0)
    take(3.)
    assert not run.totals["atlas_point"]
    take(4.,signals=verified)
    amount=run.totals["atlas_point"]
    assert amount>0
    take(5.,signals=verified)
    assert run.totals["atlas_point"]==amount
    run.close()


def test_danger_death_penalized_once_and_session_resumes(tmp_path):
    run = ScoreRun(tmp_path, FakeEncoder(), "capture")
    first = step(run, 1.)
    run.ack(first, True, 1.05)
    second = step(run, 1.3, Scene("death", targets=(Target("revive",(480, 322)),)), deaths=1)
    assert run.snapshot()["last_rewards"]["death"] < 0
    assert run.policy.updates == 1
    run.ack(second, False, 1.4)
    run.close()
    run2 = ScoreRun(tmp_path, FakeEncoder(), "capture2")
    assert run2.policy.updates == 1
    assert not run2.pending
    run2.close()


def test_screen_recovery_keeps_death_credit_without_resuming_a_held_input(tmp_path):
    for code,penalty in (("frozen_screen",-12.),("capture_no_frame",-12.),("menu_or_edit",-12.),
                         ("hands_off",0.),("user_input",0.),("focus_lost",0.),("escape",0.)):
        run=ScoreRun(tmp_path/code,FakeEncoder(),code)
        p=step(run,1.,Scene("field",life=.2391))
        run.ack(p,True,1.674)
        run.recover("G6_4:2",1.84,code)
        assert not run.pending and not run.proposal
        run.unverified(3.2,"G6_4:2",0)
        step(run,7.067,Scene("death",targets=(Target("revive",(480,420)),)))
        assert run.totals["death"]==penalty
        assert len(run.policy.replay)==int(bool(penalty))
        if penalty:
            x,a,r,nx,na=run.policy.replay[0]
            assert np.array_equal(a,p.vector) and r==-12. and not len(na)
            events=[json.loads(row)for row in run.log_path.read_text().splitlines()]
            assert [r["reason"]for r in events if r["event"]=="frame_gap"]==[code]
        run.close()


@pytest.mark.parametrize("interrupted",[False,True])
def test_early_unverified_capture_does_not_erase_a_later_death_receipt(tmp_path,interrupted):
    run=ScoreRun(tmp_path,FakeEncoder(),"late-death")
    move=step(run,1.,Scene("field",life=.276))
    run.ack(move,True,1.478)
    run.unverified(1.31,"G6_4:2",0)
    assert run.pending is None and run.proposal is None
    if interrupted:
        run.recover("G6_4:2",1.86,"user_input")
    dead=Scene("death",targets=(Target("revive",(480,420)),))
    step(run,2.401,dead)
    step(run,3.1,dead,deaths=1)
    assert run.totals["death"]==(0. if interrupted else -12.)
    assert run.deaths==1
    run.close()


@pytest.mark.parametrize("earlier,logged",[(False,False),(True,False),(False,True),(True,True)])
def test_pre_ack_capture_preserves_confirmed_log_deaths_in_either_order(tmp_path,earlier,logged):
    run=ScoreRun(tmp_path,FakeEncoder(),"reverse-order")
    move=step(run,1.,Scene("field",life=.276))
    run.ack(move,True,1.478)
    if earlier:
        run.unverified(1.8,"G6_4:2",1)
    run.unverified(1.31,"G6_4:2",int(logged))
    assert run.pending is None and run.proposal is None
    step(run,2.401,Scene("field",life=1.))
    assert run.deaths==int(earlier or logged)
    assert run.totals["death"]==(-12. if earlier or logged else 0.)
    run.close()


def test_new_ack_replaces_interrupted_field_action_before_later_death(tmp_path):
    run=ScoreRun(tmp_path,FakeEncoder(),"new-input")
    run.ack(step(run,1.),True,1.478)
    run.unverified(1.31,"G6_4:2",0)
    next_move=step(run,1.87)
    assert next_move is not None and run.pending is None
    run.ack(next_move,True,1.93)
    step(run,2.7,Scene("death",targets=(Target("revive",(480,420)),)))
    run.close()
    rows=[json.loads(v) for v in run.log_path.read_bytes().splitlines()]
    assert [r["captured"] for r in rows if "death" in r["scores"]]==[1.87]


def test_current_log_death_accompanying_older_frame_uses_latest_confirmed_action(tmp_path):
    run=ScoreRun(tmp_path,FakeEncoder(),"stale-with-log")
    first=step(run,1.)
    run.ack(first,True,1.05)
    second=step(run,3.)
    run.ack(second,True,3.12)
    run.unverified(1.6,"G6_4:2",1)
    assert run.pending is None
    step(run,4.,Scene("field",life=1.))
    assert run.deaths==1
    run.close()
    rows=[json.loads(v) for v in run.log_path.read_bytes().splitlines()]
    assert [r["captured"] for r in rows if "death" in r["scores"]]==[3.]


def test_recovered_field_action_is_never_renewed_after_a_capture_gap(tmp_path):
    run=ScoreRun(tmp_path,FakeEncoder(),"fresh")
    p=step(run,1.,Scene("field",life=.91))
    run.ack(p,True,1.12)
    run.recover("G6_4:2",1.20,"frozen_screen")
    new=step(run,1.34,Scene("field",life=.90))
    assert new is not None and new is not p and run.pending is None
    run.close()


def test_pending_death_survives_bad_frame_and_is_not_doubled_by_delayed_log(tmp_path):
    run = ScoreRun(tmp_path, FakeEncoder(), "death_gap")
    first = step(run, 1.)
    run.ack(first, True, 1.05)
    run.unverified(1.33, "G6_4:2", 1)
    run.unverified(1.82, "G6_4:2", 0)
    dead = Scene("death", targets=(Target("revive",(480,420)),))
    decision = step(run, 2., dead)
    assert run.snapshot()["totals"]["death"] == -12.
    run.ack(decision, True, 2.12)
    step(run, 5., dead, deaths=1)
    assert run.snapshot()["totals"]["death"] == -12.
    assert run.snapshot()["deaths"] == 1
    run.close()


def test_failed_keep_and_rejected_replacement_preserve_only_the_acknowledged_action(tmp_path,monkeypatch):
    run=ScoreRun(tmp_path,FakeEncoder(),"broken_hold")
    monkeypatch.setattr(run.policy,"choose",lambda *a:1)
    start=step(run,1.,Scene("field",life=.42))
    run.ack(start,True,1.1)
    run.hold_failed(1.3,"G6_4:2","aim_forbidden_zone")
    failed=step(run,1.9,Scene("field",life=.19))
    run.ack(failed,False,2.1,reason="aim_forbidden_zone")
    next_choice=step(run,2.2,Scene("field",life=.19))
    run.ack(next_choice,False,2.3,reason="aim_forbidden_zone")
    dead=Scene("death",(Target("revive",(480,420)),))
    step(run,3.5,dead)
    assert run.deaths==1 and run.totals["death"]==-12.
    assert len(run.policy.replay)==1 and run.policy.replay[-1][2]<-12.
    events=[json.loads(v)for v in run.log_path.read_text().splitlines()]
    assert [e["captured"]for e in events if e["scores"].get("death")]==[1.]
    assert len([e for e in events if e["event"]=="keep_failed"])==1
    run.close()


@pytest.mark.parametrize("before,first,confirmed,second,final,expected",[
    (.281,.424,False,.928,1.,.719),
    (.348,.538,True,.869,1.,.652),
    (.79,.898,True,1.,1.,.21),
    (1.,1.,True,1.,1.,0.),
])
def test_measured_life_gain_credits_the_approved_source_once(tmp_path,monkeypatch,before,first,confirmed,second,final,expected):
    from play_runtime.vision_score_scene import options
    run=ScoreRun(tmp_path,FakeEncoder(),"healing")
    frame=np.full((576,960,3),25,np.uint8)
    keys={"flask":"","move_up":"","skill_5":"Barrage"}
    def step(t,value,key=None,confirmed=True):
        sc=Scene("field",life=value,signals=("life_confirmed","flask_liquid") if confirmed else ("flask_liquid",))
        idx=next(i for i,c in enumerate(options(sc,keys)) if c.keys==(key,)) if key else 0
        monkeypatch.setattr(run.policy,"choose",lambda *args:idx)
        p=run.offer(frame,scene=sc,captured=t,zone="MapR:3",kind="combat",atlas=True,deaths=0,bound=keys)
        assert p and (not key or key in p.action.keys)
        run.ack(p,True,t+.035)
    step(1.,1.)
    step(2.,before,"flask")
    step(2.9,first,"skill_5",confirmed)
    step(4.3,second,"move_up")
    step(5.7,final)
    step(6.9,final)
    run.close()
    gains=[r for r in map(json.loads,run.log_path.read_bytes().splitlines()) if r["scores"].get("life",0)>0]
    assert all(r["action"]=="flask" and r["captured"]==2. for r in gains)
    assert sum(r["scores"]["life"] for r in gains)==pytest.approx(expected)


@pytest.mark.parametrize("case",["unacknowledged","unverified","timeout","zone","gap","death","late","liquid_unknown","slow"])
def test_no_automatic_heal_credit_for_unproven_gains(tmp_path,monkeypatch,case):
    from play_runtime.vision_score_scene import options
    run=ScoreRun(tmp_path,FakeEncoder(),"unproven")
    frame=np.full((576,960,3),25,np.uint8)
    sc=Scene("field",life=.3,signals=("life_confirmed","flask_unknown" if case=="liquid_unknown" else "flask_liquid"))
    idx=next(i for i,c in enumerate(options(sc,("flask",))) if c.keys==("flask",))
    monkeypatch.setattr(run.policy,"choose",lambda *args:idx)
    p=run.offer(frame,scene=sc,captured=1.,zone="MapA:1",kind="combat",atlas=True,deaths=0,bound=("flask",))
    run.ack(p,case!="unacknowledged",1.05)
    if case=="gap":
        run.recover("MapA:1",1.2,"user_input")
    zone="MapB:1" if case=="zone" else "MapA:1"
    after=Scene("field",life=.34 if case=="slow" else 1.,signals=() if case=="unverified" else ("life_confirmed",))
    monkeypatch.setattr(run.policy,"choose",lambda *args:0)
    t={"timeout":6.,"late":3.}.get(case,2.)
    run.offer(frame,scene=after,captured=t,zone=zone,kind="combat",atlas=True,deaths=int(case=="death"),bound=("flask",))
    run.close()
    assert not any(r["scores"].get("life",0)>0 for r in map(json.loads,run.log_path.read_bytes().splitlines()))


@pytest.mark.parametrize("case,expected",[
    ("no_loss",0.),("limited",.4),("pre",.7),("post",.7),("late",0.),
    ("unknown",0.),("unconfirmed",0.),("interrupted",0.),("near_full",.7)
])
def test_healing_requires_prior_loss_and_survives_only_short_verified_gaps(tmp_path,monkeypatch,case,expected):
    from play_runtime.vision_score_scene import options
    run=ScoreRun(tmp_path,FakeEncoder(),"heal-proof")
    frame=np.zeros((576,960,3),np.uint8)
    zone="MapR:3"
    def take(t,hp,flask=False,read=True):
        labels=("life_confirmed",) if read else ()
        sc=Scene("field",life=hp,signals=labels+(("flask_liquid",) if case!="unknown" else ()))
        idx=next(i for i,c in enumerate(options(sc,("flask",))) if c.keys==("flask",)) if flask else 0
        monkeypatch.setattr(run.policy,"choose",lambda *args:idx)
        o=run.offer(frame,scene=sc,captured=t,zone=zone,kind="combat",atlas=True,deaths=0,bound=("flask",))
        if o:
            run.ack(o,True,t+(.4 if flask else .04))
    if case!="no_loss":
        take(1.,.7 if case=="limited" else 1.)
    take(2.,.3,True)
    if case=="pre":
        run.unverified(2.2,zone,0)
    if case=="interrupted":
        run.recover(zone,2.41,"focus_lost")
    valid=case!="unconfirmed"
    if case!="late":
        take(3.1,.98 if case=="near_full" else .6,read=valid)
    if case=="post":
        run.unverified(3.4,zone,0)
    take(4.2,1.,read=valid)
    if case=="near_full":
        assert "recovery" not in run.ui_actions
    run.close()
    gains=[r for r in map(json.loads,run.log_path.read_bytes().splitlines()) if r["scores"].get("life",0)>0]
    assert all(r["captured"]==2. for r in gains)
    assert sum(r["scores"]["life"] for r in gains)==pytest.approx(expected)


@pytest.mark.parametrize("case",["delayed","small_onset","only_one","unknown_charge","hurt","late","no_loss","weak"])
def test_missed_life_digit_requires_two_later_readings_and_only_verified_gain(tmp_path,monkeypatch,case):
    from play_runtime.vision_score_scene import options
    run=ScoreRun(tmp_path,FakeEncoder(),"readback")
    frame=np.full((576,960,3),26,np.uint8)
    def sample(t,life,use=False,numeric=True):
        labels=("life_confirmed",) if numeric else ()
        scene=Scene("field",life=life,signals=labels+(("flask_liquid",) if case!="unknown_charge" else ()))
        index=next(i for i,c in enumerate(options(scene,("flask",))) if c.keys==("flask",)) if use else 0
        monkeypatch.setattr(run.policy,"choose",lambda *args:index)
        p=run.offer(frame,scene=scene,zone="MapA:1",kind="combat",atlas=True,deaths=0,
                    captured=t,bound=("flask",))
        run.ack(p,True,t+(.275 if use else .03))
    if case!="no_loss":
        sample(1.,1.)
        sample(2.,.666)
    sample(3.,.342,True,False)
    base=.39 if case=="small_onset" else .5
    sample(3.92,base)
    sample(5.04,.37 if case=="hurt" else base,False,False)
    final={"small_onset":.5,"weak":.54}.get(case,.648)
    sample(8.22 if case=="late" else 6.12,final,False,case!="only_one")
    run.close()
    gains=[r for r in map(json.loads,run.log_path.read_bytes().splitlines()) if r["scores"].get("life",0)>0]
    assert all(r["captured"]==3. and r["action"]=="flask" for r in gains)
    assert sum(r["scores"]["life"] for r in gains)==pytest.approx({"delayed":.148,"small_onset":.11}.get(case,0.))


@pytest.mark.parametrize("hurt",[False,True,"two_hits","after_expiry"])
def test_partial_recovery_expiry_cannot_credit_the_next_action(tmp_path,monkeypatch,hurt):
    from play_runtime.vision_score_scene import options
    run=ScoreRun(tmp_path,FakeEncoder(),"expired-heal")
    frame=np.zeros((576,960,3),np.uint8)
    def take(t,hp,use=False):
        sc=Scene("field",life=hp,signals=("life_confirmed","flask_liquid"))
        idx=next(i for i,c in enumerate(options(sc,("flask",))) if c.keys==("flask",)) if use else 0
        monkeypatch.setattr(run.policy,"choose",lambda *args:idx)
        p=run.offer(frame,scene=sc,captured=t,zone="MapR:3",kind="combat",atlas=True,deaths=0,bound=("flask",))
        run.ack(p,True,t+.035)
    take(1.,1.)
    take(2.,.5,True)
    take(2.9,.7)
    if hurt=="after_expiry":
        take(5.9,.7)
        take(6.6,.4)
        assert run.vitality.debt==pytest.approx(.3)
    elif hurt:
        take(3.8,.55)
        if hurt=="two_hits":
            take(4.5,.4)
        take(5.3,.85)
    else:
        take(6.1,.85)
    if hurt!="after_expiry":
        take(7.1,1.)
    run.close()
    assert [(r["action"],r["scores"]["life"]) for r in map(json.loads,run.log_path.read_bytes().splitlines())
            if r["scores"].get("life",0)>0]==[("flask",pytest.approx(.2))]


def test_recovery_considers_a_short_frame_loss_but_not_revive_or_zone_change(tmp_path):
    run=ScoreRun(tmp_path,FakeEncoder(),"recovery")
    p=step(run,1.,Scene("field",life=1.))
    run.ack(p,True,1.03)
    p=step(run,3.4,Scene("field",life=.5))
    assert run.totals["life"] == -1.
    run.ack(p,True,3.45)
    run.unverified(3.7,"G6_4:2",0)
    if step(run,4.2,Scene("field",life=1.)) is None:
        assert p.action.duration>4.2-3.45
        step(run,5.2,Scene("field",life=1.))
    assert run.totals["life"] == -.5
    run.close()


def test_repeated_portal_in_healthy_unfinished_map_is_a_cost_not_a_farming_reward(tmp_path,monkeypatch):
    run=ScoreRun(tmp_path,FakeEncoder(),"repeat_portal")
    key="MapOpen:1"
    monkeypatch.setattr(run.policy,"choose",lambda *a:1)
    def frame(t,life=1.):
        scene=Scene("field",(Target("button",(752,523)),Target("ring",(512,226))),life=life)
        return run.offer(np.full((576,960,3),25,np.uint8),scene=scene,captured=t,zone=key,
                         kind="combat",atlas=True,deaths=0,bound=("move_right",))
    a=frame(1.)
    assert {"button","ring"}.issubset(a.targets)
    run.ack(a, True, 1.1)
    frame(2.)
    assert run.totals["delay"] < 0 and not run.totals["portal_visible"]
    run.book.cleared.add(key)
    c=frame(3.)
    assert "button" in c.targets and "ring" in c.targets
    assert run.totals["redundant_portal"] == 0.
    run.close()


@pytest.mark.parametrize("case",["timed","cleared","early","already_open","rejected","death","stale","different","interrupted","occluded","single_frame","reclick","long","overlap","simultaneous"])
def test_late_visible_portal_only_rewards_approved_opener_once(tmp_path,monkeypatch,case):
    run=ScoreRun(tmp_path,FakeEncoder(),case)
    zone=run.book.zone=run.book.unfinished="MapTrial:9"
    run.book.kind="combat"
    run.book.seen.update({zone,"MapPrev:4"})
    run.book.cleared.add("MapPrev:4")
    run.book.play_seconds[zone]=10. if case=="early" else 900.
    run.book.play_seconds["MapPrev:4"]=600.
    if case=="cleared":
        run.book.cleared.add(zone)
        run.book.play_seconds[zone]=10.
    def take(t,visible=False,opener=False,current=zone,dead=0):
        missing=(case=="occluded" and t==2.) or (case=="simultaneous" and t==6.)
        button=() if missing else (Target("button",(753,523)),)
        targets=button+((Target("ring",(491,210)),) if visible else ())
        scene=Scene("field",targets=targets,life=1.)
        monkeypatch.setattr(run.policy,"choose",lambda *a:1 if opener else 0)
        p=run.offer(np.zeros((576,960,3),np.uint8),scene=scene,captured=t,zone=current,
                    kind="combat",atlas=True,deaths=dead,bound=("move_left",))
        if p:run.ack(p,not (opener and case=="rejected"),t+.05)
    take(1.,case=="already_open",True)
    take(2.)
    if case=="interrupted":
        run.interrupt()
    take(3.,dead=int(case=="death"),opener=case=="overlap")
    current="MapOther:2" if case=="different" else zone
    t=18. if case=="stale" else 6.
    take(t,True,opener=case=="reclick",current=current)
    if case=="simultaneous":
        take(t+1.,False)
    intervals=(2.2,3.1) if case in ("long","simultaneous") else (.25,1.,2.)
    for delta in intervals:
        take(t+delta,case not in ("occluded","single_frame"),current=current)
    run.close()
    entries=[json.loads(line) for line in run.log_path.read_bytes().splitlines()]
    points=[(r["action"],r["captured"]) for r in entries if "portal_visible" in r["scores"]]
    assert points==([("click/button",1.)] if case in ("timed","cleared","occluded","single_frame","reclick","long","simultaneous") else [])
    assert not run.book.returned and not run.book.cycles


def test_confirmed_portal_attempts_survive_occlusion_but_never_cross_death_or_instance(tmp_path,monkeypatch):
    run=ScoreRun(tmp_path,FakeEncoder(),"portal_attempts")
    monkeypatch.setattr(run.policy,"choose",lambda *a:1)
    def press(t,zone="MapC:1",deaths=0):
        scene=Scene("field",(Target("button",(752,523)),),life=1.)
        return run.offer(np.zeros((576,960,3),np.uint8),scene=scene,captured=t,zone=zone,
                         kind="combat",atlas=False,deaths=deaths,bound=("move_down",))
    run.ack(press(1.),False,1.08)
    run.ack(press(2.),True,2.08)
    second=press(3.)
    assert second.action.label=="button" and run.portal_attempts==1
    run.ack(second,True,3.08)
    p=press(4.)
    assert run.portal_attempts==2
    run.ack(p,False,4.05)
    run.ack(press(5.,deaths=1),True,5.07)
    press(6.)
    run.ack(press(7.,"MapC:2"),True,7.08)
    press(8.,"MapC:2")
    assert run.portal_attempts==1
    run.close()


def test_starting_on_death_screen_cannot_penalize_next_revive(tmp_path):
    run = ScoreRun(tmp_path, FakeEncoder(), "old_death")
    dead = Scene("death", targets=(Target("revive",(480,420)),))
    decision = step(run, 1., dead)
    run.ack(decision, True, 1.05)
    step(run, 3.5, dead)
    assert not run.snapshot()["totals"].get("death")
    run.close()


def test_delayed_arrow_reward_updates_the_confirmed_shot_not_the_following_walk(tmp_path, monkeypatch):
    from dataclasses import replace
    from play_runtime.vision_score_scene import Option
    run = ScoreRun(tmp_path, FakeEncoder(), "delayed")
    first = step(run, 1.)
    first = replace(first, action=Option("play",("mouse_right",),(480,175)))
    run.proposal = first
    run.ack(first,True,1.1)
    walk = step(run, 1.9)
    walk = replace(walk, action=Option("play",("move_up",)))
    run.proposal = walk
    run.ack(walk,True,2.01)
    run.combat_reward("damage", .31, 2.4)
    assert run.policy.replay[0][2] == .31
    assert run.totals["damage"] == .31
    assert "damage" not in run.rewards
    run.combat_reward("damage", .1, 9.)
    assert run.policy.replay[0][2] == .31
    assert "damage" not in run.rewards
    run.close()


def test_eight_directions_do_not_outvote_other_actions_on_untrained_screen(tmp_path):
    from play_runtime.vision_score_scene import features, options
    run = ScoreRun(tmp_path, FakeEncoder(), "fair")
    scene = Scene("town", targets=(Target("waypoint",(380,181)),))
    choices = options(scene, ("move_up","move_down","move_left","move_right"))
    x, a = features(np.full((576,960,3),25,np.uint8),scene,choices,[0.]*96,None)
    probs = run.policy.probabilities(x,a)
    up_prob = sum(p for p,c in zip(probs,choices) if c.keys == ("move_up",))
    click_prob = sum(p for p,c in zip(probs,choices) if c.kind == "click")
    wait_prob = sum(p for p,c in zip(probs,choices) if c.kind == "wait")
    assert abs(up_prob - click_prob) < 1e-6
    assert abs(wait_prob - click_prob) < 1e-6
    for _ in range(15):
        run.policy.update(x,a[-1],1.,None,None)
    after = run.policy.probabilities(x,a)
    assert after[-1] > probs[-1] and after[-1] > after[-2]
    run.close()


def test_staying_on_same_hub_stage_costs_time_not_button_count(tmp_path):
    run = ScoreRun(tmp_path, FakeEncoder(), "slow")
    def observe(t, screen):
        return run.offer(np.full((576,960,3),20,np.uint8),scene=Scene(screen),captured=t,zone="G6_town:1",
                         kind="town",atlas=False,deaths=0,bound=("move_up",))
    first = observe(1.,"town")
    run.ack(first, True,1.02)
    second = observe(3.5,"town")
    assert run.last_rewards["delay"] < 0
    run.ack(second,True,3.55)
    observe(4.6,"waypoint")
    assert run.last_rewards["waypoint"] > 0
    assert not run.last_rewards.get("delay")
    run.close()


@pytest.mark.parametrize("screen",["atlas_tree","stash"])
@pytest.mark.parametrize("gap",[False,True,"guard"])
def test_repeat_closed_panel_costs_only_the_original_opening_after_actual_return(tmp_path,monkeypatch,screen,gap):
    run=ScoreRun(tmp_path,FakeEncoder(),"panel-trip")
    zone=run.book.zone=run.book.private_hub="HideoutA:1"
    run.book.kind="hideout"
    f=np.zeros((576,960,3),np.uint8)
    floor=Scene("hideout",(Target("stash",(473,205)),) if screen=="stash" else (),
                signals=("atlas_check_available",),inventory_closed=True)
    panel=Scene(screen,(Target("close",(600,15)),))
    def step(t,view,index):
        monkeypatch.setattr(run.policy,"choose",lambda *args:index)
        p=run.offer(f,scene=view,captured=t,zone=zone,kind="hideout",atlas=False,deaths=0,bound=())
        run.ack(p,True,t+.03)
    def roundtrip(t,changed=False):
        if screen=="atlas_tree":
            run.atlas_progress.checked=False
        step(t,floor,2 if screen=="stash" else 1)
        if gap=="guard" and screen=="atlas_tree":
            run._hub_delay=zone,(0,84),t,.035
            run.recover(zone,t+.033,"menu_or_edit")
            assert run._hub_delay is None
            assert run.pending is None and run.deferred is None and run.proposal is None
        if gap:run.unverified(t+.18,zone,0)
        view=Scene(screen,panel.targets,signals=("stock",)) if changed else panel
        step(t+1.,view,1)
        if gap:run.unverified(t+1.3,zone,0)
        step(t+3.,floor,0)
    roundtrip(1.)
    assert not run.totals["repeat_view"]
    roundtrip(5.)
    loss=run.totals["repeat_view"]
    assert loss<0
    roundtrip(9.,True)
    run.recover(zone,12.15,"focus_lost")
    roundtrip(13.,True)
    assert run.totals["repeat_view"]==loss
    run.close()
    records=[json.loads(row) for row in run.log_path.read_bytes().splitlines()]
    assert [r["captured"] for r in records if "repeat_view" in r["scores"]]==[5.]
    assert not [r for r in records if r["captured"] in (5.,6.) and "delay" in r["scores"]]


@pytest.mark.parametrize("gap",["alternate","changed","stale","intervention","different_zone"])
def test_confirmed_round_trip_cost_survives_an_unrelated_panel_only(tmp_path,monkeypatch,gap):
    run=ScoreRun(tmp_path,FakeEncoder(),"mixed-trip")
    zone=run.book.zone=run.book.private_hub="HideoutA:1"
    run.book.kind="hideout"
    f=np.zeros((576,960,3),np.uint8)
    floor=Scene("hideout",(Target("stash",(473,205)),),signals=("atlas_check_available",),inventory_closed=True)
    def step(t,view,index,where=zone):
        monkeypatch.setattr(run.policy,"choose",lambda *args:index)
        offer=run.offer(f,scene=view,captured=t,zone=where,kind="hideout",atlas=False,deaths=0,bound=())
        run.ack(offer,True,t+.03)
    def trip(t,screen,signals=()):
        step(t,floor,2 if screen=="stash" else 1)
        step(t+1.,Scene(screen,(Target("close",(600,15)),),signals=signals),1)
        step(t+2.,floor,0)
    trip(1.,"stash")
    trip(4.,"atlas_tree")
    assert not run.totals["repeat_view"]
    if gap=="intervention":
        run.recover(zone,6.1,"focus_lost")
    elif gap=="different_zone":
        step(7.,floor,0,"HideoutB:1")
    t=44. if gap=="stale" else 9.
    trip(t,"stash",("stock",) if gap=="changed" else ())
    run.close()
    rows=[json.loads(line) for line in run.log_path.read_bytes().splitlines()]
    charged=[r["captured"] for r in rows if "repeat_view" in r["scores"]]
    assert charged==([t] if gap=="alternate" else [])
    assert not [r for r in rows if r["captured"] in (1.,2.,4.,5.,t,t+1.) and "delay" in r["scores"]]


@pytest.mark.parametrize("wait", [False,True])
def test_repeated_visit_cost_counts_return_time_once_and_keeps_the_cap(tmp_path,monkeypatch,wait):
    run=ScoreRun(tmp_path,FakeEncoder(),"roundtrip-time")
    zone=run.book.zone=run.book.private_hub="HideoutA:1"
    run.book.kind="hideout"
    frame=np.zeros((576,960,3),np.uint8)
    floor=Scene("hideout",(Target("stash",(473,205)),),inventory_closed=True)
    panel=Scene("stash",(Target("close",(600,15)),))
    def step(t,scene,choice):
        monkeypatch.setattr(run.policy,"choose",lambda *args:choice)
        o=run.offer(frame,scene=scene,captured=t,zone=zone,kind="hideout",atlas=False,deaths=0,bound=())
        run.ack(o,True,t+.03)
    for t in (1.,5.,10.):
        step(t,floor,1)
        if wait:
            step(t+.7,panel,0)
        step(t+1.8,panel,1)
        step(t+(5. if t==10. else 3.),floor,0)
    run.close()
    rows=[json.loads(v) for v in run.log_path.read_bytes().splitlines()]
    def score(t,key):
        return sum(r["scores"].get(key,0) for r in rows if r["captured"]==t)
    assert not score(1.,"repeat_view")
    assert score(5.,"repeat_view")+score(5.7,"delay")==pytest.approx(-.035*2.97)
    assert score(10.,"repeat_view")==pytest.approx(-.035*3.)
    assert not score(6.8,"delay")


@pytest.mark.parametrize("interaction",["inspect","hover","changed_view","purchase","focus"])
def test_other_panel_lookup_preserves_only_independent_repeat_evidence(tmp_path,interaction):
    from play_runtime.vision_score_scene import Option
    run=ScoreRun(tmp_path,FakeEncoder(),"check-panel")
    hub=run.book.zone=run.book.private_hub="HideoutA:1"
    run.book.kind="hideout"
    def ack(screen,kind,label,t):
        item=SimpleNamespace(screen=screen,zone=hub,action=Option(kind,label=label),signals=(),targets=())
        run.arm_verification(item,t)
    def see(kind,t,signals=(),labels=("close",)):
        record={}
        run._score_visit(Scene(kind,tuple(Target(x,(440,180)) for x in labels),signals=signals),hub,t,0,record)
        return record
    def visit(t):
        ack("hideout","panel","open_atlas_tree",t)
        see("atlas_tree",t+.8)
        ack("atlas_tree","click","close",t+1.2)
        return see("hideout",t+1.8,labels=())
    assert not visit(1.)
    run._visits["atlas"]=(None,3.)
    ack("hideout","click","device",4.)
    see("atlas",4.5,("atlas",),("node","close"))
    if interaction=="inspect":
        ack("atlas","click","node",5.)
    elif interaction=="hover":
        ack("atlas","hover","unread",5.)
    elif interaction=="changed_view":
        see("atlas",5.,("atlas",),("close",))
    elif interaction=="purchase":
        ack("atlas","transfer","stone",5.)
    else:
        run.recover(hub,5.,"focus_lost")
    assert "atlas" not in run._visits
    result=visit(7.)
    assert ("repeat_view" in result)==(interaction in ("inspect","hover","changed_view"))
    run.close()


def test_background_grading_uses_only_confirmed_hideout_scenes(tmp_path,monkeypatch):
    run=ScoreRun(tmp_path,FakeEncoder(),"saved-scenes")
    hub=run.book.private_hub="HideoutA:1"
    frame=np.zeros((576,960,3),np.uint8)
    checks=[]
    monkeypatch.setattr(run.combat_judge,"poll_saved",checks.append)
    for i,(zone,kind,screen,deaths) in enumerate([
        (hub,"hideout","hideout",0),(hub,"hideout","stash",0),
        (hub,"hideout","field",0),(hub,"hideout","unknown",0),
        (hub,"hideout","death",1),("HideoutOther:1","hideout","hideout",0),
        ("MapA:1","combat","field",0),("MapA:1","combat","field",0)
    ]):
        run._observe(frame,Scene(screen),float(i+1),zone,kind,False,deaths)
    run.close()
    assert checks==[True,True,False,False,False,False,False,False]


@pytest.mark.parametrize("case",["roundtrip","idle","moved","lateral","changed","gap","timeout","old_balance","no_map","other","jump"])
def test_hub_motion_only_refunds_recorded_time_cost_near_same_landmark(tmp_path,monkeypatch,case):
    run=ScoreRun(tmp_path,FakeEncoder(),"observed-distance")
    zone=run.book.zone=run.book.private_hub="HideoutA:1"
    run.book.kind="hideout"
    run.book.closest[zone]=8.
    f=np.full((576,960,3),25,np.uint8)
    def take(t,y,index=1,where=zone,signals=("tab_map_visible",)):
        sc=Scene("hideout",offset=y if isinstance(y,tuple) else (0,y),signals=signals)
        monkeypatch.setattr(run.policy,"choose",lambda *args:index)
        offer=run.offer(f,scene=sc,captured=t,zone=where,kind="hideout",atlas=False,deaths=0,bound=("move_down","move_up"))
        run.ack(offer,True,t+.02)
    take(1.,60)
    take(2.,84,0 if case in ("idle","moved","timeout","lateral") else 1)
    loss=run.last_rewards["delay"]
    assert sum(run.last_rewards.values())==pytest.approx(-.035*.98)
    if case in ("idle","moved","timeout"):
        take(37. if case=="timeout" else 3.,75 if case=="moved" else 84)
    if case=="lateral":
        take(3.,(50,67))
    if case=="old_balance":
        run._hub_delay=zone,(0,84),-27.,-loss
    if case=="gap":
        run.recover(zone,2.1,"focus_lost")
    take(38. if case=="timeout" else 4.,{"jump":-50,"lateral":(40,52)}.get(case,60),
         where="HideoutB:1" if case=="other" else zone,
         signals=("tab_map_visible","supply_seek_vendor") if case=="changed"
                 else () if case=="no_map" else ("tab_map_visible",))
    assert run.totals["regained"]==pytest.approx({"roundtrip":-loss,"idle":-2*loss}.get(case,0.))
    assert run.totals["regained"]+run.totals["delay"]<=1e-8
    assert not run.totals["approach"]
    run.close()


@pytest.mark.parametrize("case",["roundtrip","panel","jump","map_lost","expired","rebase","different","focus","baseline","timer","late"])
def test_verified_hub_distance_recovery_is_limited_to_paid_reversals(tmp_path,monkeypatch,case):
    run=ScoreRun(tmp_path,FakeEncoder(),"hub-distance")
    hub=run.book.private_hub=run.book.zone="HideoutA:1"
    run.book.kind="hideout"
    run.book.closest[hub+"/supply"]=88.
    f=np.zeros((576,960,3),np.uint8)
    def step(t,y,stage="supply",tab=True):
        flags=("tab_map_visible",) if tab else ()
        if stage=="supply":
            flags+=("bag_unmarked",)
        if stage=="shop":
            flags+=("supply_seek_vendor",)
        obj=Scene("hideout",signals=flags,inventory_closed=True,offset=(0,y),supply_offset=(0,y))
        monkeypatch.setattr(run.policy,"choose",lambda *args:1)
        p=run.offer(f,scene=obj,captured=t,zone=hub,kind="hideout",atlas=False,deaths=0,bound=("move_up","move_down"))
        run.ack(p,True,t+.035)
        return p
    stage="normal" if case=="baseline" else "supply"
    step(1.,90,stage)
    end=166 if case=="jump" else 114
    step(2.,end,stage)
    if case in ("jump","baseline"):
        assert not run.totals["detour"]
        run.close()
        return
    assert sum(run.last_rewards.values())==pytest.approx(-.2)
    assert -.2<=run.last_rewards["detour"]<0
    if case=="focus":
        run.recover(hub,2.13,"focus_lost")
        step(2.5,end)
    if case in ("panel","expired","rebase"):
        monkeypatch.setattr(run.policy,"choose",lambda *args:0)
        pane=Scene("atlas_tree",(Target("close",(580,28)),))
        p=run.offer(f,scene=pane,captured=2.85,zone=hub,kind="hideout",atlas=False,deaths=0,bound=())
        run.ack(p,True,2.9)
        step(35. if case=="expired" else 4.,end+16 if case=="rebase" else end)
    if case=="timer":
        step(3.,end)
    at={"roundtrip":4.,"map_lost":4.,"different":4.,"expired":36.}.get(case,5.)
    step(at,90,"shop" if case=="different" else stage,case!="map_lost")
    if case in ("map_lost","different"):
        assert run._hub_distance is None
        step(5.,end)
        step(6.,90)
    if case in ("roundtrip","panel","timer"):
        assert run.totals["recovered_distance"]>0
    else:
        assert not run.totals["recovered_distance"]
    assert run.totals["recovered_distance"]+run.totals["detour"]<=1e-8
    assert sum(run.totals.values())<=1e-8
    run.close()


def test_verified_progress_in_hideout_does_not_cost_delay_or_reward_retracing(tmp_path,monkeypatch):
    run=ScoreRun(tmp_path,FakeEncoder(),"approach")
    zone=run.book.zone=run.book.private_hub="HideoutA:1"
    run.book.kind="hideout"
    run.book.closest[zone]=8.
    monkeypatch.setattr(run.policy,"choose",lambda *args:1)
    def take(t,y):
        p=run.offer(np.full((576,960,3),25,np.uint8),scene=Scene("hideout",offset=(0,y)),
                    captured=t,zone=zone,kind="hideout",atlas=False,deaths=0,bound=("move_up",))
        run.ack(p,True,t+.02)
    take(1.,68)
    take(2.,43)
    assert not run.last_rewards
    take(3.,68)
    assert run.last_rewards["delay"]<0
    take(4.,43)
    assert not run.last_rewards
    take(5.,43)
    assert run.last_rewards["delay"]<0 and not run.totals["approach"]
    take(6.,-30)
    assert run.last_rewards["delay"]<0
    run.close()


@pytest.mark.parametrize("state",["usable","prolonged","not_ready","unconfirmed","wrong_tier","paid","still_visible"])
def test_loss_of_verified_empty_map_setup_is_distinct_from_any_close_button(tmp_path,monkeypatch,state):
    run=ScoreRun(tmp_path,FakeEncoder(),"setup")
    zone=run.book.zone=run.book.private_hub="HideoutA:1"
    run.book.kind="hideout"
    run.book.supplied=state!="not_ready"
    run.book.stages.update(("atlas","selected"))
    signals=("atlas","slot_empty")+(("selected",) if state!="unconfirmed" else ())
    if state=="wrong_tier":
        signals+=("tier_incompatible",)
    if state=="paid":
        run.book.stages.add("activated")
    ready=Scene("atlas",(Target("close",(600,16)),Target("unread",(675,358))),signals=signals)
    frame=np.zeros((576,960,3),np.uint8)
    def take(t,view,index):
        monkeypatch.setattr(run.policy,"choose",lambda *args:index)
        p=run.offer(frame,scene=view,captured=t,zone=zone,kind="hideout",atlas=False,deaths=0,bound=())
        run.ack(p,True,t+.05)
        return p
    run.selection=(zone,1.,2)
    at=31. if state=="prolonged" else 3.
    d=take(at,ready,1)
    assert d.action.label=="close"
    take(at+1.,ready if state=="still_visible" else Scene("stash",signals=("inventory_only",)),0)
    assert (run.totals["setup_lost"]<0)==(state in ("usable","prolonged"))
    run.close()


def test_empty_panel_round_trip_has_cost_no_rewards_for_reopening(tmp_path):
    run = ScoreRun(tmp_path,FakeEncoder(),"round_trip")
    run.book.private_hub = "HideoutA:1"
    run.book.stages.add("atlas")
    for i,screen in enumerate(["hideout","atlas","hideout","atlas","hideout"]):
        scene=Scene(screen,targets=(Target("close",(600,16)),) if screen == "atlas" else (),
                    signals=("atlas",) if screen == "atlas" else ())
        proposal=run.offer(np.full((576,960,3),25,np.uint8),scene=scene,captured=1.+i*3,
                           zone="HideoutA:1",kind="hideout",atlas=False,deaths=0,bound=("move_up",))
        run.ack(proposal,True,1.06+i*3)
    assert not run.totals.get("atlas")
    assert run.totals["delay"] < 0
    run.close()


def test_costs_measure_stall_and_resource_loss_not_a_specific_key_or_evade(tmp_path):
    run=ScoreRun(tmp_path,FakeEncoder(),"stall")
    zone="MapTrial:1"
    def take(t,mp):
        return run.offer(np.full((576,960,3),25,np.uint8),
                         scene=Scene("field",life=1.,mana=mp),captured=t,zone=zone,
                         kind="combat",atlas=True,deaths=0,bound=("move_down","flask"))
    step1=take(1.,1.)
    run.ack(step1,True,1.01)
    step2=take(2.8,.73)
    assert run.totals["mana"] < 0
    assert run.totals["delay"] < 0
    before = run.totals.copy()
    run.last_danger=2.9
    run.ack(step2,True,2.85)
    take(4.7,.5)
    assert run.totals["delay"]==before["delay"] and run.totals["mana"]==before["mana"]
    run.close()


def test_combat_keeps_measured_route_in_model_without_scoring_evasion(tmp_path):
    run=ScoreRun(tmp_path,FakeEncoder(),"danger_route")
    frame=np.zeros((576,960,3),np.uint8)
    def take(t,offset,bars):
        return run.offer(frame,scene=Scene("field",life=.94,bars=bars,offset=offset,remaining=offset[1]),
                         captured=t,zone="MapShrine:2",kind="combat",atlas=True,deaths=0,
                         bound=("move_up","move_down","mouse_right"))
    a=take(1.,(0,120),())
    run.ack(a,True,1.02)
    during=take(3.,(0,95),((570,214,51),))
    np.testing.assert_allclose(during.state[-3:],[1.,0.,95/160])
    assert not run.totals["approach"] and not run.totals["loop"]
    run.ack(during,True,3.02)
    retreat=take(4.8,(0,160),((530,240,31),))
    assert retreat.state[-3] and not run.totals["loop"] and not run.totals["stall"]
    run.close()


@pytest.mark.parametrize("case",["ready","wrong_tier","unknown","no_stone","rejected","not_selected","inactive","stale"])
def test_verified_replacement_setup_rewards_the_original_decisions_once(tmp_path,monkeypatch,case):
    from play_runtime.vision_score_scene import options
    run=ScoreRun(tmp_path,FakeEncoder(),"recovery")
    zone=run.book.zone=run.book.private_hub="HideoutA:1"
    run.book.kind="hideout"
    old=run.book.unfinished="MapFailed:8"
    run.book.run_deaths=1
    run.book.seen.add(old)
    run.book.play_seconds[old]=114.
    run.book.supplied=case!="no_stone"
    run.book.stages.update(("atlas","selected"))
    frame=np.zeros((576,960,3),np.uint8)
    def take(t,scene,label=None):
        choices=options(scene,())
        idx=next(i for i,a in enumerate(choices) if a.label==label) if label else 0
        monkeypatch.setattr(run.policy,"choose",lambda *args:idx)
        p=run.offer(frame,scene=scene,captured=t,zone=zone,kind="hideout",atlas=False,deaths=0,bound=())
        run.ack(p,case!="rejected",t+.05)
    home=Scene("hideout",(Target("device",(505,181)),))
    panel=Scene("atlas",(Target("node",(421,194)),),signals=("atlas",))
    signals=("atlas","selected","slot_empty")
    if case=="wrong_tier":
        signals+=("tier_incompatible",)
    if case=="unknown":
        signals+=("bag_unmarked",)
    ready=Scene("atlas",(Target("unread",(675,358)),),signals=signals)
    for start in (1.,35.):
        take(start,home,"device")
        take(start+1,panel,"node" if case!="inactive" else None)
        if run.selection and case!="not_selected":
            run.selection=(zone,start+1.05,2)
        t=start+(25. if case=="stale" else 2.)
        take(t,ready)
        if start==1.:
            assert not run.totals["atlas"] and not run.totals["selected"]
        take(t+1,ready)
    run.close()
    results=[(r["action"],k) for r in map(json.loads,run.log_path.read_bytes().splitlines())
             for k in r["scores"] if k in ("atlas","selected","inserted","entered","cycle")]
    assert sorted(results)==([("click/device","atlas"),("click/node","selected")] if case=="ready" else [])
    assert not run.book.cycles and not run.book.cleared


@pytest.mark.parametrize("with_wait",[False,True])
def test_fresh_entry_after_overtime_credits_the_ring_across_loading(tmp_path,monkeypatch,with_wait):
    run=ScoreRun(tmp_path,FakeEncoder(),"reentry")
    hub=run.book.private_hub=run.book.zone="HideoutA:1"
    run.book.kind="hideout"
    run.book.overtime_return=run.book.unfinished="MapPrev:3"
    run.book.stages.update(run.book.hub_events)
    run.book.slot_tier=run.book.desired_tier
    frame=np.zeros((576,960,3),np.uint8)
    def take(t,zone,scene,choice):
        monkeypatch.setattr(run.policy,"choose",lambda *args:choice)
        p=run.offer(frame,scene=scene,captured=t,zone=zone,kind="hideout" if zone==hub else "combat",
                    atlas=zone!=hub,deaths=0,bound=("move_up",))
        run.ack(p,True,t+.03)
    take(1.,hub,Scene("hideout",(Target("ring",(485,249)),)),1)
    if with_wait:
        take(2.,hub,Scene("hideout"),0)
    run.unverified(2.3,hub,0)
    take(4.,"MapFresh:8",Scene("field",life=1.),0)
    run.close()
    recorded=[json.loads(line) for line in run.log_path.read_bytes().splitlines()]
    assert [(e["action"],e["scores"]["entered"]) for e in recorded if "entered" in e["scores"]]==[("click/ring",2.)]
    assert run.book.cycles==0


@pytest.mark.parametrize("case",["fresh","same","rejected","cancelled","expired","missing_tier"])
def test_fresh_map_proves_activation_when_only_one_portal_frame_precedes_loading(tmp_path,monkeypatch,case):
    run=ScoreRun(tmp_path,FakeEncoder(),"fast-entry")
    hub=run.book.zone=run.book.private_hub="HideoutA:1"
    run.book.kind="hideout"
    run.book.overtime_return=run.book.unfinished="MapPrev:3"
    run.book.seen.add("MapPrev:3")
    run.book.stages.update(("atlas","selected","inserted"))
    run.book.slot_tier=1
    frame=np.zeros((576,960,3),np.uint8)
    def step(t,scene,label,approve=True,zone=hub):
        from play_runtime.vision_score_scene import options
        choices=options(scene,())
        index=next(i for i,c in enumerate(choices) if c.label==label) if label else 0
        monkeypatch.setattr(run.policy,"choose",lambda *a:index)
        offer=run.offer(frame,scene=scene,captured=t,zone=zone,kind="hideout" if zone==hub else "combat",
                        atlas=zone!=hub,deaths=0,bound=())
        run.ack(offer,approve,t+.05)
    proof=("atlas","selected","occupied","inserted")
    if case!="missing_tier":
        proof+=("slot_tier_1",)
    step(1.,Scene("atlas",(Target("activate",(412,373)),),signals=proof),"activate",case!="rejected")
    step(2.,Scene("hideout",(Target("device",(576,205)),)),"device")
    step(3.,Scene("atlas",(Target("close",(600,16)),),signals=("atlas","occupied")),"close")
    if case=="cancelled":
        step(4.,Scene("atlas",(Target("node",(420,185)),),signals=("atlas",)),"node")
    assert not run.activation and "activated" not in run.book.stages
    t=25. if case=="expired" else 5.
    step(t,Scene("hideout",(Target("ring",(561,262)),)),"ring")
    run.unverified(t+.6,hub,0)
    new="MapPrev:3" if case=="same" else "MapFresh:8"
    step(t+2.,Scene("field",life=1.),None,zone=new)
    step(t+3.,Scene("field",life=1.),None,zone=new)
    run.close()
    assert not run.book.cycles and not run.book.cleared
    assert run.book.play_seconds.get(new)==(None if case=="same" else 1.)
    receipts=[(r["action"],k) for r in map(json.loads,run.log_path.read_bytes().splitlines())
              for k in r["scores"] if k in ("activated","entered")]
    assert receipts==([("click/activate","activated"),("click/ring","entered")] if case=="fresh" else [])


def test_cycle_reward_follows_the_two_approved_portal_actions(tmp_path,monkeypatch):
    run=ScoreRun(tmp_path,FakeEncoder(),"cycle")
    hub="HideoutA:1"
    run.book.private_hub=hub
    screen=np.zeros((576,960,3),np.uint8)
    def visit(t,zone,kind,signals=(),target=None,at=(410,235)):
        scene=Scene(kind,(Target(target,at),) if target else (),life=1.,signals=signals)
        monkeypatch.setattr(run.policy,"choose",lambda *a:int(bool(target)))
        p=run.offer(screen,scene=scene,captured=t,zone=zone,kind="combat" if kind=="field" else "hideout",
                    atlas=kind=="field",deaths=0,bound=("move_up",))
        assert p and (not target or p.action.label==target)
        run.ack(p,True,t+.04)
    visit(1.,"MapClear:7","field")
    visit(2.,"MapClear:7","field",("complete",))
    visit(3.,"MapClear:7","field",("complete",),"ring")
    run.unverified(3.6,"MapClear:7",0)
    visit(5.,hub,"hideout",target="device")
    assert run.totals["return"]==2. and run.book.cycles==0
    visit(6.,hub,"atlas",("atlas",),"node")
    visit(7.,hub,"atlas",("atlas","selected"),"stone",(682,330))
    visit(8.,hub,"atlas",("atlas","selected","occupied","inserted","slot_tier_1"),"activate")
    visit(9.,hub,"hideout",target="ring")
    visit(10.,hub,"hideout",target="ring")
    run.unverified(10.25,hub,0)
    visit(13.,"MapClear:8","field")
    assert run.totals["cycle"]==3. and run.book.cycles==1
    assert all((run.log_path.parent/"evidence"/(step+".jpg")).is_file()
               for step in ("clear_verified","return_verified","cycle_verified"))
    visit(14.,"MapClear:8","field")
    assert run.book.cycles==1
    recorded=[json.loads(r)for r in run.log_path.read_text().splitlines()]
    assert all(r["action"]=="click/ring" for r in recorded if {"cycle","return"} & r["scores"].keys())
    run.close()


def test_verified_completion_survives_banner_loss_restart_and_does_not_cross_map(tmp_path):
    from play_runtime.vision_score_scene import _SCREENS,_TARGETS
    frame=np.full((576,960,3),25,np.uint8)
    done_index=96+len(_SCREENS)+len(_TARGETS)+6
    def read(run,t,signals=(),zone="MapA:1"):
        action=run.offer(frame,scene=Scene("field",life=1.,signals=signals,offset=(68,113)),
                         captured=t,zone=zone,kind="combat",atlas=True,deaths=0,bound=("move_up",))
        run.ack(action,True,t+.01)
        return action
    run=ScoreRun(tmp_path,FakeEncoder(),"goal")
    read(run,1.)
    assert read(run,4.,("complete",)).state[done_index]==0
    assert read(run,7.,("complete",)).state[done_index]==1
    gone=read(run,10.)
    assert gone.state[done_index]==1 and not gone.state[-3]
    assert run.totals["clear"]==5.
    run.close()
    run=ScoreRun(tmp_path,FakeEncoder(),"again")
    assert read(run,15.).state[done_index]==1 and not run.totals["clear"]
    assert read(run,18.,zone="MapA:9").state[done_index]==0
    run.close()


def test_separate_verified_frontiers_earn_only_first_progress_per_gate(tmp_path):
    zone="MapSand:3"
    def observe(run,t,i,y):
        run.offer(np.zeros((576,960,3),np.uint8),
                  scene=Scene("field",life=1.,offset=(0,y),remaining=y,goal_id=i),
                  captured=t,zone=zone,kind="combat",atlas=True,deaths=0,bound=("move_down",))
        run.ack(run.proposal,True,t+.01)
    run=ScoreRun(tmp_path,FakeEncoder(),"path")
    observe(run,1.,0,80)
    observe(run,3.,0,40)
    before=run.totals["approach"]
    assert before>0.
    observe(run,5.,1,480)
    assert run.totals["approach"]==before
    observe(run,7.,1,440)
    assert run.totals["approach"]>before
    run.close()
    run=ScoreRun(tmp_path,FakeEncoder(),"retrace")
    observe(run,11.,0,80)
    observe(run,13.,0,40)
    observe(run,15.,1,480)
    observe(run,17.,1,440)
    assert not run.totals["approach"]
    run.close()


def test_map_walk_scored_over_entire_hold_and_retracing_cannot_farm_it(tmp_path,monkeypatch):
    from play_runtime.vision_score_scene import options
    def take(run,t,point):
        scene=Scene("field",life=1.,offset=point)
        pool=options(scene,("move_down",))
        monkeypatch.setattr(run.policy,"choose",lambda *a:next(i for i,c in enumerate(pool) if c.duration==1.6))
        return run.offer(np.full((576,960,3),25,np.uint8),scene=scene,captured=t,zone="MapWalk:5",
                         kind="combat",atlas=True,deaths=0,bound=("move_down",))
    run=ScoreRun(tmp_path,FakeEncoder(),"walk")
    p=take(run,1.,(53,182))
    run.ack(p,True,1.01)
    assert take(run,1.6,(51,150)) is None
    assert take(run,2.1,(48,117)) is None
    p=take(run,2.8,(48,117))
    assert run.last_rewards.get("approach",0)>0
    assert "delay" not in run.last_rewards and "stall" not in run.last_rewards
    before=run.totals["approach"]
    run.ack(p,True,2.81)
    take(run,3.6,(52,152))
    p=take(run,4.6,(53,182))
    assert "delay" not in run.last_rewards
    run.ack(p,True,4.61)
    take(run,5.3,(51,150))
    take(run,6.4,(48,117))
    assert run.totals["approach"] == before
    run.close()
    again=ScoreRun(tmp_path,FakeEncoder(),"rejoin")
    p=take(again,8.,(53,182))
    again.ack(p,True,8.1)
    take(again,8.8,(51,150))
    take(again,9.8,(48,117))
    assert not again.totals["approach"]
    again.close()


def test_stagnation_is_scored_from_the_result_and_not_the_action_label(tmp_path,monkeypatch):
    frame=np.zeros((576,960,3),np.uint8)
    panel=Scene("atlas",(Target("node",(392,188)),Target("close",(600,15))),signals=("atlas",))
    def evaluate(path,index,after,delta):
        run=ScoreRun(path,FakeEncoder(),"still")
        run.book.zone=run.book.private_hub="HideoutX:1"
        def view(t,scene):
            return run.offer(frame,scene=scene,captured=t,zone=run.book.private_hub,
                             kind="hideout",atlas=False,deaths=0,bound=())
        monkeypatch.setattr(run.policy,"choose",lambda *args:index)
        original=view(1.,panel)
        run.ack(original,True,1.05)
        monkeypatch.setattr(run.policy,"choose",lambda *args:0)
        view(1.05+delta,after)
        run.close()
        return run.last_rewards
    wait=evaluate(tmp_path/"wait",0,panel,1.)
    inspect=evaluate(tmp_path/"node",1,panel,1.)
    close=evaluate(tmp_path/"close",3,panel,1.)
    assert wait==inspect==close and wait["delay"]<0
    assert evaluate(tmp_path/"long",0,panel,2.)["delay"]==pytest.approx(2*wait["delay"])
    changed=Scene("atlas",panel.targets,signals=("atlas","selected"))
    assert "delay" not in evaluate(tmp_path/"selection",1,changed,1.)
    assert not evaluate(tmp_path/"exit",3,Scene("hideout"),1.)


def test_unconfirmed_hideout_cannot_earn_personal_arrival_or_move_stash_items(tmp_path):
    from play_runtime.vision_score_scene import Option
    run = ScoreRun(tmp_path, FakeEncoder(), "guild")
    assert not run.private_hub("HideoutFelled:1", 1.)
    assert not run.private_hub("HideoutShrine:1", 1.5)
    request = SimpleNamespace(screen="waypoint",zone="HideoutFelled:1",action=Option("click",label="hideout"))
    run.arm_verification(request,2.)
    assert not run.private_hub("HideoutFelled:1",1.94)
    assert not run.private_hub("HideoutFelled:1", 2.1)
    assert run.private_hub("HideoutShrine:1",4.1)
    run.close()
    restored = ScoreRun(tmp_path,FakeEncoder(),"next")
    assert restored.private_hub("HideoutShrine:1", 8.)
    assert not restored.private_hub("HideoutFelled:1", 10.)
    restored.close()


def test_confirmed_insertion_after_frame_gap_credits_transfer_not_next_wait(tmp_path,monkeypatch):
    run=ScoreRun(tmp_path,FakeEncoder(),"slot_delay")
    zone="HideoutTest:1"
    run.book.private_hub=zone
    run.book.stages.update(("atlas","selected"))
    def observe(t,targets=(),signals=()):
        return run.offer(np.zeros((576,960,3),np.uint8),scene=Scene("atlas",targets,signals=signals),
                         captured=t,zone=zone,kind="hideout",atlas=False,deaths=0,bound=())
    monkeypatch.setattr(run.policy,"choose",lambda *a:1)
    stone=observe(1.,(Target("stone",(667,385)),))
    run.ack(stone,True,1.3)
    run.unverified(1.46,zone,0)
    monkeypatch.setattr(run.policy,"choose",lambda *a:0)
    wait=observe(1.8,(Target("close",(600,16)),))
    run.ack(wait,True,1.91)
    observe(3.,(Target("activate",(420,375)),),("inserted",))
    assert run.totals["inserted"] == 1.25
    assert any(np.array_equal(x[1],stone.vector) and x[2] == 1.25 for x in run.policy.replay)
    entries=[x for x in run.policy.replay if np.array_equal(x[1],stone.vector)]
    assert len(entries)==1 and len(entries[0][4])>1
    assert not any(np.array_equal(x[1],wait.vector) and x[2]>0 for x in run.policy.replay)
    run.close()


def test_delayed_stock_receipt_keeps_next_choices_without_interrupting_active_wait(tmp_path,monkeypatch):
    run=ScoreRun(tmp_path,FakeEncoder(),"recovered_stock")
    zone="HideoutB:1"
    run.book.private_hub=zone
    def observe(t,full):
        s=Scene("stash",(Target("close",(294,35)),) if full else (Target("stone",(54,221)),),
                signals=("personal","bag_marked") if full else ("personal","bag_unmarked","stock"))
        return run.offer(np.zeros((576,960,3),np.uint8),scene=s,captured=t,zone=zone,
                         kind="hideout",atlas=False,deaths=0,bound=())
    monkeypatch.setattr(run.policy,"choose",lambda *a:1)
    transfer=observe(1.,False)
    run.ack(transfer,True,1.1)
    run.unverified(1.4,zone,0)
    monkeypatch.setattr(run.policy,"choose",lambda *a:0)
    wait=observe(1.84,True)
    run.ack(wait,True,1.9)
    assert observe(2.07,True) is None
    assert run.pending is wait and run.totals["supplied"]==1.
    x,a,r,nx,actions=run.policy.replay[-1]
    assert np.array_equal(a,transfer.vector) and r==1. and len(actions)>1 and np.any(nx)
    observe(2.7,True)
    assert sum(v[2]>0 for v in run.policy.replay)==1
    run.close()


def test_verified_repeat_transfer_after_gap_trains_once_without_farming_points(tmp_path,monkeypatch):
    zone="HideoutProof:1"
    run=ScoreRun(tmp_path,FakeEncoder(),"repeat")
    run.book.private_hub=zone
    run.book.supplied=True
    def take(at,s):
        return run.offer(np.zeros((576,960,3),np.uint8),scene=s,zone=zone,kind="hideout",
                         atlas=False,deaths=0,captured=at,bound=())
    before=Scene("stash",(Target("stone",(54,221)),),signals=("personal","bag_unmarked","stock"))
    after=Scene("stash",(Target("close",(294,35)),),signals=("personal","bag_marked"))
    monkeypatch.setattr(run.policy,"choose",lambda *a:1)
    action=take(1.,before)
    run.ack(action,True,1.12)
    run.unverified(1.22,zone,0)
    take(1.93,after)
    assert len(run.policy.replay)==1
    _,a,r,_,choices=run.policy.replay[0]
    assert len(choices)>1 and r==0. and np.array_equal(a,action.vector)
    take(2.8,after)
    assert not run.totals["supplied"]
    action=take(4.,before)
    run.ack(action,True,4.12)
    run.unverified(4.42,zone,0)
    take(7.,after)
    assert len(run.policy.replay)==1
    run.close()


def test_visual_proof_is_local_bounded_and_redacted_without_mutating_frames(tmp_path):
    import cv2
    run=ScoreRun(tmp_path,FakeEncoder(),"proof")
    f=np.full((576,960,3),150,np.uint8)
    scene=Scene("atlas",signals=("atlas","selected","occupied","inserted"))
    run.capture_evidence(f,scene,1.)
    run.capture_evidence(f,scene,1.5)
    files=list((tmp_path/"score_rl"/"evidence").glob("*.jpg"))
    assert len(files)==1
    recorded=cv2.imread(str(files[0]))
    assert recorded[300:524,10:320].max()==0 and recorded[120,600,0]>120
    assert f.min()==150
    run.close()


def test_restart_recovers_verified_destination_only_with_matching_evidence(tmp_path):
    run = ScoreRun(tmp_path, FakeEncoder(), "restart")
    history = tmp_path / "vision_session_history"
    history.mkdir()
    sid = "session_20261226T164451Z_000001_34fdd7"
    log = {"source":"score_policy","screen":"waypoint","action":"click/hideout",
           "session":sid, "ack":True,"event":"decision","instance":"HideoutA:3","t":100.2}
    version = {"app_version":"1.1.362","session_id":sid,"mode":"practice"}
    run.log_path.parent.mkdir()
    run.log_path.write_text(json.dumps(log)+"\n")
    record = history/(sid+".json")
    record.write_text(json.dumps(version))
    assert not run.restore_arrival("HideoutB:4",101.)
    record.write_text(json.dumps(dict(version,app_version="1.1.364")))
    assert not run.restore_arrival("HideoutB:4",290.)
    assert not run.restore_arrival("HideoutA:3",101.)
    assert not run.restore_arrival("MapTest:33",101.)
    assert run.restore_arrival("HideoutB:4",101.)
    assert run.private_hub("HideoutB:4",76.)
    assert "hideout" not in run.book.stages
    assert not run.totals
    run.close()


def test_verified_portal_arrival_after_loading_rewards_original_decision(tmp_path, monkeypatch):
    run = ScoreRun(tmp_path, FakeEncoder(), "load")
    monkeypatch.setattr(run.policy, "choose", lambda s, a: 1)
    decision = step(run,1., Scene("field", targets=(Target("ring",(450,215)),)))
    run.ack(decision, True, 1.2)
    run.unverified(3., "G6_4:2", 0)
    run.unverified(6., "G6_town:1", 0)
    run.offer(np.full((576,960,3),25,np.uint8),scene=Scene("town"),captured=8.,zone="G6_town:1",
              kind="town",atlas=False,deaths=0,bound=("move_up",))
    assert run.policy.updates == 1
    assert run.snapshot()["totals"]["town"] > 0
    run.close()


def test_ai_decision_survives_no_legacy_override_even_with_portal_offered(tmp_path, monkeypatch):
    run = ScoreRun(tmp_path, FakeEncoder(), "capture")
    monkeypatch.setattr(run.policy, "choose", lambda s, a: 0)
    item = step(run, 1., Scene("field", (Target("button", (752,523)),)))
    assert item.action.kind == "wait"
    run.ack(item, True, 1.02)
    assert step(run, 1.1) is None
    run.interrupt()
    step(run, 1.3)
    assert run.policy.updates == 0
    run.close()
    events = [json.loads(line) for line in run.log_path.read_text(encoding="utf8").splitlines()]
    assert events[0]["action"] == "wait" and events[0]["ack"] is True
    assert events[0]["session"] == "capture"
    assert events[0]["offered"] >= 2


def test_rejection_reason_does_not_train_or_leak_raw_data(tmp_path):
    run = ScoreRun(tmp_path, FakeEncoder(), "capture")
    first = step(run, 1.)
    run.ack(first, False, 1.3, reason="target_shifted")
    event = json.loads(run.log_path.read_text(encoding="utf8").splitlines()[-1])
    assert event["reason"] == "target_shifted"
    assert not event["ack"]
    assert not run.policy.updates
    run.close()


def test_death_after_rejection_revises_last_executed_result_exactly_once(tmp_path):
    run = ScoreRun(tmp_path, FakeEncoder(), "miss")
    first = step(run,1.)
    run.ack(first,True,1.04)
    missed = step(run,3.6)
    run.ack(missed,False,3.65,reason="unsafe_screen")
    run.unverified(3.8, "G6_4:2", 0)
    dead = Scene("death", targets=(Target("revive",(480,420)),))
    step(run,4.2, dead, deaths=1)
    assert run.snapshot()["totals"]["death"] == -12
    assert len(run.policy.replay) == 1
    assert run.policy.replay[0][2] == -12
    assert not len(run.policy.replay[0][4])
    step(run,5.5,dead, deaths=1)
    assert run.snapshot()["totals"]["death"] == -12
    run.close()


def test_short_health_fill_requires_frame_and_same_label_for_damage(tmp_path,monkeypatch):
    from play_runtime.vision_score_run import health_bar
    run = ScoreRun(tmp_path, FakeEncoder(), "target")
    def bar(fill, shift=0):
        frame = np.zeros((576,960,3),np.uint8)
        frame[10:28,394:566] = 24
        frame[11,394:566] = 41
        frame[13:24,395:395+fill] = (22,25,110)
        frame[16:22,451+shift:511+shift:3] = 159
        return frame
    f = bar(37)
    assert health_bar(f)[2] == 37
    monkeypatch.setattr(run.policy,"choose",lambda *args:1)
    scene=Scene("field",life=1.,bars=((475,200,37),),cursor=(475,224))
    first=run.offer(f,scene=scene,captured=1.,zone="MapShort:2",kind="combat",atlas=True,
                    deaths=0,bound={"mouse_right":"Ice_Shot"})
    assert first.action.point==(475,224) and "aimed_header" in first.signals
    run.ack(first,True,1.1)
    assert run._observe_enemy(f, 1.2) > 0
    run._observe_enemy(bar(9, 2), 1.3)
    assert not run.rewards["damage"]
    run._observe_enemy(bar(37), 1.4)
    run._observe_enemy(bar(9), 1.5)
    assert run.rewards["damage"] > 0
    prev = run.rewards["damage"]
    run._observe_enemy(bar(37), 1.6)
    run._observe_enemy(bar(9), 1.7)
    assert run.rewards["damage"] == prev
    run._observe_enemy(bar(4), 1.75)
    assert run.last_enemy[2]==4
    run.attack_confirmed(1.8)
    run._observe_enemy(bar(4),1.9)
    assert run.rewards["damage"]==prev
    f[12:26,420:545] = 22
    assert health_bar(f) is None
    run.close()


def test_ack_of_activate_does_not_become_activation_until_visible(tmp_path):
    from play_runtime.vision_score_scene import Option
    run = ScoreRun(tmp_path, FakeEncoder(), "history")
    run.book.stages.update(("atlas", "selected", "inserted"))
    offer = SimpleNamespace(screen="atlas", zone="HideoutShrine:1",
                            action=Option("click", point=(460,340), label="activate"))
    run.arm_verification(offer, 1.)
    assert not run.activation_confirmed(Scene("hideout"), "HideoutShrine:1", 2.)
    assert not run.activation_confirmed(Scene("hideout",(Target("waypoint",(340,100)),)), "HideoutShrine:1", 2.1)
    visible = Scene("hideout", (Target("ring",(501,244)),))
    assert not run.activation_confirmed(visible, "HideoutShrine:1", 3.)
    assert run.activation_confirmed(visible, "HideoutShrine:1", 3.3)
    assert not run.activation_confirmed(visible, "HideoutShrine:1", 3.8)
    run.close()


def test_atlas_pixels_cannot_activate_or_credit_an_unexecuted_waystone(tmp_path):
    from play_runtime.vision_score_scene import Option
    run = ScoreRun(tmp_path,FakeEncoder(),"slot")
    key = "HideoutA:1"
    obs = Scene("atlas",(Target("activate",(417,382)),),signals=("atlas","selected","occupied"))
    run.arm_verification(SimpleNamespace(screen="atlas",zone=key,action=Option("click",label="node")),7.5)
    run.verify_insertion(obs,key,8.)
    run.arm_verification(SimpleNamespace(screen="atlas",zone=key,action=Option("transfer",label="stone")),9.)
    run.book.private_hub=key
    from dataclasses import replace
    verified=replace(obs,signals=obs.signals+("slot_tier_one",))
    run.verify_insertion(verified,key,9.4)
    good = run.verify_insertion(verified,key,9.5)
    assert "inserted" in good.signals and good.targets == obs.targets
    assert run.verify_insertion(obs,key,10.2).targets == obs.targets
    run.close()


def test_existing_failed_map_does_not_outrank_a_new_verified_portal(tmp_path):
    run=ScoreRun(tmp_path,FakeEncoder(),"new_ring")
    zone=run.book.private_hub="HideoutA:1"
    run.book.unfinished="MapOld:5"
    run.book.stages.update(("inserted","activated"))
    ring=Target("ring",(482,180))
    floor=Scene("hideout",(Target("device",(471,182)),ring,Target("stash",(276,302))),inventory_closed=True)
    assert ring in run.verify_insertion(floor,zone,6.).targets
    run.close()


def test_portal_does_not_suppress_alternative_ai_decisions(tmp_path,monkeypatch):
    from play_runtime.vision_score_scene import options
    run=ScoreRun(tmp_path,FakeEncoder(),"settle_portal")
    zone=run.book.private_hub="HideoutA:1"
    run.book.stages.update(("atlas","selected","inserted","activated"))
    run.book.slot_tier=1
    other=Scene("hideout",(Target("device",(430,188)),Target("stash",(283,229))),inventory_closed=True)
    assert run.verify_insertion(other,zone,1.).targets==other.targets
    assert run.verify_insertion(other,"HideoutElse:3",1.).targets==other.targets
    keys=("move_left","move_up")
    field=Scene("hideout",(Target("ring",(449,169)),Target("ring",(530,210))),inventory_closed=True)
    choices=options(field,keys)
    probs=run.policy.probabilities
    selected=[]
    def choose(*a):
        p=probs(*a)
        selected.append({c.kind for c,v in zip(choices,p) if v>0})
        return int(np.argmax(p))
    monkeypatch.setattr(run.policy,"choose",choose)
    def pick(t):
        return run.offer(np.zeros((576,960,3),np.uint8),scene=field,captured=t,zone=zone,
                         kind="hideout",atlas=False,deaths=0,bound=keys)
    pick(2.)
    assert selected[-1]=={"click","wait","play"}
    run.book.slot_tier=None
    assert run.verify_insertion(other,zone,2.9).targets==other.targets
    pick(3.)
    assert selected[-1]=={"click","play","wait"}
    run.close()


def test_vendor_inventory_inspection_and_payment_are_optional(tmp_path,monkeypatch):
    from play_runtime.vision_score_scene import options
    run=ScoreRun(tmp_path,FakeEncoder(),"inspect")
    zone=run.book.private_hub="HideoutA:1"
    frame=np.zeros((576,960,3),np.uint8)
    probabilities=run.policy.probabilities
    visible=[]
    def record(*a):
        visible.append(probabilities(*a))
        return int(np.argmax(visible[-1]))
    monkeypatch.setattr(run.policy,"choose",record)
    def pick(t,scene):
        offer=run.offer(frame,scene=scene,captured=t,zone=zone,kind="hideout",atlas=False,deaths=0,bound=())
        assert len(visible[-1])==len(options(scene,()))
        return offer
    samples=Scene("vendor",(Target("unread",(188,161)),Target("unread",(188,189))))
    pick(2.,samples)
    assert len(visible[-1])==3 and min(visible[-1])>0
    run.supply.quote=(zone,(188,161),188178,5000,1,65)
    pick(3.,Scene("vendor",(Target("buy_t1",(188,161)),)))
    assert min(visible[-1])>0
    run.close()


def test_vendor_offer_uses_outcomes_for_that_specific_screen_and_keeps_both_choices(tmp_path,monkeypatch):
    from play_runtime.vision_score_scene import options
    frame=np.zeros((576,960,3),np.uint8)
    scene=Scene("vendor",(Target("buy_t1",(188,161)),))
    def estimate(root,label,amount):
        log=root/"score_rl"/"decisions.jsonl"
        log.parent.mkdir(parents=True)
        rows=[]
        for n in range(21):
            prior=dict(screen="vendor",session="s",captured=float(n),source="score_policy",
                       labels=[label],signals=[],action="wait",ack=True)
            rows.extend([dict(prior,event="decision",scores={}),dict(prior,event="result",scores={"delay":amount})])
        log.write_text("".join(json.dumps(r)+"\n" for r in rows))
        run=ScoreRun(root,FakeEncoder(),"shop")
        run.book.private_hub="HideoutA:1"
        run.supply.quote=("HideoutA:1",(188,161),188178,5000,1,65)
        monkeypatch.setattr(run.policy,"values",lambda s,a:np.array([1.,0.],np.float32))
        def choose(n,p):
            assert n==2 and np.all(p>0) and np.isclose(p.sum(),1.)
            return 1
        run.policy.rng=SimpleNamespace(choice=choose)
        offer=run.offer(frame,scene=scene,captured=7.,zone="HideoutA:1",kind="hideout",atlas=False,deaths=0,bound=())
        assert offer.action==options(scene,())[1]
        run.close()
        return offer.probability
    unseen=estimate(tmp_path/"unrelated","unread",-1.)
    neutral=estimate(tmp_path/"neutral","buy_t1",0.)
    failed_wait=estimate(tmp_path/"failed","buy_t1",-.5)
    assert unseen<.06 and .15<neutral<.5 and neutral<failed_wait<1.


def test_shifted_personal_stash_keeps_all_options_and_rejects_stale_clicks(tmp_path,monkeypatch):
    from play_runtime.vision_score_scene import options
    run=ScoreRun(tmp_path,FakeEncoder(),"settle")
    zone=run.book.private_hub="HideoutA:1"
    frame=np.zeros((576,960,3),np.uint8)
    keys=("move_left","move_up")
    floor=Scene("hideout",(Target("stash",(401,320)),),inventory_closed=True,signals=("bag_unmarked",))
    choices=options(floor,keys)
    probabilities=run.policy.probabilities
    visible=[]
    def record(*a):
        visible.append({c.kind for c,p in zip(choices,probabilities(*a)) if p>0})
        return 1
    monkeypatch.setattr(run.policy,"choose",record)
    def pick(t):
        return run.offer(frame,scene=floor,captured=t,zone=zone,kind="hideout",atlas=False,deaths=0,bound=keys)
    first=pick(2.)
    assert visible[-1]=={"play","click","wait"}
    run.ack(first,False,2.2,reason="target_shifted")
    pick(2.55)
    assert visible[-1]=={"play","click","wait"} and run.rejected==1 and not run.approved
    pick(5.)
    assert visible[-1]=={"play","click","wait"}
    run.close()


def test_death_frame_keeps_all_recent_decisions_when_results_are_frequent(tmp_path):
    from dataclasses import replace
    import time
    run=ScoreRun(tmp_path,FakeEncoder(),"long_death")
    offer=step(run,1.)
    now=time.time()
    for i in range(222):
        run.recent_combat.append(dict(t=now-14+i/16,session=run.session,instance=offer.zone,source="score_policy",
                                      captured=float(i),event="decision",screen="field",ack=True,
                                      action="flask" if not i else "move_left",signals=[]))
    run._log(replace(offer,screen="death"),"result",True,{"death":-12.})
    report=json.loads((run.log_path.parent/"death_review_latest.json").read_text(encoding="utf8"))
    assert report["death_verified"] and report["stats"]["flask_inputs"]==1
    assert report["stats"]["decision_frames"]==222
    run.close()


def test_selection_must_follow_node_click_and_survive_a_second_frame(tmp_path):
    from play_runtime.vision_score_scene import Option
    run=ScoreRun(tmp_path,FakeEncoder(),"selected")
    panel = Scene("atlas",signals=("atlas","selected"))
    key="HideoutA:1"
    assert "selected" in run.verify_insertion(panel,key,1.).signals
    run.arm_verification(SimpleNamespace(screen="atlas",zone=key, action=Option("click",label="node")),1.2)
    assert "selected" in run.verify_insertion(panel,key,1.4).signals
    assert "selected" in run.verify_insertion(panel,key,1.7).signals
    run.close()


def test_stone_transfer_keeps_confirmed_worker_receipt_after_ui_aim_delay(tmp_path):
    from dataclasses import replace
    from play_runtime.vision_score_scene import Option
    run = ScoreRun(tmp_path, FakeEncoder(), "transfer")
    offer = step(run, 1.)
    for approved, dispatch_ms, at, expected in [(True, 710, 1.86, True), (True, 850, 1.86, True),
                                                (False, 710, 1.86, False), (True, 710, 4.2, True)]:
        proposal = replace(offer, action=Option("transfer", label="stone"), screen="atlas")
        run.proposal = proposal
        run.pending = None
        run.ack(proposal, approved, at, stages_ms={"input": dispatch_ms, "worker": 150})
        assert (run.pending is proposal) == expected
    run.close()


def test_device_open_dispatched_in_time_still_needs_worker_and_two_portal_frames(tmp_path):
    from dataclasses import replace
    from play_runtime.vision_score_scene import Option
    run = ScoreRun(tmp_path,FakeEncoder(),"device_ack")
    zone = run.book.private_hub = "HideoutShrine:1"
    offer = replace(step(run,1.), screen="atlas",zone=zone,targets=("unread","activate"),
                    signals=("atlas","selected","occupied","slot_tier_one","inserted"),
                    action=Option("click",label="activate",point=(412,373)))
    run.proposal = offer
    run.ack(offer,False,1.893,stages_ms={"input":789,"worker":168})
    assert run.pending is None and run.activation is None
    for candidate in (
        replace(offer,zone="HideoutOther:2"),
        replace(offer,signals=("atlas","selected","occupied")),
        replace(offer,action=Option("click",label="node")),
    ):
        run.proposal = candidate
        run.ack(candidate,True,1.893,stages_ms={"input":789,"worker":168})
        assert run.activation is None
    run.pending = None
    run.proposal = offer
    run.ack(offer,True,1.893,stages_ms={"input":789,"worker":168})
    assert run.pending is offer and run.activation is not None
    assert "activated" not in run.book.stages and not run.book.cycles
    portal = Scene("hideout",(Target("ring",(420,210)),))
    assert not run.activation_confirmed(portal,zone,2.)
    assert run.activation_confirmed(portal,zone,2.5)
    run.close()


def test_combat_includes_recovery_evasion_and_attacks_at_all_life_levels(tmp_path,monkeypatch):
    from play_runtime.vision_score_scene import options
    run = ScoreRun(tmp_path,FakeEncoder(),"caldera")
    frame = np.zeros((576,960,3),np.uint8)
    controls = ("flask","move_up","move_left","mouse_right","dodge","skill_6")
    captured = []
    probabilities = run.policy.probabilities
    def record(*args):
        p = probabilities(*args)
        assert np.isfinite(p).all() and np.isclose(p.sum(),1.)
        captured.append(p)
        return p
    monkeypatch.setattr(run.policy,"probabilities",record)
    def choices(life,signals=("flask_liquid","life_confirmed"),bound=controls):
        scene = Scene("field",life=life,signals=signals,bars=((440,210,48),))
        run.offer(frame,scene=scene,captured=1.+len(captured),zone="MapCaldera:1",kind="combat",
                  atlas=True,deaths=0,bound=bound)
        assert len(captured[-1]) == len(options(scene,bound)) and np.all(captured[-1]>0)
        return {c.keys for c,p in zip(options(scene,bound),captured[-1]) if p>0}
    assert ("flask",) in choices(.99)
    assert ("flask",) in choices(.90)
    assert ("flask",) in choices(.99,())
    assert ("mouse_right",) in choices(.85)
    for life in (.66,.45,.30):
        allowed = choices(life)
        assert {("flask",),("dodge",),("move_up",)} <= allowed
        assert {(),("mouse_right",),("move_up","mouse_right")} <= allowed
    assert ("flask",) not in choices(.30,("flask_empty",))
    assert ("mouse_right",) in choices(.30,(),("mouse_right",))
    assert ("mouse_right",) in choices(.30,("flask_liquid",))
    assert () in choices(.30,bound=("flask","mouse_right"))
    from dataclasses import replace
    from play_runtime.vision_score_scene import Option
    base = run.proposal
    def accept(keys, t):
        offer = replace(base, captured=t-.1, action=Option("play",keys=keys))
        run.proposal = offer
        run.ack(offer,True,t)
        run.interrupt()
    accept(("flask",),len(captured)+.10)
    accept(("move_up",),len(captured)+.4)
    following = choices(.30)
    assert ("flask",) in following and ("dodge",) in following
    assert ("flask",) in choices(.30)
    run.close()


def test_late_transfer_restores_only_with_matching_worker_click_and_empty_to_occupied_slot(tmp_path):
    from datetime import datetime, timezone
    run = ScoreRun(tmp_path, FakeEncoder(), "restore")
    zone = "HideoutA:1"
    run.book.private_hub = run.book.zone = zone
    run.book.unfinished = "MapTrial:8"
    sid = "session_20260101T120000Z_000001_abcd01"
    folder = tmp_path / "vision_session_history"
    folder.mkdir()
    run.log_path.parent.mkdir(exist_ok=True)
    transfer = dict(t=109.86, session=sid, source="score_policy", event="decision", screen="atlas",
                    instance=zone, action="transfer/stone", ack=False, reason="late_ack", labels=["stone"],
                    signals=["atlas", "selected"], stages_ms={"input":710,"worker":150}, capture_to_ack_ms=860)
    observed = dict(transfer, t=110.6, ack=True, reason="", action="click/close",
                    signals=["atlas","selected","occupied"])
    click = dict(at_ms=9800, event="mouse_left", kind="click", duration_ms=149.)
    def verify(events, result, between=(), after=()):
        history = dict(session_id=sid, mode="practice", app_version="1.1.417",
                       started_at=datetime.fromtimestamp(100,timezone.utc).isoformat(), action_events=events)
        (folder / (sid + ".json")).write_text(json.dumps(history))
        run.log_path.write_text("".join(json.dumps(r)+"\n" for r in (transfer, *between, result, *after)))
        return run.restore_insertion(zone, 99.)
    assert not verify([], observed)
    assert not verify([dict(click, kind="mouse_curve")], observed)
    assert not verify([click, click], observed)
    assert not verify([dict(click, at_ms=10300)], observed)
    assert not verify([click], dict(observed, signals=["atlas","selected"]))
    assert not verify([click], dict(observed, session="other"))
    assert not verify([click], dict(observed, t=117.))
    rejected = dict(transfer, t=110., action="wait", reason="prediction_stale")
    duplicate = dict(transfer, t=110.8, signals=["atlas","selected","occupied"])
    assert verify([click], observed, between=(rejected,), after=(duplicate,))
    assert not run.totals and not run.book.cycles
    run.close()


def test_distinct_confirmed_boss_deaths_start_distinct_distance_baselines(tmp_path):
    run = ScoreRun(tmp_path, FakeEncoder(), "retry")
    frame = np.zeros((576, 960, 3), np.uint8)
    zone = "MapA:42"
    run.survey.boss_death_stamp = 100.
    first = Scene("field", life=1., goal_id="boss_retry", offset=(200, 20), remaining=200.)
    run._observe(frame, first, 10., zone, "combat", True, 0)
    old_key = run.landmark_key
    run.survey.boss_world = (40., 50.)
    run._observe(frame, Scene("field", life=1., offset=(30, 40)), 10.5, zone, "combat", True, 0)
    assert run.landmark_key == old_key
    assert run.landmark.previous is None
    run.survey.boss_death_stamp = 110.
    new = Scene("field", life=1., goal_id="boss_retry", offset=(70, 20), remaining=70.)
    run._observe(frame, new, 11., zone, "combat", True, 0)
    assert run.landmark_key != old_key
    assert run.landmark.best == 70.
    assert not run.rewards.get("approach")
    run.close()


def test_boss_registration_gap_preserves_key_without_replaying_distance(tmp_path, monkeypatch):
    run = ScoreRun(tmp_path, FakeEncoder(), "gap")
    zone = "MapA:42"
    frame = np.full((576, 960, 3), 25, np.uint8)
    mask = np.zeros((338, 640), np.uint8)
    run.reader.bind(frame, frame)
    run.survey.zone = run.book.unfinished = zone
    run.survey.boss_world = (95., 0.)
    run.survey.boss_death_stamp = 100.
    run.survey.pair = ((mask, (20, 0)), (mask.copy(), (60, 0)))
    results = iter(((95, 0), None))
    def observe(*args):
        offset = next(results)
        run.survey.goal = "boss_retry" if offset is not None else None
        run.survey.cost = SimpleNamespace(distance=95.) if offset is not None else None
        return offset
    monkeypatch.setattr(run.survey, "observe", observe)
    monkeypatch.setattr("play_runtime.vision_score_run._overlay_crop", lambda *args: (None, mask))
    monkeypatch.setattr("play_runtime.vision_score_run.wall_observation", lambda *args: mask)
    scene = Scene("field", life=1.)
    run._observe(frame, scene, 1., zone, "combat", True, 0)
    key = run.landmark_key
    assert run.landmark.previous == (95, 0)
    run._observe(frame, scene, 2., zone, "combat", True, 0)
    assert run.landmark_key == key and run.landmark.previous is None
    assert not hasattr(run.policy,"distance") and not run.rewards.get("approach")
    run.close()


def test_boss_retry_photo_requires_matching_confirmed_revive_and_boss_header(tmp_path, monkeypatch):
    import cv2
    run = ScoreRun(tmp_path, FakeEncoder(), "retry")
    zone = "MapA:42"
    run.survey.zone = run.book.unfinished = zone
    run.survey.pair_id = 0
    folder = run.log_path.parent / "evidence"
    folder.mkdir(parents=True)
    photo = folder / "death.jpg"
    assert cv2.imwrite(str(photo), np.zeros((576, 960, 3), np.uint8))
    stamp = photo.stat().st_mtime
    row = dict(instance=zone, source="score_policy", event="decision", screen="death",
               action="click/revive", ack=True, t=stamp + .2)
    monkeypatch.setattr("play_runtime.vision_score_run.health_bar", lambda _: ((40, 12, 15), None, 91))
    accepted = []
    monkeypatch.setattr(run.survey, "remember_boss_death", lambda z, f, t: accepted.append((z,t)))
    for i, modified in enumerate((dict(row, instance="MapA:41"), dict(row, ack=False),
                                  dict(row, t=stamp + 30), row)):
        run.log_path.write_text(json.dumps(modified)+"\n", encoding="utf8")
        run.restore_boss_goal(zone, 100. + 30*i)
    assert accepted == [(zone, stamp)]
    monkeypatch.setattr("play_runtime.vision_score_run.health_bar", lambda _: ((395, 13, 11), None, 91))
    run.restore_boss_goal(zone, 250.)
    assert len(accepted) == 1
    run.close()


def test_existing_insertion_can_recover_only_from_confirmed_current_zone_history(tmp_path):
    run=ScoreRun(tmp_path,FakeEncoder(),"next")
    key="HideoutA:1"
    run.book.private_hub=run.book.zone=key
    run.book.unfinished="MapTrial:8"
    sid="session_20261226T200111Z_000001_abcd01"
    history=tmp_path/"vision_session_history"
    history.mkdir()
    (history/(sid+".json")).write_text(json.dumps(dict(session_id=sid,mode="practice",app_version="1.1.386")))
    run.log_path.parent.mkdir(exist_ok=True)
    ack=dict(t=10.,session=sid,source="score_policy",event="decision",screen="atlas",instance=key,
             action="transfer/stone",ack=True,labels=["stone","close"],signals=["atlas","selected"])
    seen=dict(ack,t=11.,action="wait",signals=["atlas","selected","occupied","inserted","slot_tier_one"])
    def log(*events):
        run.log_path.write_text("".join(json.dumps(e)+"\n" for e in events))
    for receipt in (dict(ack,ack=False),dict(ack,screen="stash"),dict(ack,instance="HideoutX:4")):
        log(receipt,seen)
        assert not run.restore_insertion(key,1.)
    log(ack,seen,dict(ack,t=12.,action="click/activate"))
    assert not run.restore_insertion(key,1.)
    log(ack,seen)
    assert not run.restore_insertion(key,13.)
    assert run.restore_insertion(key,1.)
    assert run.book.stages=={"atlas","selected","inserted"}
    assert not run.totals and not run.book.cycles
    run.close()


def test_first_slot_observation_after_return_restores_receipt_without_awarding_stage(tmp_path):
    run = ScoreRun(tmp_path, FakeEncoder(), "restore_partial")
    zone = run.book.zone = run.book.private_hub = "HideoutA:1"
    run.book.last_clear = "MapTrial:10"
    run.book.cleared.add(run.book.last_clear)
    run.book.returned.add(run.book.last_clear)
    sid = "session_20260101T120000Z_000001_abcd01"
    folder = tmp_path / "vision_session_history"
    folder.mkdir()
    (folder / (sid + ".json")).write_text(json.dumps(dict(session_id=sid, mode="practice", app_version="1.1.425")))
    run.log_path.parent.mkdir(exist_ok=True)
    transfer = dict(t=10., session=sid, source="score_policy", event="decision", screen="atlas",
                    instance=zone, action="transfer/stone", ack=True, labels=["stone"], signals=["atlas", "selected"])
    occupied = dict(transfer, t=11., action="click/close", signals=["atlas", "selected", "occupied"])
    run.log_path.write_text(json.dumps(transfer)+"\n"+json.dumps(occupied)+"\n")
    assert run.restore_insertion(zone, 1.)
    assert "inserted" not in run.book.stages and not run.totals
    run.selection = (zone, 15., 1)
    button = Target("activate", (410, 350))
    panel = Scene("atlas", (button,), signals=("atlas", "selected", "occupied"))
    verified = Scene("atlas", (button,), signals=panel.signals + ("slot_tier_one",))
    assert button in run.verify_insertion(verified, zone, 17.).targets
    run.book.stages.add("inserted")
    assert button in run.verify_insertion(verified, zone, 19.).targets
    run.close()


def test_unknown_device_zone_cannot_match_an_absent_receipt(tmp_path):
    run = ScoreRun(tmp_path, FakeEncoder(), "unbound")
    button = Target("activate", (410, 350))
    panel = Scene("atlas", (button,), signals=("atlas", "selected", "occupied", "slot_tier_one"))
    for missing in (None, ""):
        run.book.private_hub = missing
        run.selection = (missing, 4., 1)
        result = run.verify_insertion(panel, missing, 5.)
        assert "inserted" not in result.signals
    run.close()


def test_incompatible_selected_node_cannot_discard_a_confirmed_device_receipt(tmp_path):
    run = ScoreRun(tmp_path, FakeEncoder(), "incompatible")
    zone = run.book.private_hub = run._device_receipt = "HideoutA:1"
    run.selection = (zone, 1., 1)
    incompatible = Scene("atlas", signals=("atlas", "selected", "tier_incompatible"))
    for t in (2., 3.):
        run.verify_insertion(incompatible, zone, t)
    assert run._device_receipt == zone
    empty = Scene("atlas", signals=("atlas", "selected", "bag_unmarked"))
    run.verify_insertion(empty, zone, 4.)
    assert run._device_receipt == zone
    run.verify_insertion(empty, zone, 5.)
    assert run._device_receipt is None
    run.close()


def test_mismatched_occupied_item_cancels_transfer_and_cannot_rearm(tmp_path):
    run=ScoreRun(tmp_path,FakeEncoder(),"changed_item")
    zone=run.book.private_hub=run._device_receipt="HideoutA:1"
    run.selection=run.insertion=(zone,1.,2)
    run.activation=(zone,1.,0)
    scene=Scene("atlas",(Target("activate",(398,385)),Target("close",(601,21))),
                signals=("atlas","selected","occupied","tier_incompatible"))
    for t in (2.,3.):
        fresh=run.verify_insertion(scene,zone,t)
        assert not run._device_receipt and not run.insertion and not run.activation
    run.close()


def test_mismatched_bag_keeps_both_options_and_a_new_action_cancels_old_activation(tmp_path):
    from play_runtime.vision_score_scene import Option
    run=ScoreRun(tmp_path,FakeEncoder(),"not_in_bag")
    zone=run.book.private_hub="HideoutA:1"
    run.selection=(zone,1.,2)
    run.verify_insertion(Scene("atlas",signals=("selected","slot_empty","bag_tier_mismatch")),zone,2.)
    floor=Scene("hideout",(Target("stash",(461,331)),Target("device",(401,251))),inventory_closed=True)
    assert run.verify_insertion(floor,zone,3.).targets==floor.targets
    for label in ("node","close","stone"):
        run.activation=(zone,4.,0)
        run.arm_verification(SimpleNamespace(screen="atlas",zone=zone,action=Option(
            "transfer" if label=="stone" else "click",label=label)),5.)
        assert not run.activation
    run.close()


def test_insertion_receipt_survives_log_growth_and_rotation_within_one_visit(tmp_path):
    run = ScoreRun(tmp_path, FakeEncoder(), "long_visit")
    zone = run.book.zone = run.book.private_hub = "HideoutA:1"
    run.book.unfinished = "MapTrial:8"
    sid = "session_20261227T104713Z_000001_9f32d8"
    folder = tmp_path / "vision_session_history"
    folder.mkdir()
    (folder / (sid + ".json")).write_text(json.dumps(dict(session_id=sid, mode="practice", app_version="1.1.426")))
    transfer = dict(t=10., session=sid, source="score_policy", event="decision", screen="atlas",
                    instance=zone, action="transfer/stone", ack=True, labels=["stone"], signals=["atlas", "selected"])
    occupied = dict(transfer, t=11., action="click/close", signals=["atlas", "selected", "occupied"])
    record = lambda row: json.dumps(row).encode() + b"\n"
    later = record(dict(transfer, t=12., screen="hideout", action="wait", signals=[], visual="a"*900)) * 2100
    assert len(later) > 2_097_152
    run.log_path.parent.mkdir(exist_ok=True)
    previous = run.log_path.with_suffix(".previous.jsonl")
    for rotated in (False, True):
        run._device_receipt = None
        if rotated:
            previous.write_bytes(record(transfer))
        run.log_path.write_bytes((b"" if rotated else record(transfer)) + record(occupied) + later)
        assert run.restore_insertion(zone, 1.)
        assert run._device_receipt == zone and not run.book.stages and not run.totals
    empty = dict(transfer, t=13., action="wait")
    for barrier in (record(dict(transfer, t=13., action="click/activate")),
                    record(dict(empty,signals=["selected","occupied","tier_incompatible"])),
                    record(dict(empty,ack=False,signals=["selected","occupied","tier_incompatible"])),
                    record(dict(transfer, t=13., action="click/activate", ack=False, reason="late_ack")),
                    record(dict(transfer, t=13., action="click/activate", ack=False, reason="worker_timeout")),
                    record(dict(transfer, t=13., instance="MapTrial:9")),
                    record(empty) + record(dict(empty, t=14.)),
                    b'{"source": "score_policy", "event":\n'):
        run.log_path.write_bytes(record(occupied) + later + barrier)
        assert not run.restore_insertion(zone, 1.)
    run.log_path.write_bytes(record(occupied) + later + record(empty) + record(empty))
    assert run.restore_insertion(zone, 1.)
    mismatch = dict(empty, t=14., signals=["atlas", "selected", "tier_incompatible"])
    run.log_path.write_bytes(record(occupied) + later + record(empty) + record(mismatch))
    assert run.restore_insertion(zone, 1.)
    run.log_path.write_bytes(record(occupied) + later)
    assert not run.restore_insertion(zone, 10.5)
    run.close()


def test_log_can_rotate_during_receipt_verification_without_restoring_old_proof(tmp_path, monkeypatch):
    run = ScoreRun(tmp_path, FakeEncoder(), "rotation")
    zone = run.book.zone = run.book.private_hub = "HideoutA:1"
    run.book.unfinished = "MapTrial:8"
    sid = "session_20261227T104713Z_000001_9f32d8"
    folder = tmp_path / "vision_session_history"
    folder.mkdir()
    (folder / (sid + ".json")).write_text(json.dumps(dict(session_id=sid, mode="practice", app_version="1.1.426")))
    transfer = dict(t=10., session=sid, source="score_policy", event="decision", screen="atlas",
                    instance=zone, action="transfer/stone", ack=True, labels=["stone"], signals=["atlas", "selected"])
    occupied = dict(transfer, t=11., action="wait", signals=["atlas", "selected", "occupied"])
    run.journal.append(transfer)
    run.journal.append(occupied)
    previous = run.log_path.with_suffix(".previous.jsonl")
    loads = json.loads
    def rotate_on_decode(*args, **kwargs):
        row = loads(*args, **kwargs)
        if row == occupied and not previous.exists():
            run.log_path.replace(previous)
            run.journal.append(dict(occupied, t=12., action="click/activate"))
        return row
    monkeypatch.setattr(json, "loads", rotate_on_decode)
    assert not run.restore_insertion(zone, 1.)
    assert previous.exists() and not run.journal.pending
    assert not run.restore_insertion(zone, 1.)
    assert not run._device_receipt and not run.book.stages and not run.totals
    run.close()


def test_confirmed_transfer_survives_closing_the_panel_after_first_occupied_frame(tmp_path):
    from play_runtime.vision_score_scene import Option
    run = ScoreRun(tmp_path, FakeEncoder(), "panel_close")
    zone = run.book.private_hub = "HideoutA:1"
    button = Target("activate", (410, 350))
    empty = Scene("atlas", signals=("atlas", "selected"))
    occupied = Scene("atlas", (button,), signals=("atlas", "selected", "occupied"))
    validated = Scene("atlas", (button,), signals=occupied.signals + ("slot_tier_one",))
    def accepted(kind, label, at):
        run.arm_verification(SimpleNamespace(screen="atlas", zone=zone, action=Option(kind, label=label)), at)
    accepted("click", "node", 1.)
    run.verify_insertion(empty, zone, 1.1)
    run.verify_insertion(empty, zone, 1.2)
    accepted("transfer", "stone", 1.3)
    assert button in run.verify_insertion(occupied, zone, 1.5).targets
    accepted("click", "close", 1.6)
    run.verify_insertion(Scene("hideout"), zone, 1.8)
    accepted("click", "node", 2.)
    run.verify_insertion(occupied, zone, 2.1)
    restored = run.verify_insertion(validated, zone, 2.3)
    assert button in restored.targets and "inserted" in restored.signals
    assert not run.totals
    run.close()


def test_stone_in_reopened_panel_needs_old_receipt_and_current_tier(tmp_path):
    from play_runtime.vision_score_scene import Option
    run=ScoreRun(tmp_path,FakeEncoder(),"reopen")
    key="HideoutA:1"
    run.book.private_hub=key
    item=Target("activate",(402,362))
    raw=Scene("atlas",targets=(item,),signals=("atlas","selected","occupied"))
    run.arm_verification(SimpleNamespace(screen="atlas",zone=key,action=Option("click",label="node")),1.)
    run.verify_insertion(raw,key,1.2)
    seen=Scene("atlas",targets=(item,),signals=raw.signals+("slot_tier_one",))
    run.book.stages.add("inserted")
    assert run.verify_insertion(seen,key,2.5).targets == (item,)
    run.close()


def test_keeping_confirmed_movement_only_rechecks_full_bar_for_a_new_choice(tmp_path,monkeypatch):
    run=ScoreRun(tmp_path,FakeEncoder(),"roles")
    calls=[]
    def take(t):
        def controls():
            calls.append(t)
            return ("move_up",)
        return run.offer(np.zeros((576,960,3),np.uint8),scene=Scene("field",life=1.),
                         captured=t,zone="MapA:1",kind="combat",atlas=True,deaths=0,bound=controls)
    monkeypatch.setattr(run.policy,"choose",lambda *a:2)
    first=take(1.)
    assert first.action.duration==1.6
    run.ack(first,True,1.12)
    assert take(1.3) is None
    assert take(2.) is None
    assert take(2.8) is not None
    assert calls==[1.,2.8]
    run.close()


def test_new_observations_prompt_a_fresh_choice_without_prescribing_attack(tmp_path,monkeypatch):
    from play_runtime.vision_score_scene import options
    run=ScoreRun(tmp_path,FakeEncoder(),"opportunity")
    scene=Scene("field",life=1.,offset=(23,149))
    idx=next(i for i,p in enumerate(options(scene,("move_up","move_left","mouse_right"))) if p.duration==1.6)
    monkeypatch.setattr(run.policy,"choose",lambda *a:idx)
    walk=step(run,1.,scene)
    run.ack(walk,True,1.11,stages_ms={"capture":10,"observe":42,"policy":11,"worker":19,"input":87})
    assert step(run,1.3,scene) is None
    monkeypatch.setattr(run.policy,"choose",lambda *a:0)
    monster=Scene("field",life=1.,bars=((480,145,70),))
    choice=step(run,1.5,monster)
    assert choice is not None and choice.action.kind=="wait"
    start,finish=map(json.loads,run.log_path.read_text(encoding="utf8").splitlines())
    assert start["capture_to_ack_ms"]==110
    assert start["stages_ms"]=={"capture":10,"observe":42,"policy":11,"worker":19,"input":87}
    assert "stages_ms" not in finish
    assert finish["decision_interval_ms"]==500 and finish["reassessed"]
    run.ack(choice,True,1.55)
    assert step(run,1.82,monster) is None
    hit=step(run,1.92,Scene("field",life=.70,bars=monster.bars))
    assert hit is not None and hit.action.kind=="wait"
    assert run.last_rewards["life"]<0
    run.close()


@pytest.mark.parametrize("mode",["steady","combat","changed","lag","rejoin","no_map","unconfirmed"])
def test_field_route_settles_only_verified_time_and_never_pays_for_cycles(tmp_path,monkeypatch,mode):
    run=ScoreRun(tmp_path,FakeEncoder(),"route")
    monkeypatch.setattr(run.policy,"choose",lambda *a:1)
    frame=np.zeros((576,960,3),np.uint8)
    def take(at,x,distance,goal=1,bars=()):
        flags=() if mode=="no_map" else ("tab_map_visible",)
        s=Scene("field",life=1.,offset=(x,-168),remaining=distance,goal_id=goal,signals=flags,bars=bars)
        p=run.offer(frame,scene=s,zone="MapCliff:1",kind="combat",atlas=True,deaths=0,
                    captured=at,bound=("move_up",))
        run.ack(p,True,at+.03)
    take(1.,163,240.)
    if mode=="rejoin":
        run.interrupt()
    t=5. if mode=="lag" else 2.
    take(t,163 if mode=="unconfirmed" else 218,297.,goal=2 if mode=="changed" else 1,
         bars=((342,230,49),) if mode=="combat" else ())
    if mode=="steady":
        assert -.14<=run.last_rewards["route_loss"]<0
        take(t+1,163,240.)
        assert run.last_rewards["route_recovered"]>0
        assert sum(run.totals.values())<=1e-6
        take(t+2,150,225.)
        assert not run.last_rewards.get("route_recovered") and run.last_rewards["approach"]>0
    else:
        assert not run.totals["route_loss"]
    run.close()


@pytest.mark.parametrize("cost,progress,penalty",[(240.,0.,False),(None,.05,False),(None,0.,True),(321.,0.,True)])
def test_repeat_cost_requires_no_verified_recovery_during_the_same_hold(tmp_path,monkeypatch,cost,progress,penalty):
    run=ScoreRun(tmp_path,FakeEncoder(),"crossing")
    monkeypatch.setattr(run.policy,"choose",lambda *a:1)
    def take(t,x,remaining):
        scene=Scene("field",life=1.,signals=("tab_map_visible",),goal_id=1,offset=(x,-168),remaining=remaining)
        return run.offer(np.zeros((576,960,3),np.uint8),scene=scene,zone="MapCliff:1",kind="combat",
                         atlas=True,deaths=0,captured=t,bound=("move_up",))
    run.ack(take(1.,218,297.),True,1.05)
    run.rewards.update({"loop":-.14,"explore":.09})
    if progress:
        run.rewards["approach"]=progress
    take(2.,163,cost)
    assert ("loop" in run.last_rewards)==penalty and run.last_rewards["explore"]==.09
    run.close()


def test_route_change_preceding_acknowledgment_never_earns_credit(tmp_path):
    run=ScoreRun(tmp_path,FakeEncoder(),"late-signal")
    run.ack_time=3.
    scene=Scene("field",life=1.,goal_id=2,offset=(150,0),remaining=200.,signals=("tab_map_visible",))
    old=SimpleNamespace(zone="MapA:7",screen="field",goal_id=2,captured=1.,
                        state=np.array([1.,.75,0.]),remaining=170.,signals=scene.signals)
    run._score_route(old,scene,"MapA:7",2.)
    assert not run.rewards and not run._route_balance
    run.close()


def test_measured_route_shortening_is_credited_once_even_when_direct_distance_increases(tmp_path,monkeypatch):
    run=ScoreRun(tmp_path,FakeEncoder(),"curved")
    monkeypatch.setattr(run.policy,"choose",lambda *a:1)
    def take(t,offset,cost):
        return run.offer(np.full((576,960,3),25,np.uint8),scene=Scene("field",life=1.,offset=offset,remaining=cost),
                         zone="MapGate:5",kind="combat",atlas=True,deaths=0,captured=t,bound=("move_down",))
    a=take(1.,(205,0),520.)
    run.ack(a,True,1.05)
    b=take(2.,(205,-45),478.)
    assert run.last_rewards["approach"]>0
    total=run.totals["approach"]
    run.ack(b,True,2.04)
    c=take(3.,(205,0),520.)
    assert not run.last_rewards.get("delay") and run.totals["approach"]==total
    run.ack(c,True,3.05)
    take(4.,(205,-45),478.)
    assert run.totals["approach"]==total
    run.close()


def test_prioritizing_ui_target_identity_keeps_other_click_available(tmp_path):
    from play_runtime.vision_score_scene import options, features
    run=ScoreRun(tmp_path,FakeEncoder(),"target")
    p=run.policy
    p.encoder.fill(.01)
    p.slow_encoder[:]=p.encoder
    s=Scene("stash",(Target("close",(294,35)),Target("tab",(342,68))),signals=("personal","bag_unmarked"))
    items=options(s,())
    x,a=features(np.full((576,960,3),25,np.uint8),s,items,[.02]*96,None)
    first=next(i for i,c in enumerate(items)if c.label=="close")
    last=next(i for i,c in enumerate(items)if c.label=="tab")
    before=p.probabilities(x,a)
    for _ in range(4):
        p.update(x,a[first],-.35,None,None)
    after=p.probabilities(x,a)
    assert after[first] < before[first] and after[last] > before[last]
    assert abs(p.values(x,a)[last]) < .2 * abs(p.values(x,a)[first])
    run.close()


def test_missing_supply_visible_to_neural_policy_and_earlier_maps_keep_coordinates(tmp_path):
    from play_runtime.vision_score_scene import (ACTION_DIM, PRE_MAP_STATE_DIM, STATE_DIM,
                                                features, options, action_groups)
    from play_runtime.vision_score_policy import ScorePolicy
    frame = np.full((576,960,3),25,np.uint8)
    def encode(signals):
        s = Scene("hideout",(Target("device",(454,235)),),signals=signals,offset=(40,-20))
        return features(frame,s,options(s,("move_up",)),[.03]*96,None)
    x,a = encode(())
    missing,other = encode(("bag_unmarked",))
    assert not np.array_equal(missing,x)
    np.testing.assert_array_equal(a,other)
    np.testing.assert_array_equal(x[-3:],missing[-3:])
    assert x.shape==(STATE_DIM,)
    old=ScorePolicy(tmp_path/"score_rl",PRE_MAP_STATE_DIM+3,ACTION_DIM,seed=9,group_by=action_groups)
    before=np.r_[x[:PRE_MAP_STATE_DIM],x[-3:]]
    next_state=before.copy()
    next_state[-2]=.08
    old.update(before,a[0],-.2,next_state,a)
    old.save()
    run=ScoreRun(tmp_path,FakeEncoder(),"migrate")
    policy=run.policy
    assert policy.updates==1
    np.testing.assert_array_equal(policy.replay[0][0],x)
    np.testing.assert_array_equal(policy.replay[0][3][-3:],next_state[-3:])
    np.testing.assert_allclose(policy.values(x,a),old.values(before,a),atol=1.e-6)
    np.testing.assert_allclose(policy.values(missing,a),policy.values(x,a),atol=1.e-6)
    run.close()
    restored=ScoreRun(tmp_path,FakeEncoder(),"restored")
    np.testing.assert_array_equal(restored.policy.replay[0][0],x)
    restored.close()


def test_only_observed_supply_advance_counts_and_does_not_force_a_hub_input(tmp_path,monkeypatch):
    run=ScoreRun(tmp_path,FakeEncoder(),"resource")
    zone="HideoutA:1"
    run.book.private_hub=zone
    run.book.closest[zone]=7.
    monkeypatch.setattr(run.policy,"choose",lambda *a:0)
    def offer(t,stock):
        s=Scene("hideout",targets=(Target("device",(440,170)),),offset=(0,7),
                signals=("bag_unmarked",) if stock else (),supply_offset=stock)
        return run.offer(np.zeros((576,960,3),np.uint8),scene=s,zone=zone,kind="hideout",
                         atlas=False,deaths=0,captured=t,bound=("move_up","move_down"))
    p=offer(1.,(6,135))
    assert p.action.kind=="wait" and "device" in p.targets and "stash" not in p.targets
    run.ack(p,True,1.03)
    p=offer(1.8,(6,93))
    assert run.totals["approach"]>0 and run.book.closest[zone]==7.
    before=run.totals["approach"]
    run.ack(p,True,1.9)
    p=offer(2.9,None)
    assert run.totals["approach"]==before
    assert run.landmark.previous==(0,7)
    run.close()


@pytest.mark.parametrize("receipt,approved",[(True,True),(False,True),(True,False)])
def test_vendor_supply_after_overtime_credits_only_the_verified_original_payment(tmp_path,monkeypatch,receipt,approved):
    run=ScoreRun(tmp_path,FakeEncoder(),"supply")
    key=run.book.private_hub=run.book.zone="HideoutA:1"
    run.book.kind="hideout"
    run.book.overtime_return=run.book.unfinished="MapD:1"
    def visit(t,targets=(),signals=()):
        monkeypatch.setattr(run.policy,"choose",lambda *args:int(bool(targets)))
        return run.offer(np.zeros((576,960,3),np.uint8),scene=Scene("vendor",targets,signals=signals),
                         zone=key,kind="hideout",atlas=False,deaths=0,captured=t,bound=())
    purchase=visit(1.,(Target("buy_t1",(98,118)),))
    run.ack(purchase,approved,1.1)
    waiting=visit(2.)
    run.ack(waiting,True,2.1)
    proof=("supplied","purchase_verified","purchased_tier_1") if receipt else ()
    visit(3.,signals=proof)
    visit(4.,signals=proof)
    run.close()
    rows=[json.loads(row) for row in run.log_path.read_bytes().splitlines()]
    paid=[(r["action"],r["scores"]["supplied"]) for r in rows if "supplied" in r["scores"]]
    assert paid==([("transfer/buy_t1",1.)] if receipt and approved else [])


@pytest.mark.parametrize("unfinished", ["", "MapD:1"])
def test_supply_requires_verified_transfer_and_does_not_pay_again_before_clear(tmp_path,monkeypatch,unfinished):
    run=ScoreRun(tmp_path,FakeEncoder(),"stock")
    key="HideoutA:1"
    run.book.private_hub=key
    run.book.unfinished=unfinished
    def take(t,signals,points=()):
        monkeypatch.setattr(run.policy,"choose",lambda *a:int(bool(points)))
        return run.offer(np.zeros((576,960,3),np.uint8),scene=Scene("stash",points,signals=signals),
                         zone=key,kind="hideout",atlas=False,deaths=0,captured=t,bound=())
    stocked=("personal","bag_unmarked","stock")
    full=("personal","bag_marked")
    item=(Target("stone",(54,221)),)
    for start in (1.,6.):
        move=take(start,stocked,item)
        assert move.action.kind=="transfer"
        run.ack(move,True,start+.05)
        take(start+.31,full)
        assert not run.rewards["supplied"]
        take(start+1.,full)
        assert run.totals["supplied"]==(1. if start==1. and not unfinished else 0.)
        assert run.book.supplied
        assert not run.totals["entered"]
        run.close()
        run=ScoreRun(tmp_path,FakeEncoder(),"stock_again")
    assert run.book.unfinished==unfinished
    run.close()


@pytest.mark.parametrize("signals",[("personal","bag_unmarked","stock"),("personal","bag_marked"),("bag_unmarked",)])
def test_stash_departure_does_not_imply_item_loss_or_supply(tmp_path,signals,monkeypatch):
    run=ScoreRun(tmp_path,FakeEncoder(),"storage")
    panel=Scene("stash",(Target("close",(294,33)),Target("tab",(77,56))),signals=signals)
    monkeypatch.setattr(run.policy,"choose",lambda *args:1)
    d=step(run,1.,panel)
    run.ack(d,True,1.05)
    step(run,2.,Scene("hideout"))
    assert not run.last_rewards and not run.book.supplied
    run.close()


def test_map_displacement_removes_false_delay_without_rewarding_loops(tmp_path,monkeypatch):
    from play_runtime import vision_score_run as mod
    frame=np.zeros((576,960,3),np.uint8)
    mask=np.zeros((338,640),np.uint8)
    mask[80:255,130:490]=(np.random.default_rng(14).random((175,360))<.04)
    run=ScoreRun(tmp_path,FakeEncoder(),"map-motion")
    monkeypatch.setattr(run.policy,"choose",lambda *args:1)
    monkeypatch.setattr(mod,"_overlay_crop",lambda *args:(None,None))
    monkeypatch.setattr(run.survey,"observe",lambda *args:None)
    def see(t,x):
        run.reader.bind(frame,frame,t)
        monkeypatch.setattr(mod,"wall_observation",lambda raw:np.roll(mask,x,axis=1))
        return run.offer(frame,scene=Scene("field",life=1.),captured=t,zone="MapTrial:1",
                         kind="combat",atlas=True,deaths=0,bound=("move_right",))
    run.ack(see(1.,0),True,1.01)
    run.ack(see(1.65,-6),True,1.66)
    assert "delay" not in run.last_rewards and not run.totals["explore"]
    run.ack(see(2.3,0),True,2.31)
    assert not run.totals["explore"] and not run.totals["approach"]
    run.ack(see(2.95,0),True,2.96)
    assert run.last_rewards["delay"] < 0
    run.ack(see(3.6,1),True,3.61)
    assert run.last_rewards["delay"] < 0
    see(5.7,-32)
    assert run.last_rewards["delay"] < 0
    run.close()


def test_dodge_by_itself_cannot_hide_the_goal_or_remove_time_costs(tmp_path,monkeypatch):
    run=ScoreRun(tmp_path,FakeEncoder(),"roll")
    monkeypatch.setattr(run.policy,"choose",lambda *a:1)
    def take(t):
        return run.offer(np.full((576,960,3),25,np.uint8),scene=Scene("field",life=1.,offset=(0,210)),
                         captured=t,zone="MapTrial:5",kind="combat",atlas=True,deaths=0,bound=("dodge",))
    roll=take(1.)
    assert roll.action.keys==("dodge",)
    run.ack(roll,True,1.05)
    after=take(2.)
    assert after.state[-3]==1.
    assert run.last_rewards["delay"]<0
    run.close()


def test_experience_credit_requires_repeated_real_gain_enemy_and_accepted_shot(tmp_path,monkeypatch):
    run=ScoreRun(tmp_path,FakeEncoder(),"small_gain")
    def see(t,edge,bars=()):
        frame=np.full((576,960,3),25,np.uint8)
        raw=np.full((1351,2560,3),38,np.uint8)
        raw[-12:-9,722:722+edge]=(124,171,200)
        run.reader.bind(frame,raw)
        scene=Scene("field",life=1.,bars=bars)
        return run.offer(frame,scene=scene,captured=t,zone="MapTrial:5",
                         kind="combat",atlas=True,deaths=0,bound=("mouse_right",))
    monkeypatch.setattr(run.policy,"choose",lambda state,actions,*a:int(len(actions)>1))
    p=see(1.,490)
    assert p.action.kind=="wait"
    run.ack(p,True,1.01)
    see(1.1,490)
    see(1.2,491)
    p=see(1.9,491,((460,150,65),))
    assert not run.totals["xp_progress"]
    assert run.enemy>0
    run.ack(p,True,1.94)
    see(2.1,493)
    assert not run.rewards["xp_progress"]
    see(2.2,491)
    see(2.4,492)
    p=see(2.7,492)
    assert run.totals["xp_progress"]>0
    record=json.loads(run.log_path.read_text(encoding="utf8").splitlines()[-1])
    assert record["bars"]==[[460,150,65]] and record["aim_on_bar"]
    assert record["xp_after"]>record["xp_before"]
    assert not run.totals["kill"]
    assert not run.killed
    credit=run.totals["xp_progress"]
    run.ack(p,True,2.8)
    see(3.1,491,((440,145,50),))
    see(3.2,492)
    p=see(3.6,492)
    assert run.totals["xp_progress"]==credit
    run.ack(p,False,3.7)
    see(5.3,498,((440,145,50),))
    see(5.8,498)
    assert run.totals["xp_progress"]==credit
    run.close()


def test_tracked_damage_requires_aim_and_a_unique_continuous_confirmed_width_loss(tmp_path,monkeypatch):
    from play_runtime.vision_score_scene import options
    for case in ("clean","crowd","missing","rebound","late","unrelated"):
        run=ScoreRun(tmp_path/case,FakeEncoder(),case)
        targets=((447,329,61),) + (((480,151,48),) if case=="unrelated" else ())
        scene=Scene("field",life=1.,bars=targets)
        pool=options(scene,("mouse_right",))
        px=(480,175) if case=="unrelated" else (447,353)
        idx=next(i for i,c in enumerate(pool) if c.point==px)
        monkeypatch.setattr(run.policy,"choose",lambda *args:idx)
        def take(t,bars):
            return run.offer(np.full((576,960,3),25,np.uint8),scene=Scene("field",life=1.,bars=bars),
                             zone="MapTest:8",kind="combat",atlas=True,deaths=0,captured=t,bound=("mouse_right",))
        p=take(1.,scene.bars)
        run.ack(p,True,1.16)
        monkeypatch.setattr(run.policy,"choose",lambda *args:0)
        bars=((446,338,20),)
        if case=="crowd":
            bars+=((456,337,48),)
        if case=="missing":
            bars=()
        t=2.19 if case=="late" else 1.36
        take(t,bars)
        assert not run.rewards["damage"]
        take(t+.23,((440,344,61 if case=="rebound" else 20),))
        take(t+.52,((438,351,20),))
        if case=="clean":
            assert 0.3<run.totals["damage"]<.5
        else:
            assert not run.totals["damage"]
        run.close()


def test_damage_and_kill_rewards_require_independent_progress_not_just_click_or_lost_target(tmp_path):
    run = ScoreRun(tmp_path, FakeEncoder(), "score_kill")
    run.attack_confirmed(.9)
    assert not run.resolve_combat(.5, .1, 1., 0)
    assert not run.resolve_combat(0., .1, 1.3, 0)
    assert not run.resolve_combat(0., .1, 1.6, 0)
    assert not run.resolve_combat(.6, .1, 2., 0)
    assert not run.resolve_combat(0., .115, 2.1, 0)
    assert run.resolve_combat(0., .115, 2.24, 0)
    assert not run.resolve_combat(0., .115, 2.4, 0)
    run.attack_confirmed(2.45)
    assert not run.resolve_combat(.5, .1, 2.5, 0)
    assert not run.resolve_combat(0., .115, 2.8, 0)
    assert not run.resolve_combat(0., .115, 3., 0)
    assert not run.resolve_combat(.3, .11, 3.1, 0)
    assert not run.resolve_combat(0., .14, 3.2, 1)
    assert not run.resolve_combat(0., .14, 3.5, 0)
    run.close()


def test_hideout_goal_reactivation_rebases_stale_saved_distance(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import portal_group_offset
    frame = np.zeros((576, 960, 3), np.uint8)
    hub = "HideoutShrine:1"
    run = ScoreRun(tmp_path, FakeEncoder(), "rebase-hub")
    run.book.zone = run.book.private_hub = hub
    run.book.closest[hub + "/supply"] = 10.63
    run.book.save()
    run.close()

    resumed = ScoreRun(tmp_path, FakeEncoder(), "rebase-hub-2")
    resumed.reader.bind(frame, frame)
    monkeypatch.setattr(resumed.policy, "choose", lambda *args: 1)

    def step(t, scene, bound=("move_down",)):
        offer = resumed.offer(
            frame, scene=scene, captured=t, zone=hub, kind="hideout", atlas=False, deaths=0, bound=bound
        )
        resumed.ack(offer, True, t + .03)
        return offer

    step(1., Scene("hideout", (Target("device", (460, 220)),), signals=("bag_unmarked",), supply_offset=(0, 175), inventory_closed=True))
    step(2., Scene("atlas", (Target("close", (600, 16)),), signals=("atlas",)), bound=())
    step(3., Scene("hideout", (Target("device", (460, 220)),), signals=("bag_unmarked",), supply_offset=(0, 175), inventory_closed=True))
    step(4., Scene("hideout", (Target("device", (460, 220)),), signals=("bag_unmarked",), supply_offset=(0, 130), inventory_closed=True))
    step(5., Scene("hideout", (Target("device", (460, 220)),), signals=("bag_unmarked",), supply_offset=(0, 100), inventory_closed=True))
    assert resumed.totals["approach"] > 0.
    resumed.close()


def test_device_repeat_view_survives_node_fade_in_and_inventory_only_close(tmp_path, monkeypatch):
    run = ScoreRun(tmp_path, FakeEncoder(), "device-repeat")
    zone = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    frame = np.zeros((576, 960, 3), np.uint8)
    floor = Scene("hideout", (Target("device", (450, 220)),), inventory_closed=True)
    atlas_two = Scene("atlas", (Target("node", (350, 200)), Target("node", (420, 210)), Target("close", (600, 15))), signals=("atlas",))
    atlas_five = Scene("atlas", tuple(Target("node", (320 + i * 20, 200)) for i in range(5)) + (Target("close", (600, 15)),), signals=("atlas",))
    inv_only = Scene("stash", (Target("close", (940, 35)),), signals=("inventory_only",))

    def step(t, scene, label=None):
        from play_runtime.vision_score_scene import options
        pool = options(scene, ())
        idx = next(i for i, c in enumerate(pool) if c.label == label) if label else 0
        monkeypatch.setattr(run.policy, "choose", lambda *args: idx)
        offer = run.offer(frame, scene=scene, captured=t, zone=zone, kind="hideout", atlas=False, deaths=0, bound=())
        run.ack(offer, True, t + .03)

    step(1., floor, "device")
    step(2., atlas_two)
    step(2.8, atlas_five, "close")
    step(3.3, inv_only)
    step(4., floor)
    assert not run.totals["repeat_view"]

    step(6., floor, "device")
    step(7., atlas_two)
    step(7.8, atlas_five, "close")
    step(8.3, inv_only)
    step(9., floor)
    assert not run.totals["repeat_view"]

    step(11., floor, "device")
    step(12., atlas_two)
    step(12.8, atlas_five, "close")
    step(13.3, inv_only, "close")
    step(14., floor)
    assert run.totals["repeat_view"] < 0.
    run.close()


def test_atlas_checked_state_distinguishes_policy_context_without_dropping_option(tmp_path, monkeypatch):
    from play_runtime import vision_session
    from play_runtime.vision_score_scene import options, features
    from play_runtime.vision_score_policy import InterfaceValue
    frame = np.zeros((576, 960, 3), np.uint8)
    run = ScoreRun(tmp_path, FakeEncoder(), "atlas-checked")
    zone = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    base_floor = Scene("hideout", (Target("device", (450, 220)),), signals=("atlas_check_available",), inventory_closed=True)

    before_scene = vision_session._attach_hideout_atlas_check(base_floor, run.atlas_progress)
    monkeypatch.setattr(run.policy, "choose", lambda *args: 1)
    first_offer = run.offer(frame, scene=before_scene, captured=1., zone=zone, kind="hideout", atlas=False, deaths=0, bound=())
    assert first_offer.action.label == "open_atlas_tree"
    run.ack(first_offer, True, 1.03)
    assert run.atlas_progress.checked is True

    after_scene = vision_session._attach_hideout_atlas_check(base_floor, run.atlas_progress)
    assert "atlas_check_available" not in after_scene.signals
    assert "atlas_checked" in after_scene.signals
    assert any(o.label == "open_atlas_tree" for o in options(after_scene, ()))
    x_before, _ = features(frame, before_scene, options(before_scene, ()), [.02] * 96, None)
    x_after, _ = features(frame, after_scene, options(after_scene, ()), [.02] * 96, None)
    assert not np.array_equal(x_before, x_after)

    mem = InterfaceValue(None)
    for t_idx, (sc, reward) in enumerate(((before_scene, 1.0), (after_scene, -0.2))):
        row = dict(source="score_policy", event="decision", ack=True, session="s", captured=float(t_idx + 1),
                   screen="hideout", signals=list(sc.signals), labels=["device"], action="panel/open_atlas_tree", scores={})
        mem.observe(row)
        mem.observe(dict(row, event="result", scores={"atlas_point" if reward > 0 else "repeat_view": reward}))
    v_before, _ = mem.estimate("hideout", before_scene.signals, ["device"], ["panel/open_atlas_tree"])
    v_after, _ = mem.estimate("hideout", after_scene.signals, ["device"], ["panel/open_atlas_tree"])
    assert v_before[0] > 0. and v_after[0] < 0.
    run.close()


def test_long_cast_snipe_hit_is_credited_once_beyond_075s_window(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import options
    run = ScoreRun(tmp_path, FakeEncoder(), "snipe-hit")
    bars = ((447, 329, 61),)
    controls = {"skill_6": "Snipe"}
    scene = Scene("field", life=1., bars=bars)
    pool = options(scene, controls)
    idx = next(i for i, c in enumerate(pool) if c.keys == ("skill_6",) and c.duration == 1.45)
    monkeypatch.setattr(run.policy, "choose", lambda *args: idx)
    frame = np.full((576, 960, 3), 25, np.uint8)
    shot = run.offer(frame, scene=scene, captured=1., zone="MapSnipe:1", kind="combat", atlas=True, deaths=0, bound=controls)
    assert shot.skill_name == "Snipe"
    run.ack(shot, True, 1.16)
    monkeypatch.setattr(run.policy, "choose", lambda *args: 0)
    run.offer(frame, scene=Scene("field", life=1., bars=((446, 336, 20),)), captured=2.25, zone="MapSnipe:1", kind="combat", atlas=True, deaths=0, bound=controls)
    run.offer(frame, scene=Scene("field", life=1., bars=((443, 341, 20),)), captured=2.70, zone="MapSnipe:1", kind="combat", atlas=True, deaths=0, bound=controls)
    first_total = run.totals["damage"]
    assert 0.3 < first_total < 0.5
    run.offer(frame, scene=Scene("field", life=1., bars=((443, 341, 8),)), captured=2.95, zone="MapSnipe:1", kind="combat", atlas=True, deaths=0, bound=controls)
    assert run.totals["damage"] == pytest.approx(first_total)
    run.close()


def test_flask_hit_immediately_after_use_still_credits_confirmed_net_recovery(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import options
    run = ScoreRun(tmp_path, FakeEncoder(), "flask-net-heal")
    frame = np.zeros((576, 960, 3), np.uint8)

    def step(t, hp, use=False):
        sc = Scene("field", life=hp, signals=("life_confirmed", "flask_liquid"))
        idx = next(i for i, c in enumerate(options(sc, ("flask",))) if c.keys == ("flask",)) if use else 0
        monkeypatch.setattr(run.policy, "choose", lambda *args: idx)
        offer = run.offer(frame, scene=sc, captured=t, zone="MapHeal:1", kind="combat", atlas=True, deaths=0, bound=("flask",))
        if offer:
            run.ack(offer, True, t + .035)

    step(1., 1.)
    step(2., .50, True)
    step(2.2, .35)
    step(2.9, .75)
    step(3.5, .90)
    run.close()
    gains = [r for r in map(json.loads, run.log_path.read_bytes().splitlines()) if r["scores"].get("life", 0) > 0]
    assert all(r["action"] == "flask" and r["captured"] == 2. for r in gains)
    assert sum(r["scores"]["life"] for r in gains) == pytest.approx(.40)


def test_device_repeat_view_survives_empty_close_to_node_fade_in(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import options
    run = ScoreRun(tmp_path, FakeEncoder(), "atlas-fade-in")
    zone = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    run.book.stages.add("atlas")
    frame = np.zeros((576, 960, 3), np.uint8)
    floor = Scene("hideout", (Target("device", (450, 220)),), inventory_closed=True)
    atlas_close_only = Scene("atlas", (Target("close", (600, 15)),), signals=("atlas",))
    atlas_with_node = Scene("atlas", (Target("node", (350, 200)), Target("close", (600, 15))), signals=("atlas",))

    def step(t, scene, label=None):
        pool = options(scene, ())
        idx = next(i for i, c in enumerate(pool) if c.label == label) if label else 0
        monkeypatch.setattr(run.policy, "choose", lambda *args: idx)
        offer = run.offer(frame, scene=scene, captured=t, zone=zone, kind="hideout", atlas=False, deaths=0, bound=())
        run.ack(offer, True, t + .03)

    for start in (1., 6.):
        step(start, floor, "device")
        step(start + 1., atlas_close_only)
        step(start + 1.8, atlas_with_node, "close")
        step(start + 2.8, floor)
    assert run.totals["repeat_view"] < 0.
    run.close()


@pytest.mark.parametrize("atlas_state", ["node_exposed", "selected_unmarked", "just_opened_close_only"])
def test_setup_lost_charged_after_supply_when_closing_uninserted_atlas_with_exhausted_stages(tmp_path, monkeypatch, atlas_state):
    from play_runtime.vision_score_scene import options
    run = ScoreRun(tmp_path, FakeEncoder(), f"setup-lost-{atlas_state}")
    zone = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    run.book.supplied = True
    run.book.stages.update(("hideout", "stash", "vendor", "supplied", "atlas", "selected"))
    frame = np.zeros((576, 960, 3), np.uint8)
    floor = Scene("hideout", (Target("device", (450, 220)),), inventory_closed=True)
    if atlas_state == "node_exposed":
        atlas_scene = Scene("atlas", (Target("node", (350, 200)), Target("close", (600, 16))), signals=("atlas",))
    elif atlas_state == "selected_unmarked":
        atlas_scene = Scene("atlas", (Target("close", (600, 16)),), signals=("atlas", "selected", "bag_unmarked"))
    else:
        atlas_scene = Scene("atlas", (Target("close", (600, 16)),), signals=("atlas",))

    def step(t, scene, label=None):
        pool = options(scene, ())
        idx = next(i for i, c in enumerate(pool) if c.label == label) if label else 0
        monkeypatch.setattr(run.policy, "choose", lambda *args: idx)
        offer = run.offer(frame, scene=scene, captured=t, zone=zone, kind="hideout", atlas=False, deaths=0, bound=())
        run.ack(offer, True, t + .05)

    step(1., floor, "device")
    step(2., atlas_scene, "close")
    step(3., floor)
    assert run.totals["setup_lost"] < 0.
    run.close()


def test_atlas_checked_open_atlas_tree_always_credits_repeat_view_to_opener(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import options
    run = ScoreRun(tmp_path, FakeEncoder(), "atlas-checked-repeat")
    zone = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    frame = np.zeros((576, 960, 3), np.uint8)
    first_floor = Scene("hideout", (Target("device", (450, 220)),), signals=("atlas_check_available",), inventory_closed=True)
    floor = Scene("hideout", (Target("device", (450, 220)),), signals=("atlas_check_available", "atlas_checked"), inventory_closed=True)
    tree_plain = Scene("atlas_tree", (Target("close", (600, 16)),), signals=("atlas_close_ready",))
    tree_covered = Scene("atlas_tree", (Target("close", (600, 16)),), signals=("atlas_close_ready", "covered_title"))

    def step(t, scene, label=None):
        pool = options(scene, ())
        idx = next(i for i, c in enumerate(pool) if c.label == label) if label else 0
        monkeypatch.setattr(run.policy, "choose", lambda *args: idx)
        offer = run.offer(frame, scene=scene, captured=t, zone=zone, kind="hideout", atlas=False, deaths=0, bound=())
        run.ack(offer, True, t + .03)

    run.recover(zone, .5, "menu_or_edit")

    step(1., first_floor, "open_atlas_tree")
    step(1.5, tree_plain)
    step(2.2, tree_covered, "close_atlas_tree")
    step(2.6, floor)
    assert run.totals["repeat_view"] == 0.

    step(3.5, floor, "open_atlas_tree")
    step(4.0, tree_plain)
    step(4.7, tree_covered, "close_atlas_tree")
    step(5.1, floor)

    run.recover(zone, 6.0, "menu_or_edit")

    step(40., floor, "open_atlas_tree")
    step(40.4, tree_covered, "close")
    step(40.8, floor)

    run.close()
    delayed = [json.loads(line) for line in run.log_path.read_bytes().splitlines()]
    opener_penalties = [
        r for r in delayed
        if r.get("event") in ("result", "delayed_result") and r.get("action") == "panel/open_atlas_tree" and r["scores"].get("repeat_view", 0.) < 0.
    ]
    assert len(opener_penalties) == 2


def test_setup_lost_skips_uninserted_atlas_close_when_bag_tier_mismatch(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import options
    run = ScoreRun(tmp_path, FakeEncoder(), "setup-mismatch")
    zone = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    run.book.supplied = True
    frame = np.zeros((576, 960, 3), np.uint8)
    floor = Scene("hideout", (Target("device", (450, 220)),), inventory_closed=True)
    mismatch_atlas = Scene("atlas", (Target("close", (600, 16)),), signals=("atlas", "selected", "bag_tier_mismatch"))

    def step(t, scene, label=None):
        pool = options(scene, ())
        idx = next(i for i, c in enumerate(pool) if c.label == label) if label else 0
        monkeypatch.setattr(run.policy, "choose", lambda *args: idx)
        offer = run.offer(frame, scene=scene, captured=t, zone=zone, kind="hideout", atlas=False, deaths=0, bound=())
        run.ack(offer, True, t + .05)

    step(1., floor, "device")
    step(2., mismatch_atlas, "close")
    step(3., floor)
    assert run.totals["setup_lost"] == 0.
    run.close()


def test_setup_lost_fast_close_and_open_select_close_net_score_strictly_negative(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import features, options
    run = ScoreRun(tmp_path, FakeEncoder(), "setup-lost-net")
    zone = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    frame = np.zeros((576, 960, 3), np.uint8)
    floor = Scene("hideout", (Target("device", (450, 220)),), inventory_closed=True)
    atlas_nodes = Scene("atlas", (Target("node", (350, 200)), Target("close", (600, 16))), signals=("atlas",))
    atlas_selected = Scene("atlas", (Target("close", (600, 16)),), signals=("atlas", "selected", "bag_unmarked"))

    def step(t, scene, label=None):
        pool = options(scene, ())
        idx = next(i for i, c in enumerate(pool) if c.label == label) if label else 0
        monkeypatch.setattr(run.policy, "choose", lambda *args: idx)
        offer = run.offer(frame, scene=scene, captured=t, zone=zone, kind="hideout", atlas=False, deaths=0, bound=())
        run.ack(offer, True, t + .05)
        return offer

    run.book.observe(zone, "hideout", False, 0, {"atlas", "selected"})
    run.book.observe(zone, "hideout", False, 0, {"supplied"})
    before_total = sum(run.totals.values())

    step(1., floor, "device")
    step(1.3, atlas_nodes, "node")
    step(4.0, atlas_selected, "close")
    step(4.3, floor)
    after_cycle1 = sum(run.totals.values())
    assert run.totals["setup_lost"] <= -1.9
    assert after_cycle1 - before_total <= -.25

    step(6., floor, "device")
    step(6.3, atlas_nodes, "close")
    step(6.6, floor)
    assert sum(run.totals.values()) - after_cycle1 <= -.3

    atlas_pool = options(atlas_nodes, ())
    ax, avecs = features(frame, atlas_nodes, atlas_pool, [.01] * 96, None)
    run.policy.update(ax, avecs[next(i for i, c in enumerate(atlas_pool) if c.label == "node")], .65, ax, avecs)
    run.policy.update(ax, avecs[next(i for i, c in enumerate(atlas_pool) if c.label == "close")], -.35, ax, avecs)
    atlas_probs = run.policy.probabilities(ax, avecs)
    node_idx = next(i for i, c in enumerate(atlas_pool) if c.label == "node")
    close_idx = next(i for i, c in enumerate(atlas_pool) if c.label == "close")
    assert atlas_probs[node_idx] > atlas_probs[close_idx]
    run.close()


def test_hideout_excludes_interface_value_and_normalizes_move_groups_only_with_targets(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import _DIRECTIONS, action_groups, features, options
    run = ScoreRun(tmp_path, FakeEncoder(), "hideout-groups")
    zone = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    frame = np.zeros((576, 960, 3), np.uint8)
    bounds = tuple({k for d in _DIRECTIONS for k in d})

    hub_with_device = Scene("hideout", (Target("device", (450, 220)),), signals=("tab_map_visible",), inventory_closed=True, offset=(11., 2.))
    hub_empty = Scene("hideout", (), signals=("tab_map_visible",), inventory_closed=True, offset=(90., 2.))
    field_scene = Scene("field", (Target("ring", (450, 220)),), life=1.)

    row = dict(source="score_policy", event="decision", ack=True, session="s", captured=1.,
               screen="hideout", signals=["tab_map_visible"], labels=["device"], action="move_up", scores={})
    run.interface.observe(row)
    run.interface.observe(dict(row, event="result", scores={"approach": .5}))
    captured_adj = []
    def spy_choose(state, vecs, *adj):
        captured_adj.append(adj)
        return 0
    monkeypatch.setattr(run.policy, "choose", spy_choose)
    run.offer(frame, scene=hub_with_device, captured=2., zone=zone, kind="hideout", atlas=False, deaths=0, bound=bounds)
    assert captured_adj[-1] == ()

    pool_dev = options(hub_with_device, bounds)
    x_dev, v_dev = features(frame, hub_with_device, pool_dev, [.01] * 96, None)
    assert len(np.unique(action_groups(v_dev, x_dev), axis=0)) < len(np.unique(action_groups(v_dev), axis=0))
    p_dev = run.policy.probabilities(x_dev, v_dev)
    dev_total_p = sum(p_dev[i] for i, c in enumerate(pool_dev) if c.label == "device")
    assert dev_total_p >= .18

    pool_empty = options(hub_empty, bounds)
    x_emp, v_emp = features(frame, hub_empty, pool_empty, [.01] * 96, None)
    assert np.array_equal(action_groups(v_emp, x_emp), action_groups(v_emp))

    pool_fld = options(field_scene, bounds)
    x_fld, v_fld = features(frame, field_scene, pool_fld, [.01] * 96, None)
    assert np.array_equal(action_groups(v_fld, x_fld), action_groups(v_fld))
    run.close()


def test_hideout_non_target_waypoint_or_checked_stash_keeps_eight_move_groups(tmp_path):
    from play_runtime.vision_score_scene import _DIRECTIONS, action_groups, features, options

    frame = np.zeros((576, 960, 3), np.uint8)
    bounds = tuple({k for d in _DIRECTIONS for k in d})

    for scene in (
        Scene("hideout", (Target("waypoint", (700, 200)),), signals=("bag_unmarked",), inventory_closed=True, offset=(120., 40.)),
        Scene("hideout", (Target("waypoint", (700, 200)), Target("stash", (308, 278))), signals=("bag_unmarked", "supply_empty_tier"), inventory_closed=True, offset=(120., 40.)),
        Scene("hideout", (Target("stash", (308, 278)),), signals=("bag_unmarked", "supply_seek_vendor"), inventory_closed=True, offset=(120., 40.)),
        Scene("hideout", (Target("stash", (308, 278)), Target("ring", (500, 220))), signals=("bag_unmarked", "supply_check_device", "stale_portal"), inventory_closed=True, offset=(120., 40.)),
        Scene("hideout", (Target("stash", (308, 278)),), signals=(), inventory_closed=True, offset=(0., -120.)),
    ):
        pool = options(scene, bounds)
        x, v = features(frame, scene, pool, [.01] * 96, None)
        assert np.array_equal(action_groups(v, x), action_groups(v))

    for active_scene in (
        Scene("hideout", (Target("stash", (308, 278)),), signals=("bag_unmarked",), inventory_closed=True, offset=(20., 30.)),
        Scene("hideout", (Target("device", (450, 220)),), signals=("bag_unmarked",), inventory_closed=True, offset=(11., 2.)),
        Scene("hideout", (Target("ring", (500, 220)),), signals=(), inventory_closed=True, offset=(11., 2.)),
        Scene("hideout", (Target("supply_vendor", (681, 71)), Target("stash", (308, 278))), signals=("bag_unmarked", "supply_seek_vendor"), inventory_closed=True, offset=(30., 10.)),
    ):
        pool = options(active_scene, bounds)
        x, v = features(frame, active_scene, pool, [.01] * 96, None)
        assert len(np.unique(action_groups(v, x), axis=0)) < len(np.unique(action_groups(v), axis=0))


def test_hideout_landmark_target_shuttle_oscillation_yields_nonpositive_net_score(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import options
    run = ScoreRun(tmp_path, FakeEncoder(), "shuttle-guard")
    zone = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    frame = np.zeros((576, 960, 3), np.uint8)
    bounds = ("move_up", "move_down", "move_left", "move_right")

    def step(t, offset, has_device=True, move="move_up"):
        targets = (Target("device", (460, 210)),) if has_device else ()
        sc = Scene("hideout", targets=targets, signals=("tab_map_visible",), inventory_closed=True, offset=offset)
        pool = options(sc, bounds)
        idx = next(i for i, c in enumerate(pool) if c.kind == "play" and "+".join(c.keys) == move)
        monkeypatch.setattr(run.policy, "choose", lambda *args: idx)
        offer = run.offer(frame, scene=sc, captured=t, zone=zone, kind="hideout", atlas=False, deaths=0, bound=bounds)
        run.ack(offer, True, t + .03)

    step(1., (24., 16.))
    step(2., (8., 8.))
    initial_approach = run.totals["approach"]
    assert initial_approach > 0.

    for cycle in range(3):
        base = 3. + cycle * 3.
        step(base, (24., 16.), has_device=False, move="move_down")
        step(base + 1., (8., 8.), has_device=True, move="move_up")

    assert run.totals["regained"] == 0.
    assert run.totals["recovered_distance"] == 0.
    assert run.totals["approach"] == pytest.approx(initial_approach)
    assert sum(run.totals.values()) < initial_approach
    run.close()


def test_review_patch_incremental_creep_oob_targets_and_bonus_reset(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import _DIRECTIONS, action_groups, features, options
    run = ScoreRun(tmp_path, FakeEncoder(), "creep-and-oob")
    zone = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    frame = np.zeros((576, 960, 3), np.uint8)
    bounds = tuple({k for d in _DIRECTIONS for k in d})

    oob_hub = Scene("hideout", (Target("device", (955, 220)),), signals=("tab_map_visible",), inventory_closed=True, offset=(30., 0.))
    pool_oob = options(oob_hub, bounds)
    assert all(c.label != "device" for c in pool_oob)
    x_oob, v_oob = features(frame, oob_hub, pool_oob, [.01] * 96, None)
    assert np.array_equal(action_groups(v_oob, x_oob), action_groups(v_oob))

    def move_step(t, x_off):
        sc = Scene("hideout", (Target("device", (460, 210)),), signals=("tab_map_visible",), inventory_closed=True, offset=(x_off, 0.))
        pool = options(sc, bounds)
        idx = next(i for i, c in enumerate(pool) if c.kind == "play" and c.keys == ("move_up",))
        monkeypatch.setattr(run.policy, "choose", lambda *args: idx)
        offer = run.offer(frame, scene=sc, captured=t, zone=zone, kind="hideout", atlas=False, deaths=0, bound=bounds)
        run.ack(offer, True, t + .03)

    for i, x_off in enumerate((30., 28., 26., 24.)):
        move_step(1. + i, x_off)
    assert run.totals["approach"] > 0.

    run.book.supplied = True
    floor = Scene("hideout", (Target("device", (450, 220)),), inventory_closed=True)
    atlas_nodes = Scene("atlas", (Target("node", (350, 200)), Target("close", (600, 16))), signals=("atlas",))
    atlas_mismatch = Scene("atlas", (Target("close", (600, 16)),), signals=("atlas", "selected", "bag_tier_mismatch"))

    def ui_step(t, scene, label=None):
        pool = options(scene, ())
        idx = next(i for i, c in enumerate(pool) if c.label == label) if label else 0
        monkeypatch.setattr(run.policy, "choose", lambda *args: idx)
        offer = run.offer(frame, scene=scene, captured=t, zone=zone, kind="hideout", atlas=False, deaths=0, bound=())
        run.ack(offer, True, t + .05)

    ui_step(10., floor, "device")
    ui_step(10.5, atlas_mismatch, "close")
    ui_step(11., floor)
    assert run._uninserted_setup_bonus == 0.
    ui_step(13., floor, "device")
    ui_step(13.5, atlas_nodes, "close")
    ui_step(14., floor)
    assert run.totals["setup_lost"] == pytest.approx(-.35)
    run.close()


def test_second_review_first_frame_slot_empty_close_detour_balance_and_unpending_bonus_reset(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import options
    run = ScoreRun(tmp_path, FakeEncoder(), "second-review")
    zone = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    run.book.supplied = True
    frame = np.zeros((576, 960, 3), np.uint8)
    floor = Scene("hideout", (Target("device", (450, 220)),), inventory_closed=True)
    atlas_nodes = Scene("atlas", (Target("node", (350, 200)), Target("close", (600, 16))), signals=("atlas",))
    atlas_first_slot_empty = Scene("atlas", (Target("close", (600, 16)),), signals=("atlas", "selected", "slot_empty"))

    def ui_step(t, scene, label=None, approve=True):
        pool = options(scene, ())
        idx = next(i for i, c in enumerate(pool) if c.label == label) if label else 0
        monkeypatch.setattr(run.policy, "choose", lambda *args: idx)
        offer = run.offer(frame, scene=scene, captured=t, zone=zone, kind="hideout", atlas=False, deaths=0, bound=())
        if offer is not None:
            run.ack(offer, approve, t + .05)
        return offer

    ui_step(1., floor, "device")
    ui_step(1.3, atlas_nodes, "node")
    run.selection = (zone, 1.3, 1)
    ui_step(4.0, atlas_first_slot_empty, "close")
    ui_step(4.3, floor)
    assert run.totals["setup_lost"] <= -1.9
    assert sum(run.totals.values()) <= -.35 + 1e-9

    ui_step(6., floor, "device")
    rejected = ui_step(6.3, atlas_nodes, "close", approve=False)
    assert rejected is not None and run.pending is None
    run._uninserted_setup_bonus = .9
    ui_step(7., floor)
    assert run._uninserted_setup_bonus == 0.

    bounds = ("move_up", "move_down")
    run2 = ScoreRun(tmp_path / "m", FakeEncoder(), "detour-keep")
    run2.book.zone = run2.book.private_hub = zone
    run2.book.kind = "hideout"
    def move2(t, y_off, has_stash=True, key="move_up"):
        targets = (Target("stash", (460, 210)),) if has_stash else ()
        sc = Scene("hideout", targets, signals=("tab_map_visible", "bag_unmarked"), inventory_closed=True, offset=(0., y_off), supply_offset=(0., y_off))
        pool = options(sc, bounds)
        idx = next(i for i, c in enumerate(pool) if c.kind == "play" and c.keys == (key,))
        monkeypatch.setattr(run2.policy, "choose", lambda *args: idx)
        offer = run2.offer(frame, scene=sc, captured=t, zone=zone, kind="hideout", atlas=False, deaths=0, bound=bounds)
        run2.ack(offer, True, t + .03)

    move2(1., 24., True, "move_up")
    move2(2., 40., False, "move_down")
    assert run2.totals["detour"] < 0.
    move2(3., 40., False, "move_down")
    assert run2.totals["delay"] < 0.
    move2(4., 25., False, "move_up")
    assert run2.totals["recovered_distance"] == 0. and run2.totals["regained"] == 0.
    assert run2._hub_distance is not None and run2._hub_delay is not None
    move2(5., 15., True, "move_up")
    assert run2.totals["approach"] > 0. and (run2.totals["regained"] + run2.totals["recovered_distance"]) > 0.
    run.close()
    run2.close()


def test_hideout_landmark_switch_rebases_target_best_and_ignores_unrelated_targets(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import options
    run = ScoreRun(tmp_path, FakeEncoder(), "hub-rebase-target-match")
    zone = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    frame = np.zeros((576, 960, 3), np.uint8)
    bounds = ("move_up", "move_down")

    def move(t, dist, signals=(), targets=(), key="move_up"):
        off = (0., dist)
        sc = Scene("hideout", targets, signals=("tab_map_visible", *signals), inventory_closed=True, offset=off, supply_offset=off)
        pool = options(sc, bounds)
        idx = next(i for i, c in enumerate(pool) if c.kind == "play" and c.keys == (key,))
        monkeypatch.setattr(run.policy, "choose", lambda *args: idx)
        offer = run.offer(frame, scene=sc, captured=t, zone=zone, kind="hideout", atlas=False, deaths=0, bound=bounds)
        run.ack(offer, True, t + .03)

    move(1., 30., targets=(Target("device", (450, 220)),))
    move(2., 12., targets=(Target("device", (450, 220)),))
    assert run.totals["approach"] > 0.

    move(3., 195., signals=("bag_unmarked",), targets=(Target("stash", (450, 300)),), key="move_down")
    move(4., 195., signals=("supply_seek_vendor",), targets=(Target("supply_vendor", (450, 300)),), key="move_down")

    before_return_approach = run.totals["approach"]
    move(5., 195., signals=("supplied",), targets=(Target("waypoint", (300, 350)), Target("stash", (420, 350))))
    assert zone not in run._hub_target_best
    move(6., 80., signals=("supplied",), targets=(Target("waypoint", (300, 350)),))
    move(7., 20., signals=("supplied",), targets=(Target("device", (450, 220)),))
    assert run.totals["approach"] > before_return_approach
    run.close()


def test_hideout_device_goal_tracks_detour_recovery_and_rebases_after_atlas_close(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import options
    run = ScoreRun(tmp_path, FakeEncoder(), "hub-device-detour")
    zone = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    run.book.supplied = True
    frame = np.zeros((576, 960, 3), np.uint8)
    bounds = ("move_up", "move_down")

    def move(t, dist, has_device=True, key="move_up"):
        targets = (Target("device", (450, 220)),) if has_device else ()
        sc = Scene("hideout", targets, signals=("tab_map_visible",), inventory_closed=True, offset=(0., dist))
        pool = options(sc, bounds)
        idx = next(i for i, c in enumerate(pool) if c.kind == "play" and c.keys == (key,))
        monkeypatch.setattr(run.policy, "choose", lambda *args: idx)
        offer = run.offer(frame, scene=sc, captured=t, zone=zone, kind="hideout", atlas=False, deaths=0, bound=bounds)
        run.ack(offer, True, t + .03)

    move(1., 30., True, "move_up")
    assert run.landmark_key == f"{zone}/device"
    move(2., 50., False, "move_down")
    assert run.totals["detour"] < 0.
    move(3., 50., False, "move_down")
    assert run.totals["delay"] < 0.
    move(4., 18., True, "move_up")
    assert run.totals["approach"] > 0.
    assert run.totals["recovered_distance"] > 0. and run.totals["regained"] > 0.

    atlas_sc = Scene("atlas", (Target("close", (600, 16)),), signals=("atlas",))
    pool = options(atlas_sc, ())
    monkeypatch.setattr(run.policy, "choose", lambda *args: next(i for i, c in enumerate(pool) if c.label == "close"))
    off = run.offer(frame, scene=atlas_sc, captured=5., zone=zone, kind="hideout", atlas=False, deaths=0, bound=())
    run.ack(off, True, 5.03)

    before = run.totals["approach"]
    move(6., 106., False, "move_up")
    move(7., 75., True, "move_up")
    assert run.totals["approach"] > before
    run.close()


def test_field_frontier_continues_approach_and_route_when_goal_id_drops_to_none(tmp_path, monkeypatch):
    run = ScoreRun(tmp_path, FakeEncoder(), "frontier-none-keep")
    monkeypatch.setattr(run.policy, "choose", lambda *a: 1)
    frame = np.zeros((576, 960, 3), np.uint8)
    zone = "MapCaldera:7"

    def step(t, offset, remaining, goal_id=None):
        sc = Scene("field", life=1., offset=offset, remaining=remaining, goal_id=goal_id, signals=("tab_map_visible",))
        offer = run.offer(frame, scene=sc, captured=t, zone=zone, kind="combat", atlas=True, deaths=0, bound=("move_up",))
        run.ack(offer, True, t + .03)

    step(1., (0., 200.), 200., goal_id=0)
    assert run.landmark_key == f"{zone}/frontier/0"
    step(2., (0., 240.), 240., goal_id=None)
    assert run.last_rewards.get("route_loss", 0.) < 0.
    step(3., (0., 195.), 195., goal_id=None)
    assert run.last_rewards.get("approach", 0.) > 0.
    assert run.last_rewards.get("route_recovered", 0.) > 0.
    before = run.totals["approach"]
    step(4., (0., 160.), 160., goal_id=None)
    assert run.totals["approach"] > before
    run.close()


def test_field_frontier_jump_over_65px_when_goal_id_none_rebases_without_free_approach_or_route(tmp_path, monkeypatch):
    run = ScoreRun(tmp_path, FakeEncoder(), "frontier-jump-rebase")
    monkeypatch.setattr(run.policy, "choose", lambda *a: 1)
    frame = np.zeros((576, 960, 3), np.uint8)
    zone = "MapCaldera:7"

    def step(t, offset, remaining, goal_id=None):
        sc = Scene("field", life=1., offset=offset, remaining=remaining, goal_id=goal_id, signals=("tab_map_visible",))
        offer = run.offer(frame, scene=sc, captured=t, zone=zone, kind="combat", atlas=True, deaths=0, bound=("move_up",))
        run.ack(offer, True, t + .03)

    step(1., (120., 0.), 120., goal_id=0)
    step(2., (140., 0.), 140., goal_id=None)
    assert run.last_rewards.get("route_loss", 0.) < 0.
    step(3., (-60., 0.), 60., goal_id=None)
    assert not run.last_rewards.get("approach")
    assert not run.last_rewards.get("route_recovered")
    assert run.landmark.best == 60.
    step(4., (-45., 0.), 45., goal_id=None)
    assert run.last_rewards.get("approach", 0.) > 0.
    run.close()


def test_boss_retry_gap_with_goal_id_none_still_resets_landmark_observation(tmp_path):
    run = ScoreRun(tmp_path, FakeEncoder(), "boss-gap-still-none")
    frame = np.zeros((576, 960, 3), np.uint8)
    zone = "MapCaldera:7"
    run.survey.boss_death_stamp = 100.
    run._observe(frame, Scene("field", life=1., goal_id="boss_retry", offset=(200., 20.), remaining=200.), 10., zone, "combat", True, 0)
    run.survey.boss_world = (40., 50.)
    run._observe(frame, Scene("field", life=1., goal_id=None, offset=(30., 40.), remaining=40.), 11., zone, "combat", True, 0)
    assert run.landmark_key == f"{zone}/boss_retry/100000"
    assert run.landmark.previous is None
    assert not run.rewards.get("approach")
    run.close()


def test_cleared_map_stops_explore_charges_clear_linger_and_credits_portal_on_first_ring_frame(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import features, options

    run = ScoreRun(tmp_path, FakeEncoder(), "cleared-return")
    run.book.private_hub = "HideoutShrine:1"
    zone = run.book.zone = run.book.unfinished = "MapCaldera:7"
    run.book.kind = "combat"
    run.book.seen.add(zone)
    run.book.cleared.add(zone)
    run.book.last_clear = zone
    frame = np.zeros((576, 960, 3), np.uint8)
    bounds = ("move_up", "move_down", "move_left", "move_right")

    monkeypatch.setattr(run.exploration, "observe", lambda *a, **kw: .09)
    move_scene = Scene("field", (Target("button", (752, 523)),), life=1.)
    move_opts = options(move_scene, bounds)
    move_idx = next(i for i, o in enumerate(move_opts) if o.keys == ("move_right",))
    monkeypatch.setattr(run.policy, "choose", lambda *a: move_idx)
    p1 = run.offer(frame, scene=move_scene, captured=10., zone=zone, kind="combat", atlas=True, deaths=0, bound=bounds)
    assert "map_cleared" in p1.signals
    run.ack(p1, True, 10.03)
    run.exploration.shift = 12 + 0j
    btn_opts = options(move_scene, bounds)
    btn_idx = next(i for i, o in enumerate(btn_opts) if o.label == "button" and o.duration == .58)
    monkeypatch.setattr(run.policy, "choose", lambda *a: btn_idx)
    p2 = run.offer(frame, scene=move_scene, captured=10.7, zone=zone, kind="combat", atlas=True, deaths=0, bound=bounds)
    assert not run.last_rewards.get("explore")
    assert run.last_rewards.get("clear_linger", 0.) < 0.
    run.ack(p2, True, 10.73)

    ring_scene = Scene("field", (Target("button", (752, 523)), Target("ring", (500, 220))), life=1.)
    ring_opts = options(ring_scene, bounds)
    ring_idx = next(i for i, o in enumerate(ring_opts) if o.label == "ring" and o.duration == .58)
    monkeypatch.setattr(run.policy, "choose", lambda *a: ring_idx)
    p3 = run.offer(frame, scene=ring_scene, captured=11.4, zone=zone, kind="combat", atlas=True, deaths=0, bound=bounds)
    assert run.last_rewards.get("portal_visible") == pytest.approx(.35)
    assert "delay" not in run.last_rewards

    inc_scene = Scene("field", (Target("ring", (500, 220)),), life=1.)
    comp_scene = Scene("field", (Target("button", (752, 523)), Target("ring", (500, 220))), life=1., signals=("map_cleared",))
    x_inc, a_inc = features(frame, inc_scene, options(inc_scene, bounds), [0.] * 96, None)
    x_comp, a_comp = features(frame, comp_scene, ring_opts, [0.] * 96, None)
    inc_i = next(i for i, o in enumerate(options(inc_scene, bounds)) if o.label == "ring" and o.duration == .58)
    for _ in range(10):
        run.policy.update(x_inc, a_inc[inc_i], -2.25, x_inc, a_inc)
    probs = run.policy.probabilities(x_comp, a_comp)
    assert probs[ring_idx] > .01

    run.ack(p3, True, 11.43)
    run.offer(frame, scene=Scene("hideout", inventory_closed=True), captured=12.5,
              zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=bounds)
    assert run.last_rewards.get("return") == 2.
    ring_move_idx = next(i for i, o in enumerate(ring_opts) if o.keys == ("move_right",))
    adj = run.interface.estimate("field", comp_scene.signals, ("button", "ring"),
                                 ((run._name(c), c.duration) for c in ring_opts))
    assert adj and adj[0][ring_idx] > adj[0][ring_move_idx]
    run.close()


def test_open_frontier_ignores_stale_zone_closest_and_rebases_on_65px_jump(tmp_path, monkeypatch):
    run = ScoreRun(tmp_path, FakeEncoder(), "open-frontier-floor")
    monkeypatch.setattr(run.policy, "choose", lambda *a: 1)
    frame = np.zeros((576, 960, 3), np.uint8)
    zone = "MapCaldera:1442393770"
    run.book.closest[zone] = 56.95
    run.book.closest[f"{zone}/frontier/open/4"] = 56.95
    run._landmark_rebased.add(zone)

    def step(t, offset, remaining):
        sc = Scene("field", life=1., offset=offset, remaining=remaining, goal_id=None, signals=("tab_map_visible",))
        offer = run.offer(frame, scene=sc, captured=t, zone=zone, kind="combat", atlas=True, deaths=0, bound=("move_left",))
        run.ack(offer, True, t + .03)

    step(1., (-401., 17.), 401.)
    assert run.landmark_key.startswith(f"{zone}/frontier/open")
    assert run.landmark.best == 401.
    step(2., (-350., 17.), 350.)
    assert run.last_rewards.get("approach", 0.) > 0.
    step(3., (-430., 17.), 430.)
    assert not run.last_rewards.get("approach")
    step(4., (-370., 17.), 370.)
    assert not run.last_rewards.get("approach")
    step(5., (-340., 17.), 340.)
    assert run.last_rewards.get("approach", 0.) > 0.
    step(6., (420., 0.), 420.)
    assert not run.last_rewards.get("approach")
    assert run.landmark.best == 420.
    step(7., (390., 0.), 390.)
    assert run.last_rewards.get("approach", 0.) > 0.
    step(8., (-400., 17.), 400.)
    assert not run.last_rewards.get("approach")
    step(9., (-370., 17.), 370.)
    assert not run.last_rewards.get("approach")
    run.close()


def test_open_frontier_long_evading_retreat_and_opposite_corridor_travel_never_proliferate_or_farm(tmp_path, monkeypatch):
    run = ScoreRun(tmp_path, FakeEncoder(), "open-frontier-finite")
    monkeypatch.setattr(run.policy, "choose", lambda *a: 1)
    frame = np.zeros((576, 960, 3), np.uint8)
    zone = "MapCaldera:999"
    run.book.closest[zone] = 56.95

    def step(t, offset, remaining=None):
        sc = Scene("field", life=1., offset=offset, remaining=remaining, goal_id=None, signals=("tab_map_visible",))
        offer = run.offer(frame, scene=sc, captured=t, zone=zone, kind="combat", atlas=True, deaths=0, bound=("move_left",))
        run.ack(offer, True, t + .03)

    step(1., (-200., 0.), 200.)
    step(2., (-150., 0.), 150.)
    assert run.last_rewards.get("approach", 0.) > 0.
    west_key = run.landmark_key
    run.last_danger = 2.8
    step(3., (-370., 0.), 370.)
    assert not run.last_rewards.get("approach")
    run.last_danger = -10.
    step(6., (-320., 0.), 320.)
    assert run.landmark_key == west_key
    assert not run.last_rewards.get("approach")
    step(6.5, (-155., 0.), 155.)
    assert not run.last_rewards.get("approach")
    step(7., (-140., 0.), 140.)
    assert run.last_rewards.get("approach", 0.) > 0.

    step(8., (230., 0.), 230.)
    assert not run.last_rewards.get("approach")
    step(9., (35., 0.), 35.)
    assert not run.last_rewards.get("approach")
    step(10., (-395., 0.), 395.)
    assert run.landmark_key == west_key
    assert not run.last_rewards.get("approach")
    step(11., (-345., 0.), 345.)
    assert not run.last_rewards.get("approach")
    step(12., (0., 220.), 220.)
    assert not run.last_rewards.get("approach")
    step(13., (0., 170.), 170.)
    assert run.last_rewards.get("approach", 0.) > 0.
    assert len(run._frontier_clusters) <= 8
    run.close()


def test_stale_portal_keeps_supply_active_separates_ring_features_and_penalizes_repeat_entry(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import ROLE_ACTION_START, features, options

    run = ScoreRun(tmp_path, FakeEncoder(), "stale-portal-supply")
    hub = run.book.private_hub = run.book.zone = "HideoutShrine:1"
    run.book.kind = "hideout"
    old_map = "MapCaldera:1"
    run.book.unfinished = run.book.overtime_return = old_map
    run.book.seen.add(old_map)
    run.book.play_seconds[old_map] = 1200.
    run.book.supplied = False
    frame = np.zeros((576, 960, 3), np.uint8)
    bounds = ("move_up", "move_down", "move_left", "move_right")

    stale_scene = Scene(
        "hideout",
        (Target("device", (470, 180)), Target("stash", (270, 300)), Target("ring", (500, 220))),
        signals=("bag_unmarked",),
        inventory_closed=True,
        offset=(0., 12.),
        supply_offset=(0., 180.),
    )
    opts = options(stale_scene, bounds)
    ring_idx = next(i for i, o in enumerate(opts) if o.label == "ring" and o.duration == 2.2)
    move_idx = next(i for i, o in enumerate(opts) if o.keys == ("move_down",))
    monkeypatch.setattr(run.policy, "choose", lambda *a: ring_idx)

    o1 = run.offer(frame, scene=stale_scene, captured=1., zone=hub, kind="hideout", atlas=False, deaths=0, bound=bounds)
    assert "stale_portal" in o1.signals
    assert run.landmark_key == f"{hub}/supply"
    assert run.landmark.previous == (0., 180.)
    assert not run.supply.portal_available

    x_stale, a_stale = features(frame, Scene("hideout", stale_scene.targets, signals=("stale_portal",), inventory_closed=True), opts, [0.] * 96, None)
    x_fresh, a_fresh = features(frame, Scene("hideout", stale_scene.targets, inventory_closed=True), opts, [0.] * 96, None)
    assert a_stale[ring_idx, ROLE_ACTION_START + 3] == 0.
    assert a_stale[ring_idx, ROLE_ACTION_START + 0] == 1.
    assert a_fresh[ring_idx, ROLE_ACTION_START + 3] == 1.
    assert a_fresh[ring_idx, ROLE_ACTION_START + 0] == 0.
    assert not np.array_equal(a_stale[ring_idx], a_fresh[ring_idx])

    for k in range(3):
        t = 2. + k * 4.
        ok_offer = run.offer(frame, scene=stale_scene, captured=t, zone=hub, kind="hideout", atlas=False, deaths=0, bound=bounds)
        run.ack(ok_offer, True, t + .03)
        run.offer(frame, scene=Scene("field", life=1.), captured=t + 1.5, zone=old_map, kind="combat", atlas=True, deaths=0, bound=bounds)
        assert run.last_rewards.get("repeat_map", 0.) < 0.
        ret = run.offer(frame, scene=stale_scene, captured=t + 2.5, zone=hub, kind="hideout", atlas=False, deaths=0, bound=bounds)
        assert "stale_portal" in ret.signals

    for _ in range(8):
        run.policy.update(x_fresh, a_fresh[ring_idx], 2., x_stale, a_stale)
        run.policy.update(x_stale, a_stale[ring_idx], -1.5, x_stale, a_stale)
    assert run.policy.values(x_fresh, a_fresh)[ring_idx] > run.policy.values(x_stale, a_stale)[ring_idx]

    adj = run.interface.estimate("hideout", ("stale_portal",), ("device", "stash", "ring"), (run._name(c) for c in opts))
    assert adj and adj[0][ring_idx] < adj[0][move_idx]

    run.book.stages.update(("atlas", "selected", "inserted", "activated"))
    active_offer = run.offer(frame, scene=stale_scene, captured=20., zone=hub, kind="hideout", atlas=False, deaths=0, bound=bounds)
    assert "stale_portal" not in active_offer.signals
    run.close()


def test_normal_unfinished_map_portal_is_not_marked_stale_when_unsupplied(tmp_path):
    run = ScoreRun(tmp_path, FakeEncoder(), "normal-unfinished-portal")
    hub = run.book.private_hub = run.book.zone = "HideoutShrine:1"
    run.book.kind = "hideout"
    run.book.unfinished = "MapCaldera:1"
    run.book.overtime_return = ""
    run.book.early_exited = ""
    run.book.supplied = False
    frame = np.zeros((576, 960, 3), np.uint8)
    bounds = ("move_up", "move_down", "move_left", "move_right")
    hideout_ring_scene = Scene(
        "hideout",
        (Target("device", (470, 180)), Target("stash", (270, 300)), Target("ring", (500, 220))),
        signals=("bag_unmarked",),
        inventory_closed=True,
        offset=(0., 12.),
        supply_offset=(0., 180.),
    )

    offer = run.offer(frame, scene=hideout_ring_scene, captured=1., zone=hub, kind="hideout", atlas=False, deaths=0, bound=bounds)
    assert "stale_portal" not in offer.signals
    assert run.landmark_key == hub
    run.close()


def test_overtime_map_isolates_early_exit_poison_and_converges_to_return_while_preserving_normal_early_exit(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import features, options

    run = ScoreRun(tmp_path, FakeEncoder(), "overtime-return-conv")
    run.book.private_hub = "HideoutShrine:1"
    run.book.cleared.update(("MapPrev:1", "MapPrev:2"))
    run.book.seen.update(("MapPrev:1", "MapPrev:2", "MapOver:1", "MapNorm:1"))
    run.book.play_seconds.update({"MapPrev:1": 100., "MapPrev:2": 100., "MapOver:1": 405., "MapNorm:1": 50.})
    frame = np.zeros((576, 960, 3), np.uint8)
    bounds = ("move_up", "move_down", "move_left", "move_right")
    ring_scene = Scene("field", (Target("button", (752, 523)), Target("ring", (500, 220))), life=1.)
    ring_opts = options(ring_scene, bounds)
    ring_idx = next(i for i, o in enumerate(ring_opts) if o.label == "ring" and o.duration == .58)
    move_idx = next(i for i, o in enumerate(ring_opts) if o.keys == ("move_right",))

    run.book.zone = run.book.unfinished = "MapNorm:1"
    run.book.kind = "combat"
    monkeypatch.setattr(run.policy, "choose", lambda *a: ring_idx)
    norm_offer = run.offer(frame, scene=ring_scene, captured=1., zone="MapNorm:1", kind="combat", atlas=True, deaths=0, bound=bounds)
    assert "map_overtime" not in norm_offer.signals
    x_inc, a_inc = features(frame, ring_scene, ring_opts, [0.] * 96, None)
    for _ in range(10):
        run.policy.update(x_inc, a_inc[ring_idx], -2.25, x_inc, a_inc)
    run.ack(norm_offer, True, 1.03)
    run.offer(frame, scene=Scene("hideout", inventory_closed=True), captured=2., zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=bounds)
    assert run.last_rewards.get("early_exit") == -2.75

    run.book.zone = run.book.unfinished = "MapOver:1"
    run.book.kind = "combat"
    over_offer = run.offer(frame, scene=ring_scene, captured=10., zone="MapOver:1", kind="combat", atlas=True, deaths=0, bound=bounds)
    assert "map_overtime" in over_offer.signals
    over_scene = Scene("field", ring_scene.targets, life=1., signals=("map_overtime",))
    x_over, a_over = features(frame, over_scene, ring_opts, [0.] * 96, None)
    assert not np.array_equal(a_inc[ring_idx], a_over[ring_idx])
    probs = run.policy.probabilities(x_over, a_over)
    assert probs[ring_idx] > .01

    run.ack(over_offer, True, 10.03)
    run.offer(frame, scene=Scene("hideout", inventory_closed=True), captured=11., zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=bounds)
    assert run.last_rewards.get("overtime_return") == pytest.approx(.3)
    assert "early_exit" not in run.last_rewards
    adj = run.interface.estimate("field", ("map_overtime",), ("button", "ring"), ((run._name(c), c.duration) for c in ring_opts))
    assert adj and adj[0][ring_idx] > adj[0][move_idx]
    run.close()


def test_overtime_penalizes_redundant_button_and_empty_whiff_while_rewarding_ring_approach_and_return(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import options

    run = ScoreRun(tmp_path, FakeEncoder(), "overtime-fixes")
    run.book.private_hub = "HideoutShrine:1"
    run.book.cleared.update(("MapPrev:1", "MapPrev:2"))
    run.book.seen.update(("MapPrev:1", "MapPrev:2", "MapOver:2"))
    run.book.play_seconds.update({"MapPrev:1": 100., "MapPrev:2": 100., "MapOver:2": 130.})
    run.book.zone = run.book.unfinished = "MapOver:2"
    run.book.kind = "combat"
    frame = np.zeros((576, 960, 3), np.uint8)
    controls = {
        "move_up": "w", "move_down": "s", "move_left": "a", "move_right": "d",
        "dodge": "space", "flask": "1",
        "skill_2": "Ice-Tipped_Arrows", "skill_5": "Barrage", "skill_8": "Escape_Shot",
    }

    over_ring_far = Scene("field", (Target("button", (642, 496)), Target("ring", (730, 80))), life=1.0, signals=("map_overtime",), inventory_closed=True)
    opts = options(over_ring_far, controls)
    btn_idx = next(i for i, o in enumerate(opts) if o.label == "button" and o.duration == .58)
    ring_idx = next(i for i, o in enumerate(opts) if o.label == "ring" and o.duration == .58)
    sk2_idx = next(i for i, o in enumerate(opts) if o.keys == ("skill_2",))
    sk8_idx = next(i for i, o in enumerate(opts) if o.keys == ("skill_8",))

    monkeypatch.setattr(run.policy, "choose", lambda *a, idx=btn_idx: idx)
    btn_offer = run.offer(frame, scene=over_ring_far, captured=10., zone="MapOver:2", kind="combat", atlas=True, deaths=0, bound=controls)
    run.ack(btn_offer, True, 10.03)
    run.offer(frame, scene=over_ring_far, captured=11., zone="MapOver:2", kind="combat", atlas=True, deaths=0, bound=controls)
    assert run.last_rewards.get("portal_waste", 0.) <= -0.25

    monkeypatch.setattr(run.policy, "choose", lambda *a, idx=sk2_idx: idx)
    sk2_offer = run.offer(frame, scene=over_ring_far, captured=12., zone="MapOver:2", kind="combat", atlas=True, deaths=0, bound=controls)
    run.ack(sk2_offer, True, 12.03)
    run.offer(frame, scene=over_ring_far, captured=13., zone="MapOver:2", kind="combat", atlas=True, deaths=0, bound=controls)
    assert run.last_rewards.get("whiff", 0.) <= -0.15

    monkeypatch.setattr(run.policy, "choose", lambda *a, idx=sk8_idx: idx)
    sk8_offer = run.offer(frame, scene=over_ring_far, captured=14., zone="MapOver:2", kind="combat", atlas=True, deaths=0, bound=controls)
    run.ack(sk8_offer, True, 14.03)
    run.offer(frame, scene=over_ring_far, captured=15., zone="MapOver:2", kind="combat", atlas=True, deaths=0, bound=controls)
    assert run.last_rewards.get("whiff", 0.) <= -0.15

    monkeypatch.setattr(run.policy, "choose", lambda *a, idx=ring_idx: idx)
    ring_offer = run.offer(frame, scene=over_ring_far, captured=16., zone="MapOver:2", kind="combat", atlas=True, deaths=0, bound=controls)
    run.ack(ring_offer, True, 16.03)
    over_ring_near = Scene("field", (Target("button", (642, 496)), Target("ring", (560, 190))), life=1.0, signals=("map_overtime",), inventory_closed=True)
    run.offer(frame, scene=over_ring_near, captured=17., zone="MapOver:2", kind="combat", atlas=True, deaths=0, bound=controls)
    assert run.last_rewards.get("approach", 0.) > 0.
    assert "stall" not in run.last_rewards and "delay" not in run.last_rewards

    empty_over = Scene("field", (), life=1.0, signals=("map_overtime",))
    empty_opts = options(empty_over, controls)
    empty_flask_idx = next(i for i, o in enumerate(empty_opts) if o.keys == ("flask",))
    monkeypatch.setattr(run.policy, "choose", lambda *a, idx=empty_flask_idx: idx)
    f_offer = run.offer(frame, scene=empty_over, captured=18., zone="MapOver:2", kind="combat", atlas=True, deaths=0, bound=controls)
    run.ack(f_offer, True, 18.03)
    run.offer(frame, scene=empty_over, captured=19., zone="MapOver:2", kind="combat", atlas=True, deaths=0, bound=controls)
    assert run.last_rewards.get("flask_waste", 0.) <= -0.35
    adj_empty = run.interface.estimate("field", ("map_overtime",), (), ((run._name(c), c.duration) for c in empty_opts), life=1.0)
    assert adj_empty and adj_empty[0][empty_flask_idx] < 0.
    run.close()


def test_overtime_multi_ring_no_free_approach_on_stationary_or_away_move(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import options

    run = ScoreRun(tmp_path, FakeEncoder(), "overtime-multi-ring")
    run.book.private_hub = "HideoutShrine:1"
    run.book.cleared.update(("MapPrev:1", "MapPrev:2"))
    run.book.seen.update(("MapPrev:1", "MapPrev:2", "MapOver:3"))
    run.book.play_seconds.update({"MapPrev:1": 100., "MapPrev:2": 100., "MapOver:3": 130.})
    run.book.zone = run.book.unfinished = "MapOver:3"
    run.book.kind = "combat"
    frame = np.zeros((576, 960, 3), np.uint8)
    controls = {"move_up": "w", "move_down": "s", "move_left": "a", "move_right": "d"}

    multi_ring = Scene(
        "field",
        (Target("button", (642, 496)), Target("ring", (520, 280)), Target("ring", (780, 90)), Target("ring", (820, 120))),
        life=1.0,
        signals=("map_overtime",),
        inventory_closed=True,
    )
    opts = options(multi_ring, controls)
    far_ring_idx = next(i for i, o in enumerate(opts) if o.label == "ring" and o.point == (780, 90) and o.duration == .58)

    monkeypatch.setattr(run.policy, "choose", lambda *a, idx=far_ring_idx: idx)
    monkeypatch.setattr(run.exploration, "observe", lambda *a, **kw: (setattr(run.exploration, "shift", 12 + 0j) or 0.0))
    off1 = run.offer(frame, scene=multi_ring, captured=10., zone="MapOver:3", kind="combat", atlas=True, deaths=0, bound=controls)
    run.ack(off1, True, 10.03)
    run.offer(frame, scene=multi_ring, captured=11., zone="MapOver:3", kind="combat", atlas=True, deaths=0, bound=controls)
    assert run.last_rewards.get("approach", 0.) == 0.

    multi_away = Scene(
        "field",
        (Target("button", (642, 496)), Target("ring", (560, 240)), Target("ring", (800, 80))),
        life=1.0,
        signals=("map_overtime",),
        inventory_closed=True,
    )
    off2 = run.offer(frame, scene=multi_ring, captured=12., zone="MapOver:3", kind="combat", atlas=True, deaths=0, bound=controls)
    run.ack(off2, True, 12.03)
    run.offer(frame, scene=multi_away, captured=13., zone="MapOver:3", kind="combat", atlas=True, deaths=0, bound=controls)
    assert run.last_rewards.get("approach", 0.) == 0.

    multi_closer = Scene(
        "field",
        (Target("button", (642, 496)), Target("ring", (500, 282)), Target("ring", (760, 100))),
        life=1.0,
        signals=("map_overtime",),
        inventory_closed=True,
    )
    off3 = run.offer(frame, scene=multi_ring, captured=14., zone="MapOver:3", kind="combat", atlas=True, deaths=0, bound=controls)
    run.ack(off3, True, 14.03)
    run.offer(frame, scene=multi_closer, captured=15., zone="MapOver:3", kind="combat", atlas=True, deaths=0, bound=controls)
    assert run.last_rewards.get("approach", 0.) > 0.
    run.close()


def test_overtime_portal_two_step_shuttle_cannot_farm_approach(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import options

    run = ScoreRun(tmp_path, FakeEncoder(), "overtime-shuttle")
    run.book.private_hub = "HideoutShrine:1"
    run.book.cleared.update(("MapPrev:1", "MapPrev:2"))
    run.book.seen.update(("MapPrev:1", "MapPrev:2", "MapOver:4"))
    run.book.play_seconds.update({"MapPrev:1": 100., "MapPrev:2": 100., "MapOver:4": 130.})
    run.book.zone = run.book.unfinished = "MapOver:4"
    run.book.kind = "combat"
    frame = np.zeros((576, 960, 3), np.uint8)
    controls = {"move_up": "w", "move_down": "s", "move_left": "a", "move_right": "d"}

    far_scene = Scene("field", (Target("button", (642, 496)), Target("ring", (740, 120))), life=1.0, signals=("map_overtime",), inventory_closed=True)
    near_scene = Scene("field", (Target("button", (642, 496)), Target("ring", (540, 220))), life=1.0, signals=("map_overtime",), inventory_closed=True)
    opts_far = options(far_scene, controls)
    opts_near = options(near_scene, controls)
    far_ring_idx = next(i for i, o in enumerate(opts_far) if o.label == "ring" and o.duration == .58)
    retreat_idx = next(i for i, o in enumerate(opts_near) if o.keys == ("move_left",) and o.duration == .58)

    t = 10.0
    monkeypatch.setattr(run.policy, "choose", lambda *a, idx=far_ring_idx: idx)
    off0 = run.offer(frame, scene=far_scene, captured=t, zone="MapOver:4", kind="combat", atlas=True, deaths=0, bound=controls)
    run.ack(off0, True, t + 0.03)
    t += 1.0
    monkeypatch.setattr(run.policy, "choose", lambda *a, idx=retreat_idx: idx)
    off_first = run.offer(frame, scene=near_scene, captured=t, zone="MapOver:4", kind="combat", atlas=True, deaths=0, bound=controls)
    assert run.last_rewards.get("approach", 0.) > 0.
    run.ack(off_first, True, t + 0.03)

    for _ in range(4):
        t += 1.0
        monkeypatch.setattr(run.policy, "choose", lambda *a, idx=far_ring_idx: idx)
        off_ret = run.offer(frame, scene=far_scene, captured=t, zone="MapOver:4", kind="combat", atlas=True, deaths=0, bound=controls)
        assert run.last_rewards.get("approach", 0.) == 0.
        run.ack(off_ret, True, t + 0.03)
        t += 1.0
        monkeypatch.setattr(run.policy, "choose", lambda *a, idx=retreat_idx: idx)
        off_back = run.offer(frame, scene=near_scene, captured=t, zone="MapOver:4", kind="combat", atlas=True, deaths=0, bound=controls)
        assert run.last_rewards.get("approach", 0.) == 0.
        run.ack(off_back, True, t + 0.03)
    run.close()


def test_transfer_then_immediate_activate_without_rehover_records_inserted_and_activated(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import options

    run = ScoreRun(tmp_path, FakeEncoder(), "immediate-activate")
    hub = "HideoutShrine:1"
    run.book.private_hub = run.book.zone = hub
    run.book.kind = "hideout"
    run.book.unfinished = run.book.overtime_return = "MapCaldera:1"
    run.book.seen.add("MapCaldera:1")
    run.book.play_seconds["MapCaldera:1"] = 120.0
    run.book.supplied = True
    run.book.stages.update(("hideout", "atlas", "selected"))
    frame = np.zeros((576, 960, 3), np.uint8)

    def choose_label(scene, label):
        choices = options(scene, ())
        idx = next(i for i, c in enumerate(choices) if c.label == label) if label else 0
        monkeypatch.setattr(run.policy, "choose", lambda *a, i=idx: i)

    s_stone = Scene("atlas", (Target("stone", (700, 350)), Target("close", (600, 16))),
                    signals=("atlas", "selected", "slot_empty", "supplied"))
    choose_label(s_stone, "stone")
    o_stone = run.offer(frame, scene=s_stone, captured=10.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    run.ack(o_stone, True, 10.05)

    s_act = Scene("atlas", (Target("activate", (412, 373)), Target("close", (600, 16))),
                  signals=("atlas", "selected", "occupied", "supplied"))
    choose_label(s_act, "activate")
    o_act = run.offer(frame, scene=s_act, captured=11.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    run.ack(o_act, True, 11.05)
    assert run.activation is not None

    s_ring = Scene("hideout", (Target("ring", (501, 244)), Target("device", (360, 188))), inventory_closed=True)
    choose_label(s_ring, "ring")
    o_r1 = run.offer(frame, scene=s_ring, captured=11.5, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    run.ack(o_r1, True, 11.55)
    o_r2 = run.offer(frame, scene=s_ring, captured=12.6, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    assert o_r2 is not None
    assert "inserted" in run.book.stages
    assert "activated" in run.book.stages
    assert run.book.slot_tier == 1
    assert run.totals.get("inserted", 0.) > 0.
    assert run.totals.get("activated", 0.) > 0.
    assert "stale_portal" not in o_r2.signals
    run.ack(o_r2, True, 12.65)

    s_field = Scene("field", life=1.0, inventory_closed=True)
    choose_label(s_field, None)
    run.offer(frame, scene=s_field, captured=14.0, zone="MapCliffside:421", kind="combat", atlas=True, deaths=0, bound=())
    assert run.book.unfinished == "MapCliffside:421"
    assert run.book.active_tier == 1
    assert run.last_rewards.get("entered", 0.) > 0.
    run.close()


def test_route_balance_survives_transient_none_and_jump_without_roundtrip_profit(tmp_path, monkeypatch):
    run = ScoreRun(tmp_path, FakeEncoder(), "route-balance-keep")
    monkeypatch.setattr(run.policy, "choose", lambda *a: 1)
    frame = np.zeros((576, 960, 3), np.uint8)

    def take(at, x, distance, goal=1, deaths=0):
        s = Scene("field", life=1., offset=(x, -168), remaining=distance, goal_id=goal, signals=("tab_map_visible",))
        p = run.offer(frame, scene=s, zone="MapCliff:1", kind="combat", atlas=True, deaths=deaths,
                      captured=at, bound=("move_up",))
        if p is not None:
            run.ack(p, True, at + .03)

    take(1., 160, 240.)
    take(2., 210, 297.)
    assert run.last_rewards.get("route_loss", 0.) < 0.
    saved = run._route_balance
    assert saved > 0.

    take(3., 210, None)
    assert run._route_balance == pytest.approx(saved)

    take(4., 300, 290.)
    assert run._route_balance == pytest.approx(saved)

    take(5., 250, 255.)
    assert run.last_rewards.get("route_recovered", 0.) > 0.
    assert run.totals.get("route_recovered", 0.) <= -run.totals.get("route_loss", 0.) + 1e-6

    take(6., 210, 210.)
    assert run.totals.get("route_recovered", 0.) <= -run.totals.get("route_loss", 0.) + 1e-6

    take(7.0, 210, 210., goal=1)
    take(8.0, 240, 260., goal=1)
    loss_before_none = run._route_balance
    assert loss_before_none > 0.
    take(9.0, 240, 260., goal=None)
    assert run._route_balance == pytest.approx(loss_before_none)
    take(10.0, 210, 220., goal=2)
    assert run._route_balance == 0.
    assert run.last_rewards.get("route_recovered", 0.) == 0.
    run.close()


def test_curved_canyon_observe_points_offset_to_open_pass_keeping_full_remaining(tmp_path, monkeypatch):
    import cv2

    raw = np.zeros((1351, 2560, 3), np.uint8)
    raw[653:658, 1278:1283] = (30, 125, 220)
    outer = np.array([(1100, 760), (1100, 420), (1860, 420), (1860, 760)], np.int32)
    cliff = np.array([(1420, 760), (1420, 560), (1680, 560), (1680, 760)], np.int32)
    cv2.polylines(raw, [outer], True, (158, 131, 131), 3)
    cv2.polylines(raw, [cliff], True, (158, 131, 131), 3)
    frame = cv2.resize(raw, (960, 576))

    run = ScoreRun(tmp_path, FakeEncoder(), "canyon-bfs")
    run.reader.bind(frame, raw, 1.0)
    monkeypatch.setattr(run.policy, "choose", lambda *a: 0)
    scene = Scene("field", life=1.0, offset=(500, 0), frontiers=((500, 0),), signals=("tab_map_visible",))
    offer = run.offer(frame, scene=scene, captured=1.0, zone="MapCliff:9", kind="combat", atlas=True, deaths=0, bound=())
    assert offer is not None
    assert offer.state.shape == (193,)
    assert offer.remaining is not None and offer.remaining > 560.
    assert offer.state[-3] == 1.0
    assert float(offer.state[-1] * 160.) < -25.
    assert max(abs(offer.state[-2]), abs(offer.state[-1])) <= 1.05
    assert offer.offset == (500, 0)
    run.close()


def test_l_bend_waypoint_switch_and_160_boundary_do_not_break_offset_cluster_or_rewards(tmp_path, monkeypatch):
    run = ScoreRun(tmp_path, FakeEncoder(), "waypoint-vs-offset")
    monkeypatch.setattr(run.policy, "choose", lambda *a: 1)
    frame = np.zeros((576, 960, 3), np.uint8)
    controls = ("move_up", "move_right")

    def step(at, offset, waypoint, remaining):
        s = Scene("field", life=1., offset=offset, waypoint=waypoint, remaining=remaining,
                  goal_id=None, signals=("tab_map_visible",))
        p = run.offer(frame, scene=s, zone="MapBend:1", kind="combat", atlas=True, deaths=0,
                      captured=at, bound=controls)
        if p is not None:
            run.ack(p, True, at + .03)
        return p

    p1 = step(1.0, (310, 12), (15, 105), 400.)
    cluster_key = run.landmark_key
    assert p1.state[-2:] == pytest.approx(np.asarray((15, 105), np.float32) / 160.)

    step(2.0, (340, 12), (15, 115), 435.)
    assert run.last_rewards.get("route_loss", 0.) < 0.
    saved = run._route_balance
    assert saved > 0.

    step(3.0, (300, 12), (125, 12), 385.)
    assert run.landmark_key == cluster_key
    assert run.last_rewards.get("route_recovered", 0.) > 0.
    assert run.last_rewards.get("approach", 0.) > 0.
    assert run._route_balance < saved

    from play_runtime.vision_survey import TravelCost
    dist = np.full((100, 100), 1.e4, np.float32)
    dist[50, 10:90] = np.arange(79, -1, -1, dtype=np.float32) * 4.
    cost_a = TravelCost(dist, 49, 50)
    cost_b = TravelCost(dist, 50, 50)
    wp_a = cost_a.waypoint((160, 0))
    wp_b = cost_b.waypoint((156, 0))
    assert np.hypot(wp_a[0] - wp_b[0], wp_a[1] - wp_b[1]) <= 8.0
    run.close()


def test_unsupplied_repeat_device_and_atlas_checked_reopen_penalize_and_update_interface_value(tmp_path, monkeypatch):
    from play_runtime.vision_score_policy import InterfaceValue
    from play_runtime.vision_score_scene import features, options

    run = ScoreRun(tmp_path, FakeEncoder(), "unsupplied-device-and-tree")
    hub = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    run.book.unfinished = run.book.overtime_return = "MapCaldera:1"
    run.book.seen.add("MapCaldera:1")
    run.book.play_seconds["MapCaldera:1"] = 120.
    run.book.supplied = False
    frame = np.zeros((576, 960, 3), np.uint8)

    def choose_label(scene, label):
        opts = options(scene, ())
        idx = next(i for i, o in enumerate(opts) if o.label == label and o.duration == .58)
        monkeypatch.setattr(run.policy, "choose", lambda *a, i=idx: i)

    s_first_dev = Scene("hideout", (Target("device", (450, 220)),),
                        signals=("bag_unmarked", "supply_check_device"), inventory_closed=True)
    choose_label(s_first_dev, "device")
    o1 = run.offer(frame, scene=s_first_dev, captured=1.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    run.ack(o1, True, 1.03)
    s_atlas_empty = Scene("atlas", (Target("close", (600, 16)),), signals=("atlas", "bag_unmarked"))
    choose_label(s_atlas_empty, "close")
    o2 = run.offer(frame, scene=s_atlas_empty, captured=2.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    assert run.last_rewards.get("interface_waste", 0.) == 0.
    run.ack(o2, True, 2.03)

    s_vendor = Scene("hideout", (Target("device", (450, 220)), Target("supply_vendor", (500, 400))),
                     signals=("bag_unmarked", "supply_seek_vendor", "stale_portal"), inventory_closed=True)
    choose_label(s_vendor, "device")
    o3 = run.offer(frame, scene=s_vendor, captured=3.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    run.ack(o3, True, 3.03)
    choose_label(s_vendor, "supply_vendor")
    run.offer(frame, scene=s_vendor, captured=4.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    assert run.last_rewards.get("interface_waste", 0.) <= -0.25

    run.book.supplied = True
    s_sup = Scene("hideout", (Target("device", (450, 220)),), signals=("supplied",), inventory_closed=True)
    choose_label(s_sup, "device")
    o4 = run.offer(frame, scene=s_sup, captured=5.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    run.ack(o4, True, 5.03)
    run.offer(frame, scene=s_atlas_empty, captured=6.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    assert run.last_rewards.get("interface_waste", 0.) == 0.

    k1 = InterfaceValue._state_key("hideout", ("stale_portal", "atlas_checked", "tab_map_closed"), ["device"])
    k2 = InterfaceValue._state_key("hideout", ("stale_portal", "atlas_checked", "tab_map_visible"), ["device"])
    k3 = InterfaceValue._state_key("hideout", ("stale_portal", "tab_map_visible"), ["device"])
    assert k1 == k2 and k1 != k3

    run.atlas_progress.checked = True
    tree_plain = Scene("atlas_tree", (Target("close", (600, 16)),), signals=("atlas_close_ready",))
    s_tree_open = Scene("hideout", (Target("device", (450, 220)),),
                        signals=("atlas_check_available", "atlas_checked", "stale_portal"), inventory_closed=True)
    def step_tree(t, sc, label):
        opts = options(sc, ())
        idx = next(i for i, o in enumerate(opts) if o.label == label)
        monkeypatch.setattr(run.policy, "choose", lambda *a, i=idx: i)
        off = run.offer(frame, scene=sc, captured=t, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
        if off is not None:
            run.ack(off, True, t + .03)
    step_tree(10.0, s_tree_open, "open_atlas_tree")
    step_tree(10.8, tree_plain, "close_atlas_tree")
    step_tree(11.6, s_tree_open, "device")
    step_tree(12.4, s_tree_open, "open_atlas_tree")
    step_tree(13.2, tree_plain, "close_atlas_tree")
    step_tree(14.0, s_tree_open, "device")
    run.close()
    rows = [json.loads(ln) for ln in run.log_path.read_bytes().splitlines()]
    reopen_penalties = [
        r for r in rows
        if r.get("action") == "panel/open_atlas_tree" and r.get("scores", {}).get("repeat_view", 0.) <= -0.25
    ]
    assert reopen_penalties

    non_stale_vendor = Scene(
        "hideout",
        (Target("device", (450, 220)), Target("supply_vendor", (500, 400))),
        signals=("bag_unmarked", "supply_seek_vendor"),
        inventory_closed=True,
        offset=(0., 180.),
    )
    run2 = ScoreRun(tmp_path / "td_guard", FakeEncoder(), "td-guard")
    hub2 = run2.book.zone = run2.book.private_hub = "HideoutShrine:1"
    run2.book.kind = "hideout"
    run2.book.supplied = False
    opts_h = options(non_stale_vendor, ("move_up", "move_down", "move_left", "move_right"))
    x_h, a_h = features(frame, non_stale_vendor, opts_h, [0.1] * 96, None)
    dev_i = next(i for i, o in enumerate(opts_h) if o.label == "device" and o.duration == .58)
    s_at = Scene("atlas", (Target("node", (420, 185)), Target("close", (600, 16))), signals=("atlas",))
    opts_a = options(s_at, ())
    x_a, a_a = features(frame, s_at, opts_a, [0.2] * 96, None)
    for _ in range(40):
        run2.policy.update(x_a, a_a[0], 3.5, None, None)
    from play_runtime.vision_score_scene import PRE_BAR_ACTION_DIM
    dur_col = PRE_BAR_ACTION_DIM - 4
    run2.policy.weights[-1, dur_col] = 12.0
    run2.policy.slow_weights[-1, dur_col] = 12.0
    for _ in range(15):
        run2.policy.update(x_h, a_h[dev_i], -6.5, None, None)
    s_d_only = Scene("hideout", (Target("device", (450, 220)),),
                     signals=("bag_unmarked", "supply_seek_vendor"), inventory_closed=True, offset=(0., 180.))
    opts_d_only = options(s_d_only, ("move_up", "move_down", "move_left", "move_right"))
    x_d_only, a_d_only = features(frame, s_d_only, opts_d_only, [0.1] * 96, None)
    p_before = run2.policy.probabilities(x_d_only, a_d_only)
    dev_p_before = sum(p_before[i] for i, o in enumerate(opts_d_only) if o.label == "device")
    move_p_before = sum(p_before[i] for i, o in enumerate(opts_d_only) if o.kind == "play")
    assert dev_p_before > .20
    assert run2.policy.values(x_d_only, [a_d_only[next(i for i, o in enumerate(opts_d_only) if o.label == "device" and o.duration == .58)]])[0] < -1.0

    run2.offer(frame, scene=Scene("atlas", (Target("close", (600, 16)),), signals=("atlas",)),
               captured=1.0, zone=hub2, kind="hideout", atlas=False, deaths=0, bound=())
    for step_t in (2.0, 4.0, 6.0):
        monkeypatch.setattr(run2.policy, "choose", lambda *a, idx=dev_i: idx)
        off_d = run2.offer(frame, scene=non_stale_vendor, captured=step_t, zone=hub2, kind="hideout",
                           atlas=False, deaths=0, bound=("move_up", "move_down", "move_left", "move_right"))
        run2.ack(off_d, True, step_t + .03)
        monkeypatch.setattr(run2.policy, "choose", lambda *a: 0)
        run2.offer(frame, scene=s_at, captured=step_t + 1.0, zone=hub2, kind="hideout",
                   atlas=False, deaths=0, bound=())
        assert run2.last_rewards.get("interface_waste", 0.) <= -0.25

    p_after = run2.policy.probabilities(x_d_only, a_d_only)
    dev_p_after = sum(p_after[i] for i, o in enumerate(opts_d_only) if o.label == "device")
    move_p_after = sum(p_after[i] for i, o in enumerate(opts_d_only) if o.kind == "play")
    assert dev_p_after < dev_p_before
    assert move_p_after > move_p_before

    monkeypatch.setattr(run2.policy, "choose", lambda *a: 0)
    off_ctx = run2.offer(frame, scene=non_stale_vendor, captured=10.0, zone=hub2, kind="hideout",
                         atlas=False, deaths=0, bound=("move_up", "move_down", "move_left", "move_right"))
    assert off_ctx.context_weight > 0.
    run2.close()


def test_overtime_portal_cast_self_cancel_penalized_without_punishing_combat_dodge(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import options

    run = ScoreRun(tmp_path, FakeEncoder(), "portal-self-cancel")
    zone = run.book.zone = run.book.unfinished = "MapOver:7"
    run.book.kind = "combat"
    run.book.seen.update(("MapPrev:1", zone))
    run.book.cleared.add("MapPrev:1")
    run.book.play_seconds.update({"MapPrev:1": 60., zone: 400.})
    frame = np.zeros((576, 960, 3), np.uint8)
    bounds = ("dodge", "move_up")

    def step(t, sc, label_or_key):
        opts = options(sc, bounds)
        idx = next(i for i, o in enumerate(opts) if o.label == label_or_key or label_or_key in o.keys)
        monkeypatch.setattr(run.policy, "choose", lambda *a, i=idx: i)
        off = run.offer(frame, scene=sc, captured=t, zone=zone, kind="combat", atlas=True, deaths=0, bound=bounds)
        if off is not None:
            run.ack(off, True, t + .03)
        return off

    safe_btn = Scene("field", (Target("button", (752, 523)),), life=1.0, signals=("map_overtime",), inventory_closed=True)
    step(10.0, safe_btn, "button")
    step(10.7, safe_btn, "dodge")
    step(11.4, safe_btn, "move_up")
    assert run.last_rewards.get("portal_waste", 0.) <= -0.25

    ring_btn = Scene("field", (Target("button", (752, 523)), Target("ring", (500, 220))),
                     life=1.0, signals=("map_overtime",), inventory_closed=True)
    step(12.1, ring_btn, "move_up")
    assert run.totals.get("portal_visible", 0.) > 0.
    assert run.totals.get("portal_waste", 0.) + run.totals.get("portal_recovered", 0.) == pytest.approx(0.)

    step(15.0, safe_btn, "button")
    step(16.9, safe_btn, "move_up")
    step(17.6, safe_btn, "move_up")
    assert run.last_rewards.get("portal_waste", 0.) == 0.

    danger_btn = Scene("field", (Target("button", (752, 523)),), life=1.0, bars=((460, 260, 50),),
                       signals=("map_overtime",), inventory_closed=True)
    step(20.0, safe_btn, "button")
    step(21.0, danger_btn, "dodge")
    step(22.0, danger_btn, "move_up")
    assert run.last_rewards.get("portal_waste", 0.) == 0.

    zone2 = "MapOver:8"
    run.book.seen.add(zone2)
    run.book.play_seconds[zone2] = 400.

    def step_z(z, t, sc, label_or_key, d=0):
        opts = options(sc, bounds)
        idx = next(i for i, o in enumerate(opts) if o.label == label_or_key or label_or_key in o.keys)
        monkeypatch.setattr(run.policy, "choose", lambda *a, i=idx: i)
        off = run.offer(frame, scene=sc, captured=t, zone=z, kind="combat", atlas=True, deaths=d, bound=bounds)
        if off is not None and not d:
            run.ack(off, True, t + .03)
        return off

    step_z(zone2, 30.0, safe_btn, "button")
    step_z(zone2, 30.7, safe_btn, "dodge")
    step_z(zone2, 31.4, safe_btn, "move_up")
    assert run._portal_cancel_penalized is not None
    step_z(zone2, 39.0, safe_btn, "move_up")
    assert run._portal_cancel_penalized is None

    zone3 = "MapOver:9"
    run.book.seen.add(zone3)
    run.book.play_seconds[zone3] = 400.
    step_z(zone3, 45.0, safe_btn, "button")
    step_z(zone3, 45.7, safe_btn, "dodge")
    step_z(zone3, 46.4, safe_btn, "move_up")
    assert run._portal_cancel_penalized is not None
    step_z(zone3, 47.0, safe_btn, "move_up", d=1)
    assert run._portal_cancel_penalized is None

    zone4 = "MapOver:10"
    run.book.seen.add(zone4)
    run.book.play_seconds[zone4] = 400.
    step_z(zone4, 55.0, safe_btn, "button")
    step_z(zone4, 56.2, safe_btn, "dodge")
    step_z(zone4, 57.2, safe_btn, "move_up")
    assert run.last_rewards.get("portal_waste", 0.) <= -0.25
    run.close()


def test_device_reclick_during_activation_or_portal_spawn_gets_interface_waste(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import options

    run = ScoreRun(tmp_path, FakeEncoder(), "activation-device-waste")
    hub = run.book.private_hub = run.book.zone = "HideoutShrine:1"
    run.book.kind = "hideout"
    run.book.supplied = True
    frame = np.zeros((576, 960, 3), np.uint8)

    s_atlas_occ = Scene("atlas", (Target("activate", (460, 380)), Target("close", (600, 16))),
                        signals=("atlas", "selected", "occupied", "inserted", "slot_tier_one"))
    opts_act = options(s_atlas_occ, ())
    act_idx = next(i for i, o in enumerate(opts_act) if o.label == "activate")
    monkeypatch.setattr(run.policy, "choose", lambda *a: act_idx)
    off_act = run.offer(frame, scene=s_atlas_occ, captured=10.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    run.ack(off_act, True, 10.03)
    assert run.activation is not None

    s_hideout = Scene("hideout", (Target("device", (450, 220)),), signals=("supplied",), inventory_closed=True)
    opts_dev = options(s_hideout, ())
    assert any(o.label == "device" for o in opts_dev)
    dev_idx = next(i for i, o in enumerate(opts_dev) if o.label == "device")
    monkeypatch.setattr(run.policy, "choose", lambda *a: dev_idx)
    off_dev = run.offer(frame, scene=s_hideout, captured=10.8, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    run.ack(off_dev, True, 10.83)

    s_atlas_reopen = Scene("atlas", (Target("close", (600, 16)),), signals=("atlas",))
    monkeypatch.setattr(run.policy, "choose", lambda *a: 0)
    run.offer(frame, scene=s_atlas_reopen, captured=11.4, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    assert run.last_rewards.get("interface_waste", 0.) <= -0.25

    run.book.stages.add("activated")
    run.activation = None
    run.ui_actions["activated"] = (off_act, 10.03, None)
    monkeypatch.setattr(run.policy, "choose", lambda *a: dev_idx)
    off_dev2 = run.offer(frame, scene=s_hideout, captured=12.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    run.ack(off_dev2, True, 12.03)
    monkeypatch.setattr(run.policy, "choose", lambda *a: 0)
    run.offer(frame, scene=s_hideout, captured=12.6, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    assert run.last_rewards.get("interface_waste", 0.) <= -0.25
    run.close()


def test_boss_fallback_shots_skip_whiff_and_ladder_entry_rewards_boss_visible(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import options

    run = ScoreRun(tmp_path, FakeEncoder(), "boss-fallback-ladder")
    zone = run.book.zone = run.book.unfinished = "MapCliffside:77"
    run.book.kind = "combat"
    frame = np.zeros((576, 960, 3), np.uint8)
    controls = {"move_up": "move_up", "mouse_right": "Ice_Shot", "skill_6": "Snipe"}

    pre_arena = Scene("field", (Target("ladder", (420, 220)),), life=1.0, inventory_closed=True)
    opts_pre = options(pre_arena, controls)
    ladder_idx = next(i for i, o in enumerate(opts_pre) if o.label == "ladder" and o.duration == .58)
    move_idx = next(i for i, o in enumerate(opts_pre) if o.keys == ("move_up",))
    monkeypatch.setattr(run.policy, "choose", lambda *a: ladder_idx)
    o_lad1 = run.offer(frame, scene=pre_arena, captured=1.0, zone=zone, kind="combat", atlas=True, deaths=0, bound=controls)
    run.ack(o_lad1, True, 1.03)
    o_lad2 = run.offer(frame, scene=pre_arena, captured=2.0, zone=zone, kind="combat", atlas=True, deaths=0, bound=controls)
    assert run.last_rewards.get("delay", 0.) < 0.
    assert run.last_rewards.get("boss_entry", 0.) == 0.
    run.ack(o_lad2, True, 2.03)

    monkeypatch.setattr(run.policy, "choose", lambda *a: move_idx)
    o_walk = run.offer(frame, scene=pre_arena, captured=2.8, zone=zone, kind="combat", atlas=True, deaths=0, bound=controls)
    run.ack(o_walk, True, 2.83)

    boss_entered = Scene("field", (), life=1.0, signals=("boss_visible",), inventory_closed=True)
    boss_opts = options(boss_entered, controls)
    ice_idx = next(i for i, o in enumerate(boss_opts) if o.keys == ("mouse_right",))
    monkeypatch.setattr(run.policy, "choose", lambda *a: ice_idx)
    o_shot = run.offer(frame, scene=boss_entered, captured=3.5, zone=zone, kind="combat", atlas=True, deaths=0, bound=controls)
    assert run.totals.get("boss_entry", 0.) == pytest.approx(.8)
    assert o_shot is not None and o_shot.action.keys == ("mouse_right",)
    run.ack(o_shot, True, 3.53)

    run.offer(frame, scene=boss_entered, captured=4.2, zone=zone, kind="combat", atlas=True, deaths=0, bound=controls)
    assert run.last_rewards.get("whiff", 0.) == 0.

    o_lad_again = run.offer(frame, scene=pre_arena, captured=5.0, zone=zone, kind="combat", atlas=True, deaths=0, bound=controls)
    run.ack(o_lad_again, True, 5.03)
    run.offer(frame, scene=boss_entered, captured=5.8, zone=zone, kind="combat", atlas=True, deaths=0, bound=controls)
    assert run.totals.get("boss_entry", 0.) == pytest.approx(.8)

    from tests.test_v413_boss_bar_detection import _make_boss_bar_frame
    boss_full = _make_boss_bar_frame(width=339, with_name=True)
    boss_hurt = _make_boss_bar_frame(width=238, with_name=True)
    run.focus = SimpleNamespace(boss_point=None, observe=lambda *a: (None, ("boss_visible",)))
    o_dmg = run.offer(boss_full, scene=Scene("field", (), life=1.0, inventory_closed=True),
                      captured=7.0, zone=zone, kind="combat", atlas=True, deaths=0, bound=controls)
    assert o_dmg is not None and o_dmg.action.keys == ("mouse_right",)
    assert "confirmed_target" in o_dmg.signals
    run.ack(o_dmg, True, 7.03)
    run.attack_confirmed(7.03)
    run._observe_enemy(boss_hurt, 7.4)
    assert run.rewards.get("damage", 0.) > 0.
    run.close()


def test_non_combat_prep_and_escape_shot_penalized_when_zero_enemies_and_exempt_in_combat(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import options

    frame = np.zeros((576, 960, 3), np.uint8)
    controls = {
        "move_down": "move_down",
        "mouse_right": "Ice_Shot",
        "skill_2": "Ice-Tipped_Arrows",
        "skill_5": "Barrage",
        "skill_8": "Escape_Shot",
    }

    for key_name in ("skill_2", "skill_5", "skill_8"):
        run = ScoreRun(tmp_path / f"empty_{key_name}", FakeEncoder(), f"empty_{key_name}")
        sc1 = Scene("field", life=1.0, mana=1.0, bars=())
        opts = options(sc1, controls)
        pick = next(i for i, o in enumerate(opts) if o.keys == (key_name,))
        monkeypatch.setattr(run.policy, "choose", lambda *a, idx=pick: idx)
        if key_name == "skill_8":
            monkeypatch.setattr(run.exploration, "observe", lambda *a, **kw: 0.25)
        offer = run.offer(frame, scene=sc1, captured=10.0, zone="MapEmpty:1", kind="combat", atlas=True, deaths=0, bound=controls)
        run.ack(offer, True, 10.03)
        sc2 = Scene("field", life=1.0, mana=0.92, bars=())
        run.offer(frame, scene=sc2, captured=11.0, zone="MapEmpty:1", kind="combat", atlas=True, deaths=0, bound=controls)
        assert run.last_rewards.get("whiff", 0.0) <= -0.15
        run.close()

    for key_name in ("skill_2", "skill_5", "skill_8"):
        run = ScoreRun(tmp_path / f"combat_{key_name}", FakeEncoder(), f"combat_{key_name}")
        sc_combat = Scene("field", life=1.0, mana=1.0, bars=((440, 210, 40),))
        opts = options(sc_combat, controls)
        pick = next(i for i, o in enumerate(opts) if o.keys == (key_name,))
        monkeypatch.setattr(run.policy, "choose", lambda *a, idx=pick: idx)
        offer = run.offer(frame, scene=sc_combat, captured=10.0, zone="MapFight:1", kind="combat", atlas=True, deaths=0, bound=controls)
        run.ack(offer, True, 10.03)
        sc_after = Scene("field", life=1.0, mana=0.92, bars=())
        run.offer(frame, scene=sc_after, captured=11.0, zone="MapFight:1", kind="combat", atlas=True, deaths=0, bound=controls)
        assert run.last_rewards.get("whiff", 0.0) == 0.0
        run.close()


def test_post_activate_accidental_empty_atlas_node_close_preserves_activation_and_confirms_portal(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import Option, options

    run = ScoreRun(tmp_path, FakeEncoder(), "post-activate-protect")
    hub = run.book.private_hub = run.book.zone = "HideoutShrine:1"
    run.book.kind = "hideout"
    run.book.supplied = True
    run.book.unfinished = "MapCliffside:1"
    run.book.stages.update(("atlas", "selected", "inserted"))
    run.book.slot_tier = 1
    frame = np.zeros((576, 960, 3), np.uint8)

    def pick_label(t, scene, label):
        opts = options(scene, ())
        idx = next(i for i, o in enumerate(opts) if o.label == label)
        monkeypatch.setattr(run.policy, "choose", lambda *a: idx)
        offer = run.offer(frame, scene=scene, captured=t, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
        run.ack(offer, True, t + 0.03)
        return offer

    act_scene = Scene(
        "atlas",
        (Target("activate", (412, 375)), Target("close", (600, 16))),
        signals=("atlas", "selected", "occupied", "slot_tier_1", "slot_tier_one", "inserted"),
    )
    pick_label(10.0, act_scene, "activate")
    assert run.activation is not None and "activated" in run.ui_actions

    reopen_node = Scene("atlas", (Target("node", (685, 354)), Target("close", (600, 16))), signals=("atlas",))
    pick_label(11.0, reopen_node, "node")
    assert run.activation is not None and "activated" in run.ui_actions

    reopen_empty = Scene(
        "atlas",
        (Target("close", (600, 16)),),
        signals=("atlas", "selected", "slot_empty", "bag_unmarked"),
    )
    run.offer(frame, scene=reopen_empty, captured=11.6, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    pick_label(12.2, reopen_empty, "close")
    assert run.activation is not None and "activated" in run.ui_actions
    assert run.book.supplied is True
    assert run.book.slot_tier == 1
    assert "inserted" in run.book.stages

    portal_floor = Scene("hideout", (Target("device", (460, 180)), Target("ring", (490, 210)), Target("ring", (520, 230))), inventory_closed=True)
    run.offer(frame, scene=portal_floor, captured=13.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    run.offer(frame, scene=portal_floor, captured=13.6, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    assert "activated" in run.book.stages

    run.activation = (hub, 20.0, 0)
    run.arm_verification(SimpleNamespace(screen="atlas", zone=hub, signals=("atlas", "occupied"), action=Option("click", label="close")), 21.0)
    assert run.activation is None
    run.activation = (hub, 22.0, 0)
    run.arm_verification(SimpleNamespace(screen="atlas", zone=hub, signals=("atlas",), action=Option("transfer", label="stone")), 23.0)
    assert run.activation is None
    run.close()


def test_non_stale_valid_ring_sets_portal_available_and_stale_portal_does_not(tmp_path):
    run = ScoreRun(tmp_path, FakeEncoder(), "valid-ring-portal-available")
    hub = run.book.private_hub = run.book.zone = "HideoutShrine:1"
    run.book.kind = "hideout"
    run.book.unfinished = "MapCliffside:2"
    run.book.supplied = False

    ring_floor = Scene(
        "hideout",
        (Target("device", (460, 180)), Target("ring", (490, 210)), Target("stash", (280, 300))),
        signals=("bag_unmarked",),
        inventory_closed=True,
    )
    assert run.has_portal_available(ring_floor, hub, 10.0) is True
    assert run.has_portal_available(Scene("vendor_dialog", ()), hub, 12.0) is True

    no_ring_with_device = Scene("hideout", (Target("device", (460, 180)),), signals=("bag_unmarked",), inventory_closed=True)
    assert run.has_portal_available(no_ring_with_device, hub, 13.0) is False

    assert run.has_portal_available(ring_floor, hub, 14.0) is True
    assert run.has_portal_available(Scene("vendor_dialog", ()), hub, 50.0) is False

    assert run.has_portal_available(ring_floor, hub, 51.0) is True
    frame = np.zeros((576, 960, 3), np.uint8)
    atlas_empty = Scene("atlas", (Target("close", (600, 16)),), signals=("atlas", "selected", "slot_empty", "bag_unmarked"))
    run._observe(frame, atlas_empty, 52.0, hub, "hideout", False, 0)
    run._observe(frame, atlas_empty, 53.0, hub, "hideout", False, 0)
    assert run.has_portal_available(Scene("vendor_dialog", ()), hub, 54.0) is False

    run.activation = (hub, 1.0, 0)
    assert run.has_portal_available(Scene("vendor_dialog", ()), hub, 20.0) is False
    run.activation = None

    run.book.overtime_return = "MapCliffside:2"
    assert run.has_portal_available(ring_floor, hub, 55.0) is False

    run.book.overtime_return = ""
    run.book.unfinished = ""
    run.book.last_clear = "MapCliffside:1"
    run.book.cleared.add("MapCliffside:1")
    run.book.returned.add("MapCliffside:1")
    assert run.has_portal_available(ring_floor, hub, 56.0) is False

    run.book.stages.add("activated")
    assert run.has_portal_available(ring_floor, hub, 57.0) is True
    run.close()


def test_exp_r2_empty_supply_clears_south_stash_goal_and_steers_north(tmp_path):
    import json
    import shutil
    from pathlib import Path

    exp_r2 = Path(r"C:\Users\NX3GAMES\AppData\Local\Temp\poe2-v477-rec\exp_r2.json")
    if not exp_r2.is_file():
        pytest.skip("live exp_r2 fixture missing")

    rl_dir = tmp_path / "score_rl"
    rl_dir.mkdir(parents=True)
    shutil.copy2(exp_r2, rl_dir / "expedition_v1.json")
    run = ScoreRun(tmp_path, FakeEncoder(), "exp-r2-north")
    hub = run.book.private_hub
    frame = np.zeros((576, 960, 3), np.uint8)
    empty_south_floor = Scene(
        "hideout",
        (Target("stash", (346, 377)),),
        signals=("bag_unmarked", "supply_empty_t1", "supply_empty_tier"),
        supply_offset=(-65, 35),
        offset=None,
        inventory_closed=True,
    )
    offer = run.offer(frame, scene=empty_south_floor, captured=100.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=("move_up",))
    assert offer is not None
    assert run.landmark_key == f"{hub}/device"
    assert offer.offset == (12, -210)
    run.close()


def test_v11483_open_atlas_tree_when_atlas_checked_applies_strong_penalty_and_reduces_prior(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import options, features, action_groups

    run = ScoreRun(tmp_path, FakeEncoder(), "atlas-checked-strong")
    zone = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    frame = np.zeros((576, 960, 3), np.uint8)
    s_unchecked = Scene("hideout", (Target("device", (450, 220)),), signals=("atlas_check_available",), inventory_closed=True)
    s_checked = Scene("hideout", (Target("device", (450, 220)),), signals=("atlas_checked",), inventory_closed=True)
    tree_plain = Scene("atlas_tree", (Target("close", (600, 16)),), signals=("atlas_close_ready",))

    opts_u = options(s_unchecked, ())
    st_u, mat_u = features(frame, s_unchecked, opts_u, [0.] * 96, None)
    opts_c = options(s_checked, ())
    st_c, mat_c = features(frame, s_checked, opts_c, [0.] * 96, None)
    open_u = next(i for i, o in enumerate(opts_u) if o.label == "open_atlas_tree")
    wait_u = next(i for i, o in enumerate(opts_u) if o.kind == "wait")
    open_c = next(i for i, o in enumerate(opts_c) if o.label == "open_atlas_tree")
    wait_c = next(i for i, o in enumerate(opts_c) if o.kind == "wait")
    assert not np.array_equal(action_groups(mat_u, st_u)[open_u], action_groups(mat_u, st_u)[wait_u])
    assert np.array_equal(action_groups(mat_c, st_c)[open_c], action_groups(mat_c, st_c)[wait_c])

    run.atlas_progress.checked = True
    run.recover(zone, 0.5, "menu_or_edit")
    prob_before = float(run.policy.probabilities(st_c, mat_c)[open_c])

    def step(t, scene, label=None):
        pool = options(scene, ())
        idx = next(i for i, c in enumerate(pool) if c.label == label) if label else 0
        monkeypatch.setattr(run.policy, "choose", lambda *args, i=idx: i)
        offer = run.offer(frame, scene=scene, captured=t, zone=zone, kind="hideout", atlas=False, deaths=0, bound=())
        run.ack(offer, True, t + .03)

    step(1.0, s_checked, "open_atlas_tree")
    step(1.5, tree_plain, "close_atlas_tree")
    step(2.0, s_checked)
    step(3.0, s_checked, "open_atlas_tree")
    step(3.5, tree_plain, "close_atlas_tree")
    step(4.0, s_checked)
    step(5.0, s_checked, "open_atlas_tree")
    step(5.5, tree_plain, "close_atlas_tree")
    step(6.0, s_checked)
    run.close()

    rows = [json.loads(line) for line in run.log_path.read_bytes().splitlines()]
    penalties = [
        r["scores"]["repeat_view"]
        for r in rows
        if r.get("event") == "result" and r.get("action") == "panel/open_atlas_tree" and "repeat_view" in r.get("scores", {})
    ]
    assert len(penalties) == 3 and min(penalties) == -2.75
    assert not [
        r for r in rows
        if r.get("event") == "delayed_result" and r.get("action") == "panel/open_atlas_tree" and "repeat_view" in r.get("scores", {})
    ]
    assert any(run.policy.skips)
    iv_adj = run.interface.estimate("hideout", s_checked.signals, ["device"], [run._name(o) for o in opts_c])
    assert float(run.policy.probabilities(st_c, mat_c)[open_c]) < prob_before * 0.75
    assert float(run.policy.probabilities(st_c, mat_c, *iv_adj)[open_c]) < prob_before * 0.5


def test_v11483_steering_value_guides_around_walls_and_pillars_without_interface_flattening(tmp_path):
    import cv2
    from play_runtime.vision_score_policy import InterfaceValue, SteeringValue
    from play_runtime.vision_score_run import _hideout_waypoint
    from play_runtime.vision_score_scene import options

    iv = InterfaceValue(None)
    dec_move = dict(
        source="score_policy", event="decision", ack=True, session="s1", captured=1.0,
        screen="hideout", signals=["atlas_checked"], labels=["device"], action="move_left", bars=[],
    )
    iv.observe(dec_move)
    iv.observe(dict(dec_move, event="result", scores={"detour": -0.3}))
    assert iv.values == {}

    sv_zero = SteeringValue(None)
    for i, act in enumerate(("move_right", "move_left")):
        d = dict(dec_move, captured=10. + i, action=act, start_offset=[160, 0])
        sv_zero.observe(dict(d, event="result", scores={}))
    hideout_walk = Scene("hideout", (), inventory_closed=True, offset=(160, 0))
    walk_opts = options(hideout_walk, ("move_up", "move_down", "move_left", "move_right"))
    assert sv_zero.values(walk_opts, (160, 0), screen="hideout") == ()

    for sign in (1., -1.):
        sv = SteeringValue(None)
        for i in range(12):
            for j, (act, dot_r) in enumerate((("move_right", 0.25), ("move_up", -0.10), ("move_left", -0.35))):
                row = dict(
                    source="score_policy", event="result", ack=True, session="s2",
                    captured=float(i * 4 + j), screen="hideout", bars=[], action=act,
                    start_offset=[160, 0], scores={"approach": sign * dot_r},
                )
                sv.observe(row)
        adv, w = sv.values(walk_opts, (160, 0), screen="hideout")
        assert w > 0.5
        i_right = next(k for k, o in enumerate(walk_opts) if o.keys == ("move_right",))
        i_up = next(k for k, o in enumerate(walk_opts) if o.keys == ("move_up",))
        i_left = next(k for k, o in enumerate(walk_opts) if o.keys == ("move_left",))
        assert sign * (adv[i_right] - adv[i_left]) > 0.
        assert sign * (adv[i_right] - adv[i_up]) > 0.

    sv_stall = SteeringValue(None)
    for i in range(8):
        sv_stall.observe(dict(
            source="score_policy", event="result", ack=True, session="s3", captured=float(i * 2),
            screen="hideout", bars=[], action="move_right", stalled=1.0, blocked_dir=[1.0, 0.0],
            scores={"stall": -0.25},
        ))
        sv_stall.observe(dict(
            source="score_policy", event="result", ack=True, session="s3", captured=float(i * 2 + 1),
            screen="hideout", bars=[], action="move_up", stalled=1.0, blocked_dir=[1.0, 0.0],
            scores={"approach": 0.20},
        ))
    stall_adv, _ = sv_stall.values(walk_opts, (160, 0), blocked=(1.0, 0.0), stalled=True, screen="hideout")
    i_right = next(k for k, o in enumerate(walk_opts) if o.keys == ("move_right",))
    i_up = next(k for k, o in enumerate(walk_opts) if o.keys == ("move_up",))
    assert stall_adv[i_up] > stall_adv[i_right]

    wall_bgr = tuple(int(c) for c in cv2.cvtColor(np.uint8([[[125, 45, 160]]]), cv2.COLOR_HSV2BGR)[0, 0])
    player_bgr = tuple(int(c) for c in cv2.cvtColor(np.uint8([[[15, 220, 220]]]), cv2.COLOR_HSV2BGR)[0, 0])
    raw = np.zeros((1351, 2560, 3), np.uint8)
    raw[255:1055, 905:1655] = (40, 40, 40)
    cx, cy = 1280, round(0.485 * 1351)
    cv2.rectangle(raw, (cx - 240, cy - 220), (cx + 240, cy + 140), wall_bgr, 16)
    cv2.rectangle(raw, (cx - 120, cy - 48), (cx + 70, cy - 32), wall_bgr, -1)
    raw[cy - 3:cy + 3, cx - 2:cx + 3] = player_bgr
    wp, rem = _hideout_waypoint(raw, (0, -140))
    assert wp is not None and rem is not None and wp[0] > 40


def test_v11483_score_run_snapshots_stalled_sideways_detour_and_skips_cloned_hold_stall(tmp_path, monkeypatch):
    from play_runtime.vision_score_run import Offer
    from play_runtime.vision_score_scene import options

    run = ScoreRun(tmp_path, FakeEncoder(), "hub-stall-snapshot")
    zone = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    frame = np.zeros((576, 960, 3), np.uint8)
    run.reader.frame = frame
    run.reader.original = np.zeros((1351, 2560, 3), np.uint8)
    bound = ("move_up", "move_down", "move_left", "move_right")

    def step_move(t, offset, key_name, *, signals=("tab_map_visible",)):
        sc = Scene("hideout", (Target("device", (450, 220)),), signals=signals, inventory_closed=True, offset=offset)
        opts = options(sc, bound)
        idx = next(i for i, o in enumerate(opts) if o.keys == (key_name,))
        monkeypatch.setattr(run.policy, "choose", lambda *args, i=idx: i)
        off = run.offer(frame, scene=sc, captured=t, zone=zone, kind="hideout", atlas=False, deaths=0, bound=bound)
        if off is not None:
            run.ack(off, True, t + 0.03)
        return off

    step_move(1.0, (0.0, -140.0), "move_right")
    o_stalled = step_move(2.0, (0.0, -140.0), "move_up")
    assert o_stalled is not None
    assert o_stalled.stalled >= 1.0
    assert o_stalled.blocked_dir == (1.0, 0.0)
    assert run.last_rewards.get("stall", 0.0) < 0.0

    step_move(3.0, (0.0, -120.0), "move_up")
    assert run._hub_stalled == 0.0
    assert run._hub_blocked_dir is None
    assert run.steering.counts[("stalled", "side")] == 1

    o_clone_stall = step_move(4.0, (0.0, -120.0), "move_right")
    assert o_clone_stall is not None
    o_occluded = step_move(5.0, None, "move_up")
    assert "stall" not in run.last_rewards
    assert o_occluded is not None

    prev_off = Offer(
        5.0, np.array([0.0] * 190 + [1.0, 70.0 / 160.0, -10.0 / 160.0], np.float32),
        options(Scene("hideout", (), inventory_closed=True, offset=(0.0, -140.0)), bound)[0],
        np.zeros(56, np.float32), 0.2, 5, "hideout", zone, (), ("tab_map_visible",), 1.0, 1.0,
        remaining=180.0, offset=(0.0, -140.0),
    )
    next_sc = Scene("hideout", (), signals=("tab_map_visible",), inventory_closed=True, offset=(10.0, -140.0), remaining=165.0)
    run._start_landmark = run.landmark_key = zone + "/device"
    run.ack_time = 5.05
    run.rewards.clear()
    run._score_hub_motion(prev_off, next_sc, zone, 5.5, allow_recovery=True)
    assert "detour" not in run.rewards

    s_stale_ring = Scene("hideout", (Target("ring", (220, 220)),), signals=("stale_portal", "tab_map_visible"), inventory_closed=True, offset=(160.0, 0.0))
    run._hub_stalled = 0.0
    run._hub_blocked_dir = None
    for i in range(10):
        run.steering.observe(dict(source="score_policy", event="result", ack=True, session="m2", captured=float(100 + i * 2), screen="hideout", bars=[], action="move_right", start_offset=[160, 0], scores={"approach": 0.25}))
        run.steering.observe(dict(source="score_policy", event="result", ack=True, session="m2", captured=float(101 + i * 2), screen="hideout", bars=[], action="move_left", start_offset=[160, 0], scores={"approach": -0.35}))
    opts_ring = options(s_stale_ring, bound)
    adv_ring, _ = run.steering.values(opts_ring, s_stale_ring.offset, screen="hideout")
    i_r = next(k for k, o in enumerate(opts_ring) if o.keys == ("move_right",))
    assert adv_ring[i_r] > 0.0
    run.close()
    rows = [json.loads(line) for line in run.log_path.read_bytes().splitlines()]
    side_rows = [r for r in rows if r.get("event") == "result" and r.get("action") == "move_up" and r.get("stalled")]
    assert side_rows and side_rows[0]["blocked_dir"] == [1.0, 0.0]


def test_v11484_atlas_checked_persists_across_stale_portal_suppresses_check_available_and_penalizes_stale_ring(tmp_path, monkeypatch):
    from play_runtime import vision_session
    from play_runtime.vision_score_scene import features, options

    run = ScoreRun(tmp_path, FakeEncoder(), "v484-atlas-stale")
    hub = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    old_map = "MapWaywardIsle:3643366927"
    run.book.kind = "hideout"
    run.book.seen.update((hub, old_map))
    run.book.unfinished = run.book.overtime_return = old_map
    run.book.play_seconds[old_map] = 30.0
    frame = np.zeros((576, 960, 3), np.uint8)
    bound = ("move_up", "move_down", "move_left", "move_right")

    raw_hub = Scene("hideout", (Target("device", (450, 220)), Target("ring", (390, 220))), signals=("tab_map_closed",), inventory_closed=True)
    unchecked_obs = vision_session._attach_hideout_atlas_check(raw_hub, run.atlas_progress)
    assert "atlas_check_available" in unchecked_obs.signals and "atlas_checked" not in unchecked_obs.signals
    open_idx = next(i for i, o in enumerate(options(unchecked_obs, bound)) if o.label == "open_atlas_tree")
    monkeypatch.setattr(run.policy, "choose", lambda *a, i=open_idx: i)
    o_open = run.offer(frame, scene=unchecked_obs, captured=1.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=bound)
    run.ack(o_open, True, 1.03)
    assert run.atlas_progress.checked is True

    checked_obs = vision_session._attach_hideout_atlas_check(raw_hub, run.atlas_progress)
    assert "atlas_checked" in checked_obs.signals and "atlas_check_available" not in checked_obs.signals

    run.offer(frame, scene=Scene("field", life=1.0), captured=3.0, zone=old_map, kind="combat", atlas=True, deaths=0, bound=bound)
    assert run.atlas_progress.checked is True
    ret_obs = vision_session._attach_hideout_atlas_check(raw_hub, run.atlas_progress)
    assert "atlas_checked" in ret_obs.signals and "atlas_check_available" not in ret_obs.signals
    run.offer(frame, scene=ret_obs, captured=4.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=bound)
    assert run.atlas_progress.checked is True

    opts_hub = options(checked_obs, bound)
    open_c = next(i for i, o in enumerate(opts_hub) if o.label == "open_atlas_tree")
    st_hub, mat_hub = features(frame, checked_obs, opts_hub, [0.0] * 96, None)
    for t in (6.0, 8.0):
        monkeypatch.setattr(run.policy, "choose", lambda *a, i=open_c: i)
        o_rep = run.offer(frame, scene=checked_obs, captured=t, zone=hub, kind="hideout", atlas=False, deaths=0, bound=bound)
        run.ack(o_rep, True, t + 0.03)
        monkeypatch.setattr(run.policy, "choose", lambda *a: 0)
        run.offer(frame, scene=checked_obs, captured=t + 0.9, zone=hub, kind="hideout", atlas=False, deaths=0, bound=bound)
        assert run.last_rewards.get("repeat_view") == -2.75
    iv_open = run.interface.estimate("hideout", ("atlas_checked", "stale_portal"), ("device", "ring"), [run._name(o) for o in opts_hub])
    assert iv_open and iv_open[0][open_c] < -0.5
    p_open = float(run.policy.probabilities(st_hub, mat_hub, *iv_open)[open_c])
    assert p_open < 0.005

    ring_c = next(i for i, o in enumerate(opts_hub) if o.label == "ring" and o.duration == 2.2)
    monkeypatch.setattr(run.policy, "choose", lambda *a, i=ring_c: i)
    o_r1 = run.offer(frame, scene=checked_obs, captured=10.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=bound)
    assert "stale_portal" in o_r1.signals and "atlas_check_available" not in o_r1.signals
    run.ack(o_r1, True, 10.03)
    run.offer(frame, scene=checked_obs, captured=12.5, zone=hub, kind="hideout", atlas=False, deaths=0, bound=bound)
    assert run.last_rewards.get("repeat_map") == -2.75
    assert run.policy.skips[-1] is True

    monkeypatch.setattr(run.policy, "choose", lambda *a, i=ring_c: i)
    o_r2 = run.offer(frame, scene=checked_obs, captured=13.5, zone=hub, kind="hideout", atlas=False, deaths=0, bound=bound)
    run.ack(o_r2, True, 13.53)
    run.offer(frame, scene=Scene("field", life=1.0), captured=15.0, zone=old_map, kind="combat", atlas=True, deaths=0, bound=bound)
    assert run.last_rewards.get("repeat_map") == -2.75

    iv_ring = run.interface.estimate("hideout", ("atlas_checked", "stale_portal"), ("device", "ring"), [run._name(o) for o in opts_hub])
    assert iv_ring and iv_ring[0][ring_c] < -0.5

    run.book.streak = 2
    run.book.observe(old_map, "combat", True, 0, {"complete"})
    run.offer(frame, scene=raw_hub, captured=17.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=bound)
    assert run.atlas_progress.checked is False
    run.close()


def test_v11485_client_log_signals_cold_backscan_atlas_dead_portal_and_unknown_read(tmp_path, monkeypatch):
    import time
    from datetime import datetime
    from play_runtime import vision_session
    from play_runtime.vision_score_scene import Reader, options

    log_path = tmp_path / "KakaoClient.txt"
    now_str = datetime.now().strftime("%Y/%m/%d %H:%M:%S")
    spam = f'{now_str} 26141546 3ef23181 [INFO Client 27492] $Trader: WTS Divine\n' * 15000
    lines = (
        f'{now_str} 26141540 2caa061b [DEBUG Client 27492] Generating level 66 area "HideoutShrine" with seed 1\n'
        f'{now_str} 26141541 775ae813 [INFO Client 27492] [SCENE] Set Source [성소 은신처]\n'
        + spam
        + f'{now_str} 26141550 775ae813 [INFO Client 27492] [SCENE] Set Source [아틀라스]\n'
    )
    log_path.write_text(lines, encoding="utf-8")

    zt = vision_session._build_zone_tracker(root=tmp_path, log_path=log_path)
    zt.bind_target(27492, time.time() - 30.0)
    kind, _ = zt.poll(force=True)
    assert kind == "hideout"
    assert zt.instance_key == "HideoutShrine:1"
    assert zt.area_level == 66 and zt.area_tier == 2
    assert zt.log_atlas_open is True and zt.log_loading is False

    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(
            f'{now_str} 26141560 78f6ffee [WARN Client 27492] Atlas input suspension DISABLED\n'
            f'{now_str} 26141561 775ae813 [INFO Client 27492] [SCENE] Set Source [(null)]\n'
        )
    zt.poll(force=True)
    assert zt.log_atlas_open is False and zt.log_loading is True

    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(
            f'{now_str} 26141562 4cba6a99 [INFO Client 27492] [LOADING SCREEN] (성소 은신처) Duration = 0.91 seconds\n'
            f'{now_str} 26141563 3ef23181 [INFO Client 27492] : ConquerorsRangerIceShot 님이 사망했습니다.\n'
            f'{now_str} 26141564 3ef23181 [INFO Client 27492] : 오류 발생: 죽은 후에는 이 지역에 다시 들어갈 수 없습니다.(으)로 인해 인스턴스에 입장할 수 없습니다.\n'
        )
    zt.poll(force=True)
    assert zt.log_loading is False
    assert zt.death_count == 1
    assert zt.dead_portal_blocks == 1

    frame = np.full((576, 960, 3), 30, np.uint8)
    rd = Reader()
    rd.bind(frame, frame, 1.0)
    assert rd.read(frame, "unknown", "", None, False, False, private_hub=True) is None
    monkeypatch.setattr(rd, "hub", lambda f, k: Scene("hideout", (Target("device", (450, 220)),)))
    unk = rd.read(frame, "unknown", "", None, False, False, private_hub=True)
    assert unk is not None and unk.screen == "hideout" and unk.targets[0].name == "device"
    rd.close()

    run = ScoreRun(tmp_path / "sr", FakeEncoder(), "dead-portal")
    hub = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    run.book.seen.add("MapPrev:99")
    run.book.stages.add("activated")
    run.mark_dead_portal_from_log(hub)
    ring_sc = Scene("hideout", (Target("ring", (380, 260)), Target("device", (450, 220))), inventory_closed=True)
    opts = options(ring_sc, ())
    r_idx = next(i for i, o in enumerate(opts) if o.label == "ring")
    monkeypatch.setattr(run.policy, "choose", lambda *a, i=r_idx: i)
    off = run.offer(frame, scene=ring_sc, captured=10.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    assert "stale_portal" in off.signals
    run.ack(off, True, 10.05)
    run.offer(frame, scene=ring_sc, captured=11.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    assert run.last_rewards.get("repeat_map") == -2.75
    run.close()


def test_v11494_uncleared_field_penalizes_portal_button_and_ring_and_uses_interface_value(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import features, options

    run = ScoreRun(tmp_path, FakeEncoder(), "uncleared-portal-suppress")
    run.book.private_hub = "HideoutShrine:1"
    run.book.zone = run.book.unfinished = "MapFortress:30468048"
    run.book.kind = "combat"
    frame = np.zeros((576, 960, 3), np.uint8)
    bounds = ("move_up", "move_right", "mouse_right")
    btn_scene = Scene("field", (Target("button", (753, 523)),), life=1.0, inventory_closed=True)
    btn_opts = options(btn_scene, bounds)
    btn_idx = next(i for i, o in enumerate(btn_opts) if o.label == "button" and o.duration == .58)
    move_idx = next(i for i, o in enumerate(btn_opts) if o.keys == ("move_right",))

    class FakeRewardNet:
        def predict(self, before, after, point, vec, zk):
            return 1.0, 0.1, np.zeros(4, np.float32)

    run.reward_net = FakeRewardNet()
    x_btn, a_btn = features(frame, btn_scene, btn_opts, [0.] * 96, None)
    p_btn_before = float(run.policy.probabilities(x_btn, a_btn)[btn_idx])

    for i in range(4):
        t0 = 10.0 + i * 2.0
        monkeypatch.setattr(run.policy, "choose", lambda *a, idx=btn_idx: idx)
        off = run.offer(frame, scene=btn_scene, captured=t0, zone="MapFortress:30468048", kind="combat", atlas=True, deaths=0, bound=bounds)
        run.ack(off, True, t0 + 0.03)
        monkeypatch.setattr(run.policy, "choose", lambda *a, idx=move_idx: idx)
        res = run.offer(frame, scene=btn_scene, captured=t0 + 1.0, zone="MapFortress:30468048", kind="combat", atlas=True, deaths=0, bound=bounds)
        assert run.last_rewards.get("portal_waste") == -2.75
        assert run.last_rewards.get("reward_net", 0.0) <= 0.0
        run.ack(res, True, t0 + 1.03)

    ui_btn = run.interface.estimate("field", btn_scene.signals, ("button",), ((run._name(c), c.duration) for c in btn_opts))
    assert ui_btn and ui_btn[0][btn_idx] < 0.0 and ui_btn[0][move_idx] == 0.0
    assert run.interface._state_key("field", (), (x for x in ("ladder",)))[2] == frozenset(("ladder",))
    assert float(run.policy.probabilities(x_btn, a_btn, *ui_btn)[btn_idx]) < p_btn_before * 0.35

    ring_scene = Scene("field", (Target("button", (753, 523)), Target("ring", (619, 168))), life=1.0, inventory_closed=True)
    ring_opts = options(ring_scene, bounds)
    ring_idx = next(i for i, o in enumerate(ring_opts) if o.label == "ring" and o.duration == .58)
    r_move_idx = next(i for i, o in enumerate(ring_opts) if o.keys == ("move_right",))
    x_ring, a_ring = features(frame, ring_scene, ring_opts, [0.] * 96, None)
    p_ring_before = float(run.policy.probabilities(x_ring, a_ring)[ring_idx])

    for i in range(4):
        t0 = 30.0 + i * 2.0
        monkeypatch.setattr(run.policy, "choose", lambda *a, idx=ring_idx: idx)
        off = run.offer(frame, scene=ring_scene, captured=t0, zone="MapFortress:30468048", kind="combat", atlas=True, deaths=0, bound=bounds)
        run.ack(off, True, t0 + 0.03)
        monkeypatch.setattr(run.policy, "choose", lambda *a, idx=r_move_idx: idx)
        res = run.offer(frame, scene=ring_scene, captured=t0 + 1.0, zone="MapFortress:30468048", kind="combat", atlas=True, deaths=0, bound=bounds)
        assert run.last_rewards.get("early_exit_attempt") == -2.5
        assert run.last_rewards.get("reward_net", 0.0) <= 0.0
        run.ack(res, True, t0 + 1.03)

    combat_ring = Scene(
        "field",
        (Target("button", (753, 523)), Target("ring", (619, 168))),
        life=1.0,
        bars=((420, 220, 48),),
        inventory_closed=True,
    )
    combat_opts = options(combat_ring, bounds)
    c_ring_idx = next(i for i, o in enumerate(combat_opts) if o.label == "ring" and o.duration == .58)
    c_atk_idx = next(i for i, o in enumerate(combat_opts) if o.keys == ("mouse_right",))
    for k in range(6):
        run.combat.observe(dict(source="score_policy", event="result", ack=True, session="c", captured=float(k),
                                screen="field", bars=[[420, 220, 48]], action="mouse_right",
                                aim_relation="direct", scores={"damage": 0.4}))
    captured_adj = []
    orig_choose = run.policy.choose
    monkeypatch.setattr(run.policy, "choose", lambda st, vec, *adj: (captured_adj.append(adj), orig_choose(st, vec, *adj))[1])
    off_c = run.offer(frame, scene=combat_ring, captured=50.0, zone="MapFortress:30468048", kind="combat", atlas=True, deaths=0, bound=bounds)
    run.ack(off_c, True, 50.03)
    assert captured_adj and len(captured_adj[-1]) == 1
    assert captured_adj[-1][0][c_ring_idx] < 0.0 and captured_adj[-1][0][c_atk_idx] >= 0.0

    ui_ring = run.interface.estimate("field", ring_scene.signals, ("button", "ring"), ((run._name(c), c.duration) for c in ring_opts))
    assert ui_ring and ui_ring[0][ring_idx] < 0.0
    assert float(run.policy.probabilities(x_ring, a_ring, *ui_ring)[ring_idx]) < p_ring_before * 0.35

    run.book.cleared.add("MapFortress:30468048")
    run.book.last_clear = "MapFortress:30468048"
    run.book.unfinished = ""
    cleared_ring = Scene("field", ring_scene.targets, life=1.0, signals=("map_cleared",), inventory_closed=True)
    x_clr, a_clr = features(frame, cleared_ring, ring_opts, [0.] * 96, None)
    assert float(run.policy.probabilities(x_clr, a_clr)[ring_idx]) > 0.01
    monkeypatch.setattr(run.policy, "choose", lambda *a, idx=ring_idx: idx)
    off_clr = run.offer(frame, scene=cleared_ring, captured=60.0, zone="MapFortress:30468048", kind="combat", atlas=True, deaths=0, bound=bounds)
    run.ack(off_clr, True, 60.03)
    run.offer(frame, scene=Scene("hideout", inventory_closed=True), captured=61.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=bounds)
    assert run.last_rewards.get("return") == 2.0
    assert "early_exit" not in run.last_rewards
    assert "early_exit_attempt" not in run.last_rewards
    run.close()


def test_v11495_stalled_frontier_retires_and_switches_sector(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import options
    from play_runtime.vision_survey import Survey

    survey = Survey(tmp_path)
    mask = np.zeros((338, 640), np.uint8)
    mask[100:240, 240:243] = 1
    mask[140:143, 180:360] = 1
    assert survey.observe("MapAugury:1", mask, (-77, 41), ((-77, 41), (180, -120))) == (-77, 41)
    survey.retire_stalled_frontier(mask, (-77, 41), ((-77, 41), (180, -120)))
    nxt = survey.observe("MapAugury:1", mask, (-77, 41), ((-77, 41), (180, -120)))
    assert nxt == (180, -120)
    assert survey.observe("MapAugury:1", mask, (-75, 40), ((-75, 40),)) is None

    paired = Survey(tmp_path / "paired")
    paired._open("MapAugury:1", mask.shape)
    paired.pair = ((mask, (-77, 41)), (mask, (-77, 41)))
    paired.goals = [[-77.0, 41.0]]
    paired.pair_id = paired.goal = 0
    paired.retire_stalled_frontier(mask, (-77, 41), ((-77, 41), (180, -120)))
    assert paired.pair and paired.pair_id == 0
    assert paired.observe("MapAugury:1", mask, None, ((-77, 41), (180, -120))) == (180, -120)
    assert paired.observe("MapAugury:1", mask, None, ((-75, 40),)) is None

    run = ScoreRun(tmp_path / "run", FakeEncoder(), "stalled-frontier")
    zone = run.book.zone = run.book.unfinished = "MapAugury:1"
    run.book.kind = "combat"
    frame = np.zeros((576, 960, 3), np.uint8)
    bounds = ("move_up", "move_left", "move_right")
    sc_stuck = Scene(
        "field",
        (),
        life=1.0,
        offset=(-77, 41),
        frontiers=((-77, 41), (180, -120)),
        inventory_closed=True,
    )
    opts = options(sc_stuck, bounds)
    left_idx = next(i for i, o in enumerate(opts) if o.keys == ("move_left",))
    monkeypatch.setattr(run.policy, "choose", lambda *a: left_idx)
    retired_calls = []
    orig_retire = run.survey.retire_stalled_frontier
    monkeypatch.setattr(
        run.survey,
        "retire_stalled_frontier",
        lambda m, o=None, c=(): (retired_calls.append((m, o, c)), orig_retire(m, o, c))[-1],
    )
    run._map_walls = mask
    for i in range(8):
        t = 10.0 + i * 3.0
        off = run.offer(frame, scene=sc_stuck, captured=t, zone=zone, kind="combat", atlas=True, deaths=0, bound=bounds)
        if off is not None:
            run.ack(off, True, t + 0.03)
    assert len(retired_calls) == 1
    assert retired_calls[0][1] == (-77, 41)
    assert run.book.closest.get(f"{zone}/frontier/open/3") is None
    run.close()


def test_v11495_lever_plaque_mechanism_reward_and_tracker_map_complete(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import Reader, options

    frame = np.zeros((576, 960, 3), np.uint8)
    frame[195:213, 455:505] = 20
    frame[199:208, 466:494] = 195
    rd = Reader()
    monkeypatch.setattr(rd, "region", lambda _f, box, _s=2.0: (
        [{"text": "레버", "x": 10, "y": 4, "w": 20, "h": 10}] if box[0] >= 400 and box[2] <= 560 else []
    ))
    sc_idle = rd.field(frame, True, False, combat=False)
    assert any(t.name == "ladder" and 455 <= t.point[0] <= 505 for t in sc_idle.targets)
    assert "mechanism_visible" in sc_idle.signals
    sc_combat = rd.field(frame, True, False, combat=True)
    assert not any(t.name == "ladder" for t in sc_combat.targets)

    monkeypatch.setattr(rd, "region", lambda _f, box, _s=2.0: (
        [{"text": "투기장", "x": 10, "y": 4, "w": 20, "h": 10}] if box[0] >= 400 and box[2] <= 560 else []
    ))
    sc_arena = rd.field(frame, True, False, combat=False)
    assert any(t.name == "ladder" for t in sc_arena.targets)
    assert "mechanism_visible" not in sc_arena.signals

    monkeypatch.setattr(rd, "region", lambda _f, box, _s=2.0: (
        [{"text": "지도 완료", "x": 20, "y": 20, "w": 60, "h": 14}] if box[0] >= 700 else []
    ))
    sc_done = rd.field(frame, True, True, combat=False)
    assert "complete" in sc_done.signals
    rd.close()

    run = ScoreRun(tmp_path, FakeEncoder(), "lever-mechanism")
    zone = run.book.zone = run.book.unfinished = "MapAugury:2"
    run.book.kind = "combat"
    sc_lever = Scene("field", (Target("ladder", (480, 204)),), life=1.0, signals=("mechanism_visible",), inventory_closed=True)
    opts = options(sc_lever, ("move_up",))
    lad_idx = next(i for i, o in enumerate(opts) if o.label == "ladder")
    monkeypatch.setattr(run.policy, "choose", lambda *a: lad_idx)
    off = run.offer(frame, scene=sc_lever, captured=10.0, zone=zone, kind="combat", atlas=True, deaths=0, bound=("move_up",))
    run.ack(off, True, 10.03)
    sc_after = Scene("field", (), life=1.0, inventory_closed=True)
    monkeypatch.setattr(run.policy, "choose", lambda *a: 0)
    run.offer(frame, scene=sc_after, captured=11.0, zone=zone, kind="combat", atlas=True, deaths=0, bound=("move_up",))
    assert "mechanism" not in run.last_rewards
    run.offer(frame, scene=sc_lever, captured=12.0, zone=zone, kind="combat", atlas=True, deaths=0, bound=("move_up",))
    assert "mechanism" not in run.last_rewards

    monkeypatch.setattr(run.policy, "choose", lambda *a: lad_idx)
    off2 = run.offer(frame, scene=sc_lever, captured=14.0, zone=zone, kind="combat", atlas=True, deaths=0, bound=("move_up",))
    run.ack(off2, True, 14.03)
    monkeypatch.setattr(run.policy, "choose", lambda *a: 0)
    off3 = run.offer(frame, scene=sc_after, captured=15.0, zone=zone, kind="combat", atlas=True, deaths=0, bound=("move_up",))
    run.ack(off3, True, 15.03)
    run.offer(frame, scene=sc_after, captured=16.0, zone=zone, kind="combat", atlas=True, deaths=0, bound=("move_up",))
    assert run.last_rewards.get("mechanism") == pytest.approx(0.65)
    run.close()


def test_v11495_play_seconds_clamped_and_stagnant_field_triggers_overtime_return(tmp_path, monkeypatch):
    from play_runtime.vision_expedition import Expedition
    from play_runtime.vision_score_scene import options

    exp = Expedition(tmp_path / "exp")
    exp.private_hub = "HideoutShrine:1"
    exp.seen.update(("MapA:1", "MapB:1", "MapC:1"))
    exp.cleared.update(("MapA:1", "MapB:1"))
    exp.play_seconds = {"MapA:1": 6883.0, "MapB:1": 400.0, "MapC:1": 0.0}
    exp.unfinished = exp.zone = "MapC:1"
    exp.save()

    reloaded = Expedition(tmp_path / "exp")
    assert reloaded.play_seconds["MapA:1"] == pytest.approx(900.0)
    assert reloaded.mean_duration() == pytest.approx(650.0)

    exp_max = Expedition(tmp_path / "exp_max")
    exp_max.seen.update(("M1:1", "M2:1"))
    exp_max.cleared.add("M1:1")
    exp_max.play_seconds = {"M1:1": 2400.0, "M2:1": 1200.0}
    exp_max.unfinished = exp_max.zone = "M2:1"
    exp_max.save()
    exp_max2 = Expedition(tmp_path / "exp_max")
    assert exp_max2.mean_duration() == pytest.approx(900.0)
    assert exp_max2.record_time("M2:1", 1.0) == pytest.approx(-0.02)

    run = ScoreRun(tmp_path / "run", FakeEncoder(), "stagnant-overtime")
    zone = run.book.zone = run.book.unfinished = "MapAugury:3"
    run.book.private_hub = "HideoutShrine:1"
    run.book.seen.add(zone)
    run.book.kind = "combat"
    frame = np.zeros((576, 960, 3), np.uint8)
    bounds = ("move_up",)
    sc = Scene("field", (Target("button", (753, 523)), Target("ring", (500, 220))), life=1.0, inventory_closed=True)
    opts = options(sc, bounds)
    wait_idx = next(i for i, o in enumerate(opts) if o.kind == "wait")
    ring_idx = next(i for i, o in enumerate(opts) if o.label == "ring")

    monkeypatch.setattr(run.policy, "choose", lambda *a: wait_idx)
    off1 = run.offer(frame, scene=sc, captured=10.0, zone=zone, kind="combat", atlas=True, deaths=0, bound=bounds)
    assert "map_overtime" not in off1.signals
    run.ack(off1, True, 10.03)
    monkeypatch.setattr(run.policy, "choose", lambda *a: 0)
    off_hub = run.offer(frame, scene=Scene("hideout", inventory_closed=True), captured=250.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=bounds)
    run.ack(off_hub, True, 250.03)
    monkeypatch.setattr(run.policy, "choose", lambda *a: wait_idx)
    off_back = run.offer(frame, scene=sc, captured=252.0, zone=zone, kind="combat", atlas=True, deaths=0, bound=bounds)
    assert "map_overtime" not in off_back.signals
    run.ack(off_back, True, 252.03)

    t_cur = 252.0
    last_off = off_back
    for _ in range(90):
        t_cur += 2.5
        last_off = run.offer(frame, scene=sc, captured=t_cur, zone=zone, kind="combat", atlas=True, deaths=0, bound=bounds)
        if last_off is not None:
            run.ack(last_off, True, t_cur + 0.03)
    monkeypatch.setattr(run.policy, "choose", lambda *a: ring_idx)
    t_cur += 2.5
    off2 = run.offer(frame, scene=sc, captured=t_cur, zone=zone, kind="combat", atlas=True, deaths=0, bound=bounds)
    assert "map_overtime" in off2.signals
    run.ack(off2, True, t_cur + 0.03)
    monkeypatch.setattr(run.policy, "choose", lambda *a: 0)
    run.offer(frame, scene=Scene("hideout", inventory_closed=True), captured=t_cur + 1.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=bounds)
    assert run.last_rewards.get("overtime_return") == pytest.approx(0.3)
    assert "early_exit" not in run.last_rewards
    assert zone in Expedition(tmp_path / "run" / "score_rl").overtime_zones
    run.close()


def test_v11496_atlas_unread_close_penalized_and_activate_point_fallback(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from play_runtime.vision_score_scene import Reader, features, options

    frame = np.zeros((576, 960, 3), np.uint8)
    frame[90:440, 135:612] = 45
    bx, by = 400, 380
    frame[by - 8:by + 8, bx - 22:bx + 22] = (30, 110, 185)
    rd = Reader()
    monkeypatch.setattr(rd, "region", lambda *_a, **_k: [])
    obs = SimpleNamespace(
        inventory_open=False,
        atlas_nodes=(),
        atlas_node_selected=True,
        waystone_inserted=True,
        waystone_slot_point=(400 / 960.0, 290 / 576.0),
        activate_button_point=(bx / 960.0, by / 576.0),
        activate_button_enabled=True,
        unidentified_slots=(),
    )
    sc_atlas = rd.atlas(frame, obs, None)
    assert any(t.name == "activate" and t.point == (bx, by) for t in sc_atlas.targets)
    rd.close()

    run = ScoreRun(tmp_path, FakeEncoder(), "atlas-unread-close")
    hub = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    run.book.supplied = True

    class PosRewardNet:
        def predict(self, before, after, point, vec, zk):
            return 1.0, 0.1, np.zeros(4, np.float32)

    run.reward_net = PosRewardNet()
    hub_scene = Scene("hideout", (Target("device", (450, 220)),), inventory_closed=True)
    for label, sc in (
        ("empty_unread", Scene("atlas", (Target("unread", (398, 316)), Target("close", (600, 16))), signals=("atlas", "selected", "slot_empty"))),
        ("occ_unread", Scene("atlas", (Target("unread", (398, 316)), Target("close", (600, 16))), signals=("atlas", "selected", "occupied"))),
        ("loading_close", Scene("atlas", (Target("close", (600, 16)),), signals=("atlas", "selected"))),
    ):
        opts = options(sc, ())
        close_idx = next(i for i, o in enumerate(opts) if o.label == "close")
        x_s, a_s = features(frame, sc, opts, [0.] * 96, None)
        p_before = float(run.policy.probabilities(x_s, a_s)[close_idx])
        t0 = 10.0 + (0.0 if label == "empty_unread" else 10.0 if label == "occ_unread" else 20.0)
        monkeypatch.setattr(run.policy, "choose", lambda *a, idx=close_idx: idx)
        off = run.offer(frame, scene=sc, captured=t0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
        run.ack(off, True, t0 + 0.02)
        monkeypatch.setattr(run.policy, "choose", lambda *a: 0)
        run.offer(frame, scene=hub_scene, captured=t0 + 1.5, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
        assert run.last_rewards.get("setup_lost", 0.0) <= -2.25
        assert run.last_rewards.get("interface_waste", 0.0) <= -1.85
        assert run.last_rewards.get("reward_net", 0.0) <= 0.0
        assert float(run.policy.probabilities(x_s, a_s)[close_idx]) < p_before * 0.5

    sc_mismatch = Scene("atlas", (Target("unread", (398, 316)), Target("close", (600, 16))), signals=("atlas", "selected", "slot_empty", "bag_tier_mismatch"))
    m_opts = options(sc_mismatch, ())
    m_close = next(i for i, o in enumerate(m_opts) if o.label == "close")
    monkeypatch.setattr(run.policy, "choose", lambda *a: m_close)
    off_m = run.offer(frame, scene=sc_mismatch, captured=40.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    run.ack(off_m, True, 40.02)
    monkeypatch.setattr(run.policy, "choose", lambda *a: 0)
    run.offer(frame, scene=hub_scene, captured=41.5, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    assert run.last_rewards.get("setup_lost", 0.0) == 0.0

    sc_unread_occ = Scene("atlas", (Target("unread", (398, 316)), Target("close", (600, 16))), signals=("atlas", "selected", "occupied"))
    sc_act_occ = Scene("atlas", (Target("unread", (398, 316)), Target("activate", (400, 380)), Target("close", (600, 16))), signals=("atlas", "selected", "occupied"))
    w_opts = options(sc_unread_occ, ())
    w_idx = next(i for i, o in enumerate(w_opts) if o.kind == "wait")
    monkeypatch.setattr(run.policy, "choose", lambda *a: w_idx)
    off_w1 = run.offer(frame, scene=sc_unread_occ, captured=50.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    run.ack(off_w1, True, 50.02)
    off_w2 = run.offer(frame, scene=sc_unread_occ, captured=51.5, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    assert run.last_rewards.get("interface_waste", 0.0) <= -0.85
    run.ack(off_w2, True, 51.52)
    run.offer(frame, scene=sc_act_occ, captured=53.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    assert run.last_rewards.get("interface_waste", 0.0) == 0.0
    run.close()


def test_v11496_landmark_offset_wide_and_cyan_portal_device_and_safe_point_avoids_rings():
    from play_runtime.vision_score_scene import _TEXT, _safe_device_point, landmark_offset

    raw = np.zeros((1351, 2560, 3), np.uint8)
    cx, cy = 1280, round(0.485 * 1351)
    raw[cy - 2:cy + 3, cx - 3:cx + 3] = (0, 130, 213)
    glyph = _TEXT["device"]
    gh, gw = glyph.shape
    dx, dy = 120, 445
    px, py = cx + dx - gw // 2, cy + dy - gh // 2
    raw[py:py + gh, px:px + gw][glyph > 0] = (230, 230, 230)
    raw[cy + dy + 12:cy + dy + 32, cx + dx - 14:cx + dx + 14] = (220, 195, 60)
    found = landmark_offset(raw, "device")
    assert found is not None and abs(found[0] - dx) <= 3 and abs(found[1] - dy) <= 3

    safe_pt = _safe_device_point(361, 230, (), np.zeros((576, 960), bool), ring_pts=((361, 230),))
    assert safe_pt is not None and np.hypot(safe_pt[0] - 361, safe_pt[1] - 230) > 38.0


def test_v11496_stale_portal_device_field_entry_charges_repeat_map(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import options

    run = ScoreRun(tmp_path, FakeEncoder(), "stale-device-entry")
    hub = run.book.zone = run.book.private_hub = "HideoutShrine:1"
    run.book.kind = "hideout"
    run.book.seen.add("MapAugury:1897546073")
    run.book.unfinished = run.book.early_exited = "MapAugury:1897546073"
    frame = np.zeros((576, 960, 3), np.uint8)
    sc_hub = Scene("hideout", (Target("device", (742, 256)), Target("ring", (730, 250))), inventory_closed=True)
    opts = options(sc_hub, ())
    dev_idx = next(i for i, o in enumerate(opts) if o.label == "device")
    monkeypatch.setattr(run.policy, "choose", lambda *a: dev_idx)
    off = run.offer(frame, scene=sc_hub, captured=10.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
    assert "stale_portal" in off.signals and "early_exit_pending" in off.signals
    run.ack(off, True, 10.02)
    monkeypatch.setattr(run.policy, "choose", lambda *a: 0)
    run.offer(frame, scene=Scene("field", life=1.0), captured=11.0, zone="MapAugury:1897546073", kind="combat", atlas=True, deaths=0, bound=())
    assert run.last_rewards.get("repeat_map") == -2.75
    run.close()


def test_v11497_premature_stash_and_vendor_close_penalized_and_suppressed(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import options

    class FakeRewardNet:
        def predict(self, *args):
            return 0.85, 0.1, np.zeros(4, np.float32)

    frame = np.zeros((576, 960, 3), np.uint8)
    next_frame = frame.copy()
    next_frame[0, 0] = 7

    def run_close(scene, next_scene, monkeypatch_tag):
        run = ScoreRun(tmp_path / monkeypatch_tag, FakeEncoder(), monkeypatch_tag)
        run.reward_net = FakeRewardNet()
        hub = run.book.zone = run.book.private_hub = "HideoutShrine:1"
        run.book.kind = "hideout"
        opts = options(scene, ())
        close_idx = next(i for i, o in enumerate(opts) if o.label == "close")
        monkeypatch.setattr(run.policy, "choose", lambda *a: close_idx)
        off = run.offer(frame, scene=scene, captured=10.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
        run.ack(off, True, 10.02)
        monkeypatch.setattr(run.policy, "choose", lambda *a: 0)
        run.offer(next_frame, scene=next_scene, captured=10.8, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
        rewards = dict(run.last_rewards)
        resolved = run.resolved
        run.close()
        return rewards, resolved

    hideout = Scene("hideout", (Target("stash", (308, 278)),), inventory_closed=True)
    vdialog = Scene("vendor_dialog", (Target("supply_shop", (527, 504)),))

    r1, res1 = run_close(
        Scene("stash", (Target("close", (294, 35)), Target("unread", (31, 195))), signals=("personal", "bag_unmarked", "stock", "supply_stock_available")),
        hideout,
        "stash_unread",
    )
    assert r1.get("interface_waste", 0.) <= -1.85 and r1.get("reward_net") == 0.0 and res1 is None

    r2, res2 = run_close(
        Scene("stash", (Target("close", (294, 35)), Target("stone", (31, 195))), signals=("personal", "bag_unmarked", "stock", "supply_selected_tier_2")),
        hideout,
        "stash_stone",
    )
    assert r2.get("setup_lost", 0.) <= -2.25 and r2.get("interface_waste", 0.) <= -1.85 and r2.get("reward_net") == 0.0 and res2 is None

    r3, _ = run_close(
        Scene("stash", (Target("close", (294, 35)),), signals=("personal", "bag_unmarked", "supply_empty_t1", "supply_empty_tier")),
        hideout,
        "stash_empty",
    )
    assert "interface_waste" not in r3 and "setup_lost" not in r3 and r3.get("reward_net", 0.) > 0.

    r4, res4 = run_close(
        Scene("vendor", (Target("close", (475, 105)),), signals=("supply_shop_pending",)),
        vdialog,
        "vendor_pending",
    )
    assert r4.get("interface_waste", 0.) <= -1.85 and r4.get("reward_net") == 0.0 and res4 is None

    r5, res5 = run_close(
        Scene("vendor", (Target("close", (475, 105)), Target("buy_t1", (188, 189))), signals=()),
        vdialog,
        "vendor_buy",
    )
    assert r5.get("setup_lost", 0.) <= -2.25 and r5.get("interface_waste", 0.) <= -1.85 and r5.get("reward_net") == 0.0 and res5 is None

    r6, _ = run_close(
        Scene("vendor", (Target("close", (475, 105)),), signals=("supply_empty_t1", "supply_empty_tier")),
        vdialog,
        "vendor_empty",
    )
    assert "interface_waste" not in r6 and "setup_lost" not in r6 and r6.get("reward_net", 0.) > 0.

    r7, _ = run_close(
        Scene("stash", (Target("close", (294, 35)), Target("stone", (31, 195))), signals=("personal", "bag_unmarked", "stock")),
        Scene("stash", (Target("close", (294, 35)), Target("stone", (31, 195))), signals=("personal", "bag_unmarked", "stock")),
        "stash_still_open",
    )
    assert "setup_lost" not in r7 and "interface_waste" not in r7


def test_v11499_non_responsive_atlas_activate_penalized_and_suppresses_reward_net(tmp_path, monkeypatch):
    from play_runtime.vision_score_scene import features, options

    run = ScoreRun(tmp_path, FakeEncoder(), "non-responsive-activate")
    try:
        hub = run.book.zone = run.book.private_hub = "HideoutShrine:1"
        run.book.kind = "hideout"
        run.book.supplied = False
        frame = np.zeros((576, 960, 3), np.uint8)

        class PosRewardNet:
            def predict(self, before, after, point, vec, zk):
                return 1.2, 0.1, np.zeros(4, np.float32)

        run.reward_net = PosRewardNet()
        stuck_scene = Scene(
            "atlas",
            (Target("unread", (398, 315)), Target("activate", (415, 402)), Target("close", (600, 16))),
            signals=("atlas", "selected", "occupied"),
        )
        opts = options(stuck_scene, ())
        act_idx = next(i for i, o in enumerate(opts) if o.label == "activate")
        x_s, a_s = features(frame, stuck_scene, opts, [0.] * 96, None)
        p_before = float(run.policy.probabilities(x_s, a_s)[act_idx])

        monkeypatch.setattr(run.policy, "choose", lambda *a: act_idx)
        off = run.offer(frame, scene=stuck_scene, captured=10.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
        run.ack(off, True, 10.02)
        run.offer(frame, scene=stuck_scene, captured=12.4, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
        assert run.last_rewards.get("interface_waste", 0.0) <= -1.35
        assert run.last_rewards.get("reward_net") == 0.0
        assert run.resolved is None
        assert float(run.policy.probabilities(x_s, a_s)[act_idx]) < p_before * 0.7

        run.book.supplied = True
        inserted_scene = Scene(
            "atlas",
            (Target("unread", (398, 315)), Target("activate", (415, 402)), Target("close", (600, 16))),
            signals=("atlas", "selected", "occupied", "inserted", "slot_tier_1"),
        )
        hideout_scene = Scene("hideout", (Target("ring", (490, 220)),), inventory_closed=True)
        off2 = run.offer(frame, scene=inserted_scene, captured=20.0, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
        run.ack(off2, True, 20.02)
        run.offer(frame, scene=inserted_scene, captured=20.9, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
        assert "interface_waste" not in run.last_rewards
        monkeypatch.setattr(run.policy, "choose", lambda *a: 0)
        run.offer(frame, scene=hideout_scene, captured=21.5, zone=hub, kind="hideout", atlas=False, deaths=0, bound=())
        assert "interface_waste" not in run.last_rewards
    finally:
        run.close()



