import numpy as np
import pytest


@pytest.mark.parametrize("label,panel",[("device","atlas"),("waypoint","waypoint"),("stash","stash")])
def test_ending_stall_is_not_punished_and_same_failed_trip_has_a_measured_cost(tmp_path,label,panel):
    from types import SimpleNamespace
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import Scene,Option
    run=ScoreRun(tmp_path)
    run.policy.choice_head=SimpleNamespace(version=2)
    old=SimpleNamespace(zone="zone",screen=panel,signals=(),action=Option("wait"),observed_target=None,
                        captured=10.,transfer_points=())
    try:
        for i in range(6):
            old.captured=10.+i
            run._panel_result(old,Scene(panel),"zone",old.captured+1.,1.,False)
        old.captured=16.
        assert run._panel_result(old,Scene("hideout",inventory_closed=True),"zone",17.,-.5,False)[0]==-.5
        old.screen="hideout"
        old.observed_target=(label,185,165)
        old.captured=17.
        loss=run._panel_result(old,Scene(panel),"zone",17.75,0.,False)[0]
        assert loss==pytest.approx(-.75)
        run.book.cycles+=1
        assert run._panel_result(old,Scene(panel),"zone",17.75,1.2,False)[0]==1.2
    finally:
        run.policy.choice_head=None
        run.close()


@pytest.mark.parametrize("pending,elapsed,expected",[(True,1.,True),(False,1.,True),(False,8.,False)])
def test_confirmed_death_corrects_only_the_last_recent_executed_input(tmp_path,pending,elapsed,expected):
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import Scene
    from play_runtime.vision_expedition import DEATH_PENALTY
    from types import SimpleNamespace
    run=ScoreRun(tmp_path)
    run.reward_net=SimpleNamespace(predict=lambda *args:(2.,.1,np.zeros(64,np.float32)))
    run._maybe_hot_reload_reward_net=lambda:None
    run._queue_audit=lambda *args:None
    run.policy.choose=lambda s,m:int(len(m)>1)
    f=np.full((576,960,3),60,np.uint8)
    def step(t,life,ack):
        scene=Scene("field" if life else "death",life=life,inventory_closed=True,signals=("life_confirmed",))
        proposal=run.offer(f,captured=t,zone="MapTrial:1",kind="field",deaths=int(life==0),scene=scene,bound=("move_up",))
        if life:
            assert proposal.offered>1 and proposal.action.keys==("move_up",)
        run.ack(proposal,ack,t+.01)
    try:
        step(1.,1.,True)
        step(2.,.5,pending)
        assert run.policy.replay[-1][2]<=-1.
        step(2.+elapsed,0.,False)
        assert len(run.policy.replay)==1+int(pending)
        last=run.policy.replay[-1]
        assert (last[2]<=DEATH_PENALTY) is expected
        assert (not len(last[4])) is expected
        if expected:
            assert run.totals["reward_net"]<=DEATH_PENALTY
    finally:
        run.close()


def test_field_repeated_scenery_is_not_exploration_and_combat_breaks_repetition(tmp_path,monkeypatch):
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import Scene
    from play_runtime import vision_io_core
    from types import SimpleNamespace
    run=ScoreRun(tmp_path)
    run.reward_net=SimpleNamespace(predict=lambda *args:(1.,.1,np.zeros(64,np.float32)))
    run._maybe_hot_reload_reward_net=lambda:None
    run._queue_audit=lambda *args:None
    run.policy.choose=lambda s,m:1
    a,b=np.random.default_rng(34).integers(35,210,(2,576,960,3),np.uint8)
    monkeypatch.setattr(vision_io_core,"estimate_background_shift_vec",lambda x,y:(55.,0.,55.))
    def walk(t,image,bars=()):
        view=Scene("field",life=1.,signals=("life_confirmed",),inventory_closed=True,bars=bars)
        step=run.offer(image,captured=t,zone="MapTrial:1",kind="field",bound=("move_up",),scene=view)
        run.ack(step,True,t+.01)
        return run.last_rewards.get("reward_net",0.)
    try:
        walk(1.,a)
        walk(2.,b)
        assert walk(3.,a)<=0.
        assert walk(4.,b)<0.
        assert walk(5.,a,((400,200,50),))>=0.
    finally:
        run.close()


def test_incident_rewards_only_confirmed_recovery_and_time_in_actionable_panel(tmp_path):
    from types import SimpleNamespace
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import Scene,Option,Target
    run=ScoreRun(tmp_path)
    prior=SimpleNamespace(screen="death",life=0.,action=Option("wait"),offered=2,
                          captured=1.,signals=(),zone="MapX:1",transfer_points=(),observed_target=None)
    dead=Scene("death",targets=(Target("revive",(424,315)),))
    alive=Scene("field",life=1.,signals=("life_confirmed",),inventory_closed=True)
    try:
        for t in (2.,3.,4.,5.):
            score,reason=run._panel_result(prior,dead,prior.zone,t,1.5,False)
            prior.captured=t
        assert score<0. and reason=="stalled"
        assert run._panel_result(prior,alive,prior.zone,6.,-.2,False)[0]<=0.
        prior.action=Option("click",label="revive",point=(424,315))
        prior.observed_target=("revive",424,315)
        assert run._panel_result(prior,Scene("field"),prior.zone,6.,3.,False)[0]<=0.
        assert 0.<run._panel_result(prior,alive,prior.zone,6.,-.2,False)[0]<=1.
    finally:
        run.close()


def test_revival_waits_for_live_screen_across_loading_without_input_or_early_score(tmp_path):
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import Scene,Target
    from types import SimpleNamespace
    run=ScoreRun(tmp_path)
    run.reward_net=SimpleNamespace(predict=lambda *args:(-1.,.1,np.zeros(64,np.float32)))
    run._maybe_hot_reload_reward_net=lambda:None
    run._queue_audit=lambda *args:None
    run.policy.choose=lambda s,m:1 if len(m)>1 else 0
    run.book.private_hub="HideoutA:1"
    frame=np.zeros((576,960,3),np.uint8)
    def observe(t,scene,area="MapTrial:1"):
        return run.offer(frame,captured=t,zone=area,kind="field" if area.startswith("Map") else "hideout",
                         bound={"mouse_right":"Ice_Shot"},scene=scene)
    try:
        start=observe(1.,Scene("death",targets=(Target("revive",(442,433)),)))
        assert start.action.label=="revive"
        run.ack(start,True,1.02)
        assert observe(1.01,Scene("field",life=1.,signals=("life_confirmed",),inventory_closed=True)) is None
        assert run._revive_zone=="MapTrial:1" and run.policy.updates==0
        assert observe(1.9,Scene("field",life=0.,inventory_closed=True,bars=((450,204,30),))) is None
        assert run.pending is None
        assert observe(1.93,Scene("death"),"MapOther:1") is None
        assert observe(1.99,Scene("field",life=1.,signals=("life_confirmed",),inventory_closed=True),"MapOther:1") is None
        assert run._revive_zone=="MapTrial:1"
        assert observe(2.1,Scene("hideout",inventory_closed=True,life=1.,signals=("life_confirmed",))) is None
        assert observe(2.3,Scene("unknown"),"HideoutA:1") is None
        assert observe(3.1,Scene("field",inventory_closed=True,life=1.,signals=("life_confirmed",)),"HideoutA:1") is None
        assert run.policy.updates==0
        assert observe(4.1,Scene("hideout",life=1.,signals=("life_confirmed",),inventory_closed=True),"HideoutA:1")
        assert run.policy.updates==1 and run.totals["reward_net"]==1.
        assert run.book.cycles==0 and not run.book.returned
    finally:
        run.close()


@pytest.mark.parametrize("interrupted",[True,False])
def test_after_accepted_revive_timeout_zero_life_cannot_offer_a_world_command(tmp_path,interrupted):
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import Scene,Target
    run=ScoreRun(tmp_path)
    run.policy.choose=lambda s,m:1 if len(m)>1 else 0
    image=np.full((576,960,3),51,np.uint8)
    def view(t,scene):
        return run.offer(image,captured=t,zone="MapTrial:1",kind="field",
                         bound={"mouse_right":"Ice_Shot"},scene=scene)
    try:
        action=view(1.,Scene("death",targets=(Target("revive",(442,433)),)))
        run.ack(action,True,1.1)
        if interrupted:
            run.interrupt()
            assert view(1.05,Scene("field",inventory_closed=True,life=1.,signals=("life_confirmed",))) is None
        unready=Scene("field",inventory_closed=True,bars=((510,150,63),))
        assert view(12.,unready) is None
        assert view(11.,Scene("field",inventory_closed=True,life=1.,signals=("life_confirmed",))) is None
        stale=view(13.,unready)
        assert stale is None or stale.action.kind=="wait"
        assert view(14.,Scene("field",inventory_closed=True,life=.8,bars=unready.bars)) is None
        assert view(15.,Scene("field",inventory_closed=True,life=.8,signals=("life_confirmed",)))
        assert run.policy.updates==0
    finally:
        run.close()


@pytest.mark.parametrize("zone,new_deaths",[("",0),("MapTrial:1",1)])
def test_revival_ambiguous_location_or_contradictory_death_never_grants_control(tmp_path,zone,new_deaths):
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import Scene,Target
    run=ScoreRun(tmp_path)
    run.policy.choose=lambda s,m:1 if len(m)>1 else 0
    f=np.zeros((576,960,3),np.uint8)
    try:
        pending=run.offer(f,captured=1.,zone=zone,kind="field",
                          scene=Scene("death",targets=(Target("revive",(442,433)),)))
        run.ack(pending,True,1.01)
        alive=Scene("field",inventory_closed=True,life=1.,signals=("life_confirmed",))
        assert run.offer(f,captured=2.,zone=zone,kind="field",deaths=new_deaths,scene=alive) is None
        assert run.policy.updates==0 and run._revive_zone is not None
        if not zone:
            assert run.offer(f,captured=3.,zone="MapTrial:1",kind="field",scene=alive)
    finally:
        run.close()


def test_a_tier_click_alone_never_records_a_delivery_or_changes_the_goal(tmp_path,monkeypatch):
    from play_runtime import vision_score_scene as sc
    from play_runtime.vision_score_run import ScoreRun
    run=ScoreRun(tmp_path)
    run._maybe_hot_reload_reward_net=lambda:None
    run._queue_audit=lambda *args:None
    monkeypatch.setattr(sc,"personal_stash_visible",lambda f:True)
    image=np.full((576,960,3),38,np.uint8)
    point=(108,97)
    run.book.private_hub="HideoutA:1"
    run.book.desired_tier=1
    run.policy.choose=lambda s,m:1
    def show(t,signals):
        view=sc.Scene("stash",targets=(sc.Target("tab",point),sc.Target("unread",(65,205))),
                      signals=signals,frame=image,tier_tabs=((point,3),))
        return run.offer(image,captured=t,zone=run.book.private_hub,kind="hideout",scene=view)
    try:
        first=show(1.,("personal","bag_unmarked"))
        assert first.action.label=="tab"
        run.ack(first,False,1.1)
        attempt=show(2.,("personal","bag_unmarked","stock"))
        assert run.book.desired_tier==1
        run.ack(attempt,True,2.1)
        assert run.book.desired_tier==1
        assert show(3.,("personal","bag_unmarked","stock")) is None
        assert run.book.desired_tier==3 and not run.book.supplied and not run.book.slot_tier
    finally:
        run.close()


@pytest.mark.parametrize("ack_time",[1.02,1.2])
@pytest.mark.parametrize("lazy,kind",[(True,"field"),(False,"field"),(True,"other")])
def test_visible_death_during_hold_latches_even_before_the_zone_log(tmp_path,lazy,kind,ack_time):
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import Scene,Target
    run=ScoreRun(tmp_path)
    run.policy.choose=lambda s,m:1 if len(m)>1 else 0
    f=np.full((576,960,3),44,np.uint8)
    def view(t,scene):
        return run.offer(f,captured=t,zone="MapA:1",kind=kind,bound=("move_left",),
                         scene=(lambda:scene) if lazy else scene)
    try:
        action=view(1.,Scene("field",life=1.,signals=("life_confirmed",),inventory_closed=True))
        run.ack(action,True,ack_time)
        assert view(1.1,Scene("death",targets=(Target("revive",(453,422)),))) is None
        assert run.pending is None and run._revive_zone=="MapA:1"
        assert view(2.,Scene("field",life=.8,inventory_closed=True)) is None
    finally:
        run.close()


def test_death_logged_in_loading_needs_a_confirmed_live_frame(tmp_path):
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import Scene
    run=ScoreRun(tmp_path)
    f=np.zeros((576,960,3),np.uint8)
    try:
        run.offer(f,captured=1.,zone="MapA:1",kind="field",deaths=1,scene=Scene("unknown"))
        field=Scene("field",life=.9,inventory_closed=True)
        assert run.offer(f,captured=2.,zone="MapA:1",kind="field",scene=field) is None
    finally:
        run.close()


@pytest.mark.parametrize("stale",[True,False])
@pytest.mark.parametrize("incoming",["field","other"])
@pytest.mark.parametrize("prior,kind,screen",[("HideoutShrine:1","hideout","hideout"),("MapA:8","field","field")])
def test_first_field_death_is_not_bound_to_the_previous_area(tmp_path,stale,incoming,prior,kind,screen):
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import Scene
    run=ScoreRun(tmp_path)
    try:
        f=np.zeros((576,960,3),np.uint8)
        first=run.offer(f,captured=1.,zone=prior,kind=kind,scene=Scene(screen))
        run.ack(first,True,1.1)
        run.offer(f,captured=1.05 if stale else 2.,zone="MapTrial:1",kind=incoming,deaths=1,scene=Scene("death"))
        live=Scene("field",life=1.,signals=("life_confirmed",),inventory_closed=True)
        assert run.offer(f,captured=4.,zone="MapTrial:1",kind="field",scene=live) is not None
    finally:
        run.close()


def test_interruption_retains_time_floor_and_unresolved_death_area(tmp_path):
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import Scene,Target
    run=ScoreRun(tmp_path)
    run.policy.choose=lambda s,m:1 if len(m)>1 else 0
    f=np.zeros((576,960,3),np.uint8)
    def observe(t,area,view,deaths=0):
        return run.offer(f,captured=t,zone=area,kind="field",scene=view,deaths=deaths)
    try:
        field=Scene("field",life=1.,signals=("life_confirmed",),inventory_closed=True)
        dead=Scene("death",targets=(Target("revive",(453,422)),))
        run.ack(observe(1.,"MapA:1",field),True,1.2)
        run.interrupt()
        assert observe(1.1,"MapA:1",dead) is None
        assert run._revive_zone=="MapA:1"
        run.ack(observe(1.5,"MapA:1",dead),True,1.6)
        assert observe(3.,"MapB:2",field,1) is None
        assert run._revive_zone=="MapA:1"
        assert observe(4.,"MapB:2",field) is None
        assert observe(5.,"MapA:1",field)
    finally:
        run.close()


def test_game_death_event_survives_an_out_of_order_observation(tmp_path):
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import Scene
    run=ScoreRun(tmp_path)
    try:
        f=np.zeros((576,960,3),np.uint8)
        unready=Scene("field",life=.8,inventory_closed=True)
        step=run.offer(f,captured=1.,zone="MapTrial:1",kind="field",scene=unready)
        run.ack(step,True,1.1)
        assert run.offer(f,captured=1.05,zone="MapTrial:1",kind="field",scene=unready,deaths=1) is None
        assert run.offer(f,captured=1.05,zone="MapTrial:1",kind="field",scene=unready,deaths=1) is None
        assert run.deaths==1
        assert run.offer(f,captured=1.3,zone="MapTrial:1",kind="field",scene=unready) is None
        assert run._revive_zone=="MapTrial:1" and run.policy.updates==0
    finally:
        run.close()


def test_new_hub_cannot_attest_itself_during_revival(tmp_path):
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import Scene,Target
    run=ScoreRun(tmp_path)
    run.policy.choose=lambda s,m:1 if len(m)>1 else 0
    f=np.zeros((576,960,3),np.uint8)
    try:
        step=run.offer(f,captured=1.,zone="MapA:1",kind="field",
                       scene=Scene("death",targets=(Target("revive",(430,421)),)))
        run.ack(step,True,1.02)
        active=Scene("hideout",life=1.,signals=("life_confirmed",),inventory_closed=True)
        for t in (2.,3.,11.,13.):
            assert run.offer(f,captured=t,zone="HideoutNew:1",kind="hideout",scene=active) is None
        assert run.policy.updates==0
    finally:
        run.close()


def test_declined_revival_still_requires_live_evidence(tmp_path):
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import Scene,Target
    run=ScoreRun(tmp_path)
    run.policy.choose=lambda s,m:1 if len(m)>1 else 0
    image=np.zeros((576,960,3),np.uint8)
    def view(t,scene):
        return run.offer(image,captured=t,zone="MapTrial:1",kind="field",scene=scene,bound=("move_left",))
    try:
        offered=view(1.,Scene("death",targets=(Target("revive",(442,433)),)))
        run.ack(offered,False,1.1)
        assert view(2.,Scene("field",inventory_closed=True,life=.8)) is None
        assert view(3.,Scene("field",life=.8,signals=("life_confirmed",),inventory_closed=True))
    finally:
        run.close()


def test_unconfirmed_motion_is_not_a_reward_and_revisits_cost_time(tmp_path,monkeypatch):
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import Scene
    from play_runtime import vision_io_core
    from types import SimpleNamespace
    run=ScoreRun(tmp_path)
    run.reward_net=SimpleNamespace(predict=lambda *args:(2.5,.1,np.zeros(64,np.float32)))
    run._maybe_hot_reload_reward_net=lambda:None
    run._queue_audit=lambda *args:None
    run.policy.choose=lambda s,m:1
    rng=np.random.default_rng(56)
    frames=rng.integers(30,180,size=(2,576,960,3),dtype=np.uint8)
    monkeypatch.setattr(vision_io_core,"estimate_background_shift_vec",lambda a,b:(77.,0.,77.))
    def walk(t,image):
        view=Scene("hideout",inventory_closed=True)
        step=run.offer(image,captured=t,zone="HideoutA:1",kind="hideout",bound=("move_left",),scene=view)
        assert step.action.kind=="play"
        run.ack(step,True,t+.01)
        return run.last_rewards.get("reward_net",0.)
    try:
        walk(1.,frames[0])
        assert walk(2.,frames[1])<=0.
        assert walk(3.,frames[0])<0.
        assert walk(4.,frames[0])<0.
    finally:
        run.close()


@pytest.mark.parametrize("end",["channel_elapsed","choice_no_longer_available"])
@pytest.mark.parametrize("changed,expired,death",[(False,False,False),(True,False,False),(False,True,False),(False,False,True)])
def test_ended_hold_preserves_executed_result_only_for_same_fresh_field(tmp_path,end,changed,expired,death):
    from types import SimpleNamespace
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import Scene,guided_options
    from play_runtime.vision_expedition import DEATH_PENALTY
    run=ScoreRun(tmp_path)
    run.reward_net=SimpleNamespace(predict=lambda *args:(.6,.1,np.zeros(64,np.float32)))
    run._maybe_hot_reload_reward_net=lambda:None
    run._queue_audit=lambda *args:None
    f=np.full((576,960,3),60,np.uint8)
    channel=end=="channel_elapsed"
    key,skill=("skill_6","Snipe") if channel else ("mouse_right","Ice_Shot")
    bound={"move_up":"w",key:skill}
    live=Scene("field",life=1.,inventory_closed=True,bars=((478,201,60),),signals=("life_confirmed",))
    choices=guided_options(live,bound)
    idx=next(i for i,o in enumerate(choices) if o.keys==("move_up",key) and o.duration>1.)
    run.policy.choose=lambda s,m:idx
    try:
        pick=run.offer(f,scene=live,zone="MapA:1",kind="field",captured=1.,bound=bound)
        run.ack(pick,True,1.3)
        run.hold_failed(2.72 if channel else 1.5,"MapA:1",end)
        assert run.pending is None and not run.policy.replay
        run.policy.choose=lambda s,m:0
        run.offer(f,scene=Scene("death") if death else live,zone="MapA:2" if changed else "MapA:1",
                  kind="field",captured=5. if expired else (2.93 if channel else 1.8),bound=bound,deaths=int(death))
        assert run.pending is None
        if changed or expired:
            assert not run.policy.replay
        else:
            assert len(run.policy.replay)==1
            assert run.policy.replay[0][2]==pytest.approx(DEATH_PENALTY if death else .6)
    finally:
        run.close()


def test_map_coverage_only_rewards_registered_new_ground():
    from play_runtime.vision_survey import MapCoverage
    survey=MapCoverage()
    rng=np.random.default_rng(519)
    view=(rng.random((218,320))>.97).astype(np.uint8)
    def pose(dx,dy=0):
        return np.roll(view,(dy,dx),axis=(0,1))
    a,b,c=pose(0),pose(11),pose(17,9)
    assert survey.measure("A",a,a.copy())==0
    assert survey.measure("A",a,pose(2))==0 and not survey.maps
    assert survey.measure("A",a,b)>0
    assert survey.measure("A",b,c)>0
    assert survey.measure("A",c,b)==0
    assert survey.measure("A",b,a)==0
    assert survey.measure("A",a,c)==0
    assert survey.measure("A",c,pose(18,9))==0
    assert survey.measure("B",a,b)>0
    assert survey.measure("A",a,b)==0
    assert survey.measure("A",b,np.zeros_like(b)) is None
    assert survey.measure("A",b,pose(12,92)) is None
    assert survey.measure("A",b,(rng.random(b.shape)>.95).astype(np.uint8)) is None
    assert survey.measure("A",b,None) is None


def test_coverage_distinguishes_a_first_return_from_an_actual_oscillation():
    from play_runtime.vision_survey import MapCoverage
    survey=MapCoverage()
    a=(np.random.default_rng(16).random((218,320))>.97).astype(np.uint8)
    b=np.roll(a,10,axis=1)
    assert survey.measure("A",a,b)>0
    assert survey.measure("A",b,a)==0 and not survey.oscillation
    assert survey.measure("A",a,b)==0 and survey.oscillation
    assert survey.measure("A",None,a) is None and not survey.oscillation
    assert survey.measure("A",b,a)==0 and not survey.oscillation


def test_real_displacement_changes_credit_not_the_offered_directions(tmp_path,monkeypatch):
    from play_runtime import vision_score_run as sr
    from play_runtime.vision_score_scene import Scene
    from types import SimpleNamespace
    run=sr.ScoreRun(tmp_path)
    run.reward_net=SimpleNamespace(predict=lambda *args:(-1.,.1,np.zeros(64,np.float32)))
    run._maybe_hot_reload_reward_net=lambda:None
    run._queue_audit=lambda *args:None
    run.policy.choose=lambda x,m:1
    f=np.full((576,960,3),50,np.uint8)
    m=(np.random.default_rng(100).random((218,320))>.97).astype(np.uint8)
    zone="MapA:1"
    view=Scene("field",life=1.,inventory_closed=True,signals=("life_confirmed","tab_map_visible"))
    def step(t,dx,ok=True):
        monkeypatch.setattr(sr,"coverage_view",lambda raw:np.roll(m,dx,axis=1))
        proposal=run.offer(f,captured=t,zone=zone,kind="field",bound=("move_left","move_right"),scene=view,atlas=True)
        run.ack(proposal,ok,t+.01)
        return proposal
    try:
        a=step(1.,0)
        b=step(3.,10)
        assert a.offered==b.offered
        assert run.last_rewards["reward_net"]>0 and zone in run.book.explored_maps
        assert run._travel_result=="new_position" and run._travel_cost==0.
        assert run.policy.replay[-1][2]>0
        run.reward_net.predict=lambda *args:(3.,.1,np.zeros(64,np.float32))
        from play_runtime import vision_io_core
        monkeypatch.setattr(vision_io_core,"estimate_background_shift_vec",lambda *args:(30.,20.,36.))
        monkeypatch.setattr(run,"_walk_repeated",lambda *args:False)
        step(5.,0,False)
        assert run.last_rewards["reward_net"]==pytest.approx(-min(b.action.duration,1.99))
        assert run._travel_result=="revisit"
        assert run._revisiting
        assert run.policy.replay[-1][2]==pytest.approx(run.last_rewards["reward_net"])
        total=run.totals.copy()
        step(7.,35,False)
        assert run.totals==total
        run.reward_net.predict=lambda *args:(-2.,.1,np.zeros(64,np.float32))
        still=step(9.,0)
        step(11.,0,False)
        assert not run._revisiting
        assert run.last_rewards["reward_net"]==pytest.approx(-still.action.duration)
        assert run._travel_result=="stationary"
    finally:
        run.close()


def test_coverage_survives_restart_for_same_instance_without_crediting_old_steps(tmp_path):
    from play_runtime.vision_survey import MapCoverage
    zone="MapTrial:24"
    a=(np.random.default_rng(405).random((219,320))>.97).astype(np.uint8)
    b=np.roll(a,10,axis=1)
    start=MapCoverage(tmp_path)
    assert start.measure(zone,a,b)>0
    start.save()
    later=MapCoverage(tmp_path)
    assert later.measure(zone,a,b)==0
    assert later.measure(zone,b,a)==0
    assert not later.oscillation
    assert later.measure("MapTrial:25",a,b)>0
    assert later.measure(zone,b,np.roll(b,11,axis=1))>0
    assert len(list(tmp_path.rglob("*.npz")))==1


def test_detour_needs_a_persistent_wall_across_the_shortcut_not_the_walked_legs():
    from play_runtime.vision_survey import MapCoverage
    a=np.zeros((219,320),np.uint8)
    prev=(64,0)
    step=(0,-64)
    def seen():
        b=np.roll(a,-16,axis=0)
        return MapCoverage.detour(a,b,prev,step)
    assert not seen()
    a[108:117,167:170]=1
    assert seen()
    assert not MapCoverage.detour(a,np.zeros_like(a),prev,step)
    assert not MapCoverage.detour(a,a,prev,(-64,0))
    a[102:107,167:170]=1
    assert not seen()


def test_field_memory_requires_matching_policy_and_action_result(tmp_path):
    from play_runtime.vision_policy_evidence import TravelMemory
    from play_runtime.vision_decision_journal import DecisionJournal
    from play_runtime.vision_score_scene import Option,encode_visual_state,pure_features
    journal=DecisionJournal(tmp_path/"decisions.jsonl")
    f=np.full((576,960,3),58,np.uint8)
    x=encode_visual_state(f,zone_kind="field")
    a=pure_features(f,[Option("play",("move_up",))])[0]
    zone="MapTrial:2"
    version="a"*64
    def open_memory(model=version):
        return TravelMemory(tmp_path,model,journal)
    learn=open_memory()
    base=dict(session="s",instance=zone,screen="field",source="score_policy",
              selection_mode="observed_choices",captured=100.,action="move_up",ack=True,reason="")
    base["duration"]=.58
    base["travel_estimate"]={"origin":[-60,20]}
    result=dict(base,event="result",travel_result="revisit",scores={"reward_net":-.58},deaths_delta=0,
                map_displacement=[4,16])
    learn.append(result,x,a)
    learn.save()
    assert not open_memory().recall(zone)
    journal.append(dict(base,event="decision"))
    journal.append(result)
    stored=open_memory().recall(zone)
    from play_runtime.vision_spatial import TravelCritic
    critic=TravelCritic()
    open_memory().restore_motion(zone,critic)
    assert critic.samples==1
    assert critic.transitions[0].origin==(-60,20)
    open_memory().restore_motion("MapTrial:3",critic)
    assert not critic.samples and not critic.transitions
    assert len(stored)==1 and stored[0][3]==pytest.approx(-.58)
    np.testing.assert_array_equal(stored[0][1],a)
    assert not open_memory("b"*64).recall(zone)
    assert not open_memory().recall("MapTrial:3")
    journal.append(dict(base,event="correction",scores={"reward_net":-12.}))
    assert not open_memory().recall(zone)
    open_memory().restore_motion(zone,critic)
    assert not critic.samples
    result=dict(base,captured=110.,event="result",travel_result="new_position",
                scores={"reward_net":.1},deaths_delta=0)
    learn.append(result,x,a)
    journal.append(dict(base,captured=110.,event="decision"))
    journal.append(dict(result,scores={"reward_net":.7}))
    learn.save()
    assert not open_memory().recall(zone)


def test_frontier_progress_requires_registered_thin_edges_and_a_new_distance_record():
    from play_runtime.vision_survey import frontier_gain
    walls=np.zeros((219,320),np.uint8)
    fog=np.zeros_like(walls)
    fog[93:116,226:229]=1
    walls[90,207:240]=walls[118,207:240]=1
    after=np.roll(fog,-10,axis=1)
    aligned=np.roll(walls,-10,axis=1)
    def check(later,seen,first=walls,second=aligned):
        return frontier_gain(first,fog,second,later,(0,0),(-40,0),seen)
    assert check(after,{(0,0)})==pytest.approx(1.)
    assert check(after,{(0,0),(-52,0)})==0
    assert check(fog,{(0,0)})==0
    assert check(np.zeros_like(fog),{(0,0)})==0
    assert check(after,{(0,0)},np.zeros_like(walls))==0
    assert check(after,{(0,0)},walls,np.zeros_like(walls))==0
    fog[93:116,207:230]=1
    assert check(np.roll(fog,-10,axis=1),{(0,0)})==0


def test_frontier_is_credited_once_only_when_both_views_match():
    from play_runtime.vision_survey import MapCoverage
    rng=np.random.default_rng(101)
    wall=(rng.random((219,320))>.97).astype(np.uint8)
    wall[90,207:240]=wall[118,207:240]=1
    fog=np.zeros_like(wall)
    fog[93:116,226:229]=1
    before=wall,fog
    after=tuple(np.roll(q,-10,axis=1) for q in before)
    meter=MapCoverage()
    assert meter.measure("area",before,after)>0 and meter.frontier>0.
    assert meter.measure("area",after,before)==0 and meter.frontier==0
    assert meter.measure("area",before,after)==0 and meter.frontier==0
    other=MapCoverage()
    assert other.measure("area",before,(after[0],fog))>0 and other.frontier==0


def test_current_target_is_rejudged_before_any_pointer_input(tmp_path,monkeypatch):
    from play_runtime import vision_score_run as sr
    from play_runtime.vision_score_scene import Scene,guided_options
    run=sr.ScoreRun(tmp_path)
    sprite=np.random.default_rng(418).integers(25,207,(24,23,3),dtype=np.uint8)
    controls={"move_left":"w","mouse_right":"Ice_Shot"}
    def scene(x):
        frame=np.full((576,960,3),60,np.uint8)
        frame[210:234,x-11:x+12]=sprite
        return Scene("field",bars=((x,198,57),),inventory_closed=True,life=1.,
                     signals=("life_confirmed",),frame=frame)
    a,b=scene(520),scene(545)
    def select(x,vectors,**kwargs):
        items=np.flatnonzero((vectors[:,10]>.5)&(vectors[:,14]<.5))
        run.policy.chosen_probability=1.
        return items[0]
    monkeypatch.setattr(run.policy,"choose",select)
    try:
        initial=run.offer(a.frame,zone="MapTest:3",kind="field",bound=controls,captured=1.,scene=a)
        assert initial.action.point==(520,222)
        assert run.rejudge(initial,b,controls,1.5,"MapTest:3",None) is None
        assert run.rejudge(initial,b,controls,1.1,"MapTest:4",None) is None
        assert run.rejudge(initial,b,{**controls,"mouse_right":"Snipe"},1.1,"MapTest:3",None) is None
        from dataclasses import replace
        assert run.rejudge(initial,replace(b,bars=b.bars*2),controls,1.1,"MapTest:3",None) is None
        assert run.rejudge(initial,replace(b,inventory_closed=False),controls,1.1,"MapTest:3",None) is None
        assert not sr._matching_body(a.frame,np.zeros_like(a.frame),a.bars[0],b.bars[0])
        assert not sr._matching_body(a.frame,a.frame,a.bars[0],(525,198,57))
        duplicates=b.frame.copy()
        duplicates[210:234,509:532]=sprite
        assert not sr._matching_body(a.frame,duplicates,a.bars[0],b.bars[0])
        assert not sr._matching_body(duplicates,b.frame,a.bars[0],b.bars[0])
        from types import SimpleNamespace
        draw,clock=run._aim_draw,sr.time
        monkeypatch.setattr(sr,"time",SimpleNamespace(monotonic=lambda:1.52))
        assert run.rejudge(initial,b,controls,1.16,"MapTest:3",None) is None
        assert run.proposal is initial
        run._aim_draw=draw
        elapsed=iter((1.19,1.36))
        monkeypatch.setattr(sr,"time",SimpleNamespace(monotonic=lambda:next(elapsed)))
        assert run.rejudge(initial,b,controls,1.16,"MapTest:3",None) is None
        assert run.proposal is initial
        run._aim_draw=draw
        monkeypatch.setattr(sr,"time",SimpleNamespace(monotonic=lambda:1.20))
        new=run.rejudge(initial,b,controls,1.16,"MapTest:3",None)
        monkeypatch.setattr(sr,"time",clock)
        assert new is run.proposal and new.action.point==(545,222)
        assert new.action in guided_options(b,controls)
        assert new.action.keys==initial.action.keys and new.captured==1.16
        assert run.same_selection(new,b)
        assert not run.same_selection(new,replace(b,frame=np.zeros_like(b.frame)))
        assert not run.same_selection(new,replace(b,bars=b.bars*2))
        assert new.bars==b.bars and new.vector[21]!=initial.vector[21]
        assert run.policy.updates==0 and run.pending is None
        run.ack(new,True,1.21)
        assert run.same_selection(new,b)
        assert not run.same_selection(new,replace(b,frame=np.flip(b.frame,axis=0)))
        assert run.rejudge(new,a,controls,1.24,"MapTest:3",None) is None
    finally:
        run.close()


def test_learned_displacement_and_actual_rewards_determine_the_relative_motion_values():
    from play_runtime.vision_spatial import TravelCritic
    from play_runtime.vision_score_scene import Option
    from play_runtime.vision_survey import MapCoverage
    import cv2
    zone="Map:1"
    wall=np.zeros((219,320),np.uint8)
    rng=np.random.default_rng(38)
    for i in range(25):
        x,y=rng.integers(20,260),rng.integers(12,68)
        cv2.line(wall,(x,y),(x+15,y+7),1)
    options=[Option('wait'),Option('play',('move_left',)),Option('play',('move_right',)),
             Option('play',('move_up',)),Option('play',('move_down',)),
             Option('play',('move_up','skill_1'),point=(380,270))]
    area=MapCoverage()
    visits={(x,y)for x in range(-64,1,8) for y in range(-64,65,8)}
    area.maps[zone]=([(wall,(0,0))],visits)
    frame=(wall,np.zeros_like(wall))
    mem=TravelCritic()
    assert mem.evaluate(area,zone,frame,options) is None
    def teach(reversed_controls=1,distinct=1.):
        model=TravelCritic()
        for i in range(12):
            for action,step in zip(options[1:5],[(28,0),(-28,0),(0,28),(0,-28)]):
                model.record(zone,action,tuple(n*reversed_controls for n in step),
                             "new_position" if i%2 else "revisit",distinct if i%2 else -distinct)
        return model
    first=teach()
    assert first.evaluate(area,"other",frame,options) is None
    assert first.evaluate(area,zone,(np.zeros_like(wall),wall),options) is None
    plan=first.evaluate(area,zone,frame,options)
    assert list(plan.indices)==[1,2,3,4]
    assert plan.values[0]>plan.values[1]
    reflected=teach(-1).evaluate(area,zone,frame,options)
    assert reflected.values[0]<reflected.values[1]
    mirrored=teach(1,-1.).evaluate(area,zone,frame,options)
    assert mirrored.values[0]<mirrored.values[1]
    assert visits==area.maps[zone][1]
    assert first.evaluate(area,zone,frame,list(reversed(options))).values[::-1].tolist()==pytest.approx(plan.values)


def test_travel_critic_uses_heldout_calibration_and_preserves_other_choice_mass():
    from play_runtime.vision_spatial import TravelCritic,TravelValues
    from play_runtime.vision_score_scene import Option
    learner=TravelCritic.calibrated()
    assert learner.samples==174
    score=np.array([1.,-.3,.1,.2,-1.])
    prior=score.copy()
    values=TravelValues((1,3),np.array([.3,-.7]),np.ones((2,2)),174)
    values.condition(score,1/.24)
    assert score[1]>score[3]
    assert np.isfinite(score).all()
    assert np.exp(prior).sum()==pytest.approx(np.exp(score).sum())
    assert score[[0,2,4]].tolist()==prior[[0,2,4]].tolist()
    learner.record("test",Option("play",("move_left",)),(28,0),"new_position",.3)
    assert learner.samples==175
    learner.record("test",Option("play",("move_left","dodge")),(32,0),"revisit",-1.)
    assert learner.samples==175
    learner.record("other",Option("play",("move_right",)),(10,0),"stationary",-.5)
    assert learner.samples==175


def test_predicted_displacement_adapts_to_local_results_and_not_to_another_position():
    import cv2
    from play_runtime.vision_spatial import TravelCritic
    from play_runtime.vision_score_scene import Option
    from play_runtime.vision_survey import MapCoverage
    model=TravelCritic.calibrated()
    model.begin("area")
    actions=[Option("play",(key,),duration=1.6)for key in ("move_up","move_down","move_left","move_right")]
    survey=MapCoverage()
    walls=np.zeros((219,320),np.uint8)
    rng=np.random.default_rng(824)
    for i in range(35):
        x,y=rng.integers(10,270),rng.integers(10,63)
        cv2.line(walls,(x,y),(x+16,y+12),1)
    positions={(x,y)for x in range(-120,25,8)for y in range(-119,108,8)}
    survey.maps["area"]=([(walls,(0,0))],positions)
    def estimate():
        return model.evaluate(survey,"area",(walls,np.zeros_like(walls)),actions)
    before=estimate()
    j=before.values.argmax()
    for _ in range(7):
        model.record("area",actions[j],(0,0),"stationary",-1.6,origin=before.origin)
    here=estimate()
    assert here.values[j]<here.values.max()
    assert np.linalg.norm(here.displacements[j])<np.linalg.norm(before.displacements[j])/3
    assert here.indices==before.indices
    survey.maps["area"]=([(walls,(-104,0))],positions)
    far=estimate()
    assert np.linalg.norm(far.displacements[j])>np.linalg.norm(here.displacements[j])*3


def test_correction_retracts_only_the_matching_observation_while_running():
    from play_runtime.vision_spatial import TravelCritic
    from play_runtime.vision_score_scene import Option
    model=TravelCritic()
    step=Option("play",("move_right",))
    for t in (1.,2.,3.):
        model.record("area",step,(-24,0),"revisit",-.58,origin=(16,0),receipt=("run",t))
    assert model.samples==3
    model.retract(("other",2.))
    assert model.samples==3
    model.retract(("run",2.))
    assert model.samples==2
    model.retract(("run",2.))
    assert model.samples==2
    model.begin("other")
    assert model.samples==0


def test_experience_does_not_cross_a_wall_even_when_displacement_was_zero():
    from play_runtime.vision_spatial import _empirical
    mask=np.zeros((31,31),np.uint8)
    mask[:,13]=1
    indices=np.arange(mask.size,dtype=np.int32).reshape(mask.shape)
    delta=np.array([[22.,0.]])
    local=[(0,(12,0),(0,0))]
    _empirical(indices,np.array((15,15)),np.array((0,0)),local,delta,mask.size,mask)
    assert delta[0,0]==22.
    mask.fill(0)
    mask[14,15]=mask[15,14]=1
    corner=[(0,(4,4),(0,0))]
    _empirical(indices,np.array((15,15)),np.array((0,0)),corner,delta,mask.size,mask)
    assert delta[0,0]==22.
    _empirical(indices,np.array((15,15)),np.array((0,0)),local,delta,mask.size,np.zeros_like(mask))
    assert delta[0,0]<22.


@pytest.mark.parametrize("stamp,geometry,credit",[(1.6,"",True),(1.4,"",False),(1.6,"panel_rims",False)])
def test_confirmed_move_is_measured_even_when_next_view_cannot_offer_an_input(tmp_path,monkeypatch,stamp,geometry,credit):
    from play_runtime import vision_score_run as sr,vision_field_access as access
    from play_runtime.vision_score_scene import Scene
    from types import SimpleNamespace
    from dataclasses import replace
    run=sr.ScoreRun(tmp_path)
    run.reward_net=SimpleNamespace(predict=lambda *args:(-1.,.1,np.zeros(64,np.float32)))
    run._maybe_hot_reload_reward_net=lambda:None
    run._queue_audit=lambda *args:None
    run.policy.choose=lambda x,m:1 if len(m)>1 else 0
    f=np.full((576,960,3),50,np.uint8)
    m=(np.random.default_rng(80).random((218,320))>.97).astype(np.uint8)
    scene=Scene("field",life=1.,inventory_closed=True,signals=("life_confirmed","tab_map_visible"),frame=f,surface=f.copy())
    proof=access.FieldEvidence(access._signature(scene),1.,False,geometry,(),support=((stamp,b"a",b"b",2.,(3,False)),))
    try:
        monkeypatch.setattr(sr,"coverage_view",lambda raw:m)
        first=run.offer(f,scene=scene,captured=1.,kind="field",zone="MapA:5",bound=("move_left",),atlas=True)
        run.ack(first,True,1.25)
        run.hold_failed(1.41,"MapA:5","choice_no_longer_available")
        monkeypatch.setattr(sr,"coverage_view",lambda raw:np.roll(m,12,axis=1))
        next_offer=run.offer(f,scene=replace(scene,field_evidence=proof),captured=1.6,kind="field",
                             zone="MapA:5",bound=("move_left",),atlas=True)
        assert next_offer.offered==1 and next_offer.action.kind=="wait"
        assert (run._travel_result=="new_position")==credit
        assert (run.last_rewards["reward_net"]>0)==credit
        assert len(run.policy.replay)==1 and next_offer.walls is None
    finally:
        run.close()


def test_repeated_lease_receipt_is_telemetry_without_a_second_decision_or_score(tmp_path,monkeypatch):
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import Scene
    run=ScoreRun(tmp_path)
    run._maybe_hot_reload_reward_net=lambda:None
    run.policy.choose=lambda x,m:1
    f=np.full((576,960,3),45,np.uint8)
    scene=Scene("field",life=1.,inventory_closed=True,signals=("life_confirmed","tab_map_visible"))
    try:
        selected=run.offer(f,scene=scene,captured=1.,zone="MapB:1",kind="field",bound=("move_down",),atlas=True)
        run.ack(selected,True,1.2)
        seen=[]
        monkeypatch.setattr(run.journal,"append",seen.append)
        run.note_renewal(selected,1.24,1.44,{"input":190})
        assert len(seen)==1 and seen[0]["event"]=="renewal" and seen[0]["captured"]==1.
        assert seen[0]["observed_at"]==1.24 and seen[0]["stages_ms"]["input"]==190
        assert run.ack_time==1.2 and run.pending is selected and not run.policy.replay
        run.hold_failed(1.61,"MapB:1","choice_no_longer_available")
        run.note_renewal(selected,1.83,1.9,{})
        assert [v["event"] for v in seen]==["renewal","dropped"]
    finally:
        run.close()


def test_registration_accumulates_short_moves_without_paying_for_jitter_or_gaps():
    from play_runtime.vision_survey import MapCoverage
    view=(np.random.default_rng(72).random((219,320))>.97).astype(np.uint8)
    pose=lambda x:np.roll(view,x,axis=1)
    c=MapCoverage()
    assert c.measure("A",pose(0),pose(2))==0 and c.partial
    assert c.measure("A",pose(2),pose(4))>0 and not c.partial
    assert c.displacement==(8,0)
    assert c.measure("A",pose(4),pose(2))==0
    assert c.measure("A",pose(2),pose(0))==0 and c.displaced
    for j in range(8):
        assert c.measure("B",pose(0),pose(2))==0
        assert c.measure("B",pose(2),pose(0))==0 and c.oscillation
    assert "B" not in c.maps
    assert c.measure("C",pose(0),pose(2))==0
    assert c.measure("C",pose(9),pose(11))==0
    assert c.measure("D",pose(11),pose(13))==0 and "D" not in c.maps
    assert c.measure("D",pose(13),pose(13))==0 and not c.partial


def test_short_move_is_not_a_stationary_penalty_and_interrupted_duration_is_not_fit(tmp_path,monkeypatch):
    from play_runtime import vision_score_run as sr
    from play_runtime.vision_score_scene import Scene
    from play_runtime.vision_spatial import TravelCritic
    from types import SimpleNamespace
    run=sr.ScoreRun(tmp_path)
    run.reward_net=SimpleNamespace(predict=lambda *args:(-1.,.1,np.zeros(64,np.float32)))
    run._maybe_hot_reload_reward_net=lambda:None
    run._queue_audit=lambda *args:None
    run.policy.choose=lambda x,m:1
    run._travel_memory=SimpleNamespace(append=lambda *args:None,save=lambda:None)
    run._travel_critic=TravelCritic()
    scene=Scene("field",life=1.,inventory_closed=True,signals=("life_confirmed","tab_map_visible"))
    f=np.full((576,960,3),50,np.uint8)
    view=(np.random.default_rng(133).random((219,320))>.97).astype(np.uint8)
    def step(t,dx):
        monkeypatch.setattr(sr,"coverage_view",lambda raw:np.roll(view,dx,axis=1))
        pick=run.offer(f,captured=t,scene=scene,zone="MapT",kind="field",bound=("move_left",),atlas=True)
        run.ack(pick,True,t+.01)
    try:
        step(1.,0)
        run.hold_failed(1.18,"MapT","choice_no_longer_available")
        step(1.32,2)
        assert run._travel_result=="partial" and run.last_rewards["reward_net"]==0
        assert not run._travel_critic.transitions
        step(2.1,4)
        assert run._travel_result=="new_position" and run.last_rewards["reward_net"]>0
        assert len(run._travel_critic.transitions)==1
    finally:
        run.close()


def test_spatial_scores_update_the_posterior_without_erasing_learned_preferences():
    from play_runtime.vision_spatial import TravelValues
    def softmax(a):
        p=np.exp(a-a.max())
        return p/p.sum()
    for reverse in (-1.,1.):
        source=np.array([-2.,reverse*1.5,-reverse*1.5,1.])
        scores=source.copy()
        tied=TravelValues((1,2),np.full(2,.07),np.zeros((2,2)),201)
        tied.condition(scores,1./.24)
        np.testing.assert_allclose(scores,source)
        update=TravelValues((1,2),np.array([-reverse,reverse]),np.zeros((2,2)),201)
        update.condition(scores,1./.24)
        assert reverse*(scores[1]-scores[2])<0
        np.testing.assert_allclose(softmax(scores)[[0,3]],softmax(source)[[0,3]])


@pytest.mark.parametrize("label",["field","stash","unknown","hideout","death"])
def test_no_choice_is_never_a_learning_sample(tmp_path,label):
    from play_runtime import vision_score_run as sr
    from play_runtime.vision_score_scene import Scene
    from types import SimpleNamespace
    run=sr.ScoreRun(tmp_path)
    audit=[]
    run.reward_net=SimpleNamespace(predict=lambda *args:(-1.65,.99,np.zeros(64,np.float32)))
    run._maybe_hot_reload_reward_net=lambda:None
    run._queue_audit=lambda *args:audit.append(1)
    run.policy.choose=lambda x,m:0
    f=np.full((576,960,3),50,np.uint8)
    try:
        for i in (1.,2.,3.):
            scene=Scene(label,inventory_closed=True,life=.99,signals=())
            pick=run.offer(f,captured=i,zone="Map:1",kind="field",scene=scene,bound=())
            assert pick.offered==1
            run.ack(pick,True,i+.01)
        assert not any(run.totals.values()) and not run.policy.replay
        assert run.policy.updates==0 and not audit
    finally:
        run.close()


def test_death_after_no_available_controls_belongs_to_last_executed_input(tmp_path):
    from types import SimpleNamespace
    from play_runtime.vision_score_scene import Scene
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_expedition import DEATH_PENALTY
    run=ScoreRun(tmp_path)
    run.reward_net=SimpleNamespace(predict=lambda *args:(.5,.1,np.zeros(64,np.float32)))
    run._maybe_hot_reload_reward_net=lambda:None
    run._queue_audit=lambda *args:None
    run.policy.choose=lambda x,m:int(len(m)>1)
    f=np.full((576,960,3),42,np.uint8)
    field=Scene("field",life=.95,signals=("life_confirmed",),inventory_closed=True)
    try:
        start=run.offer(f,captured=1.,zone="MapA",kind="field",bound=("move_left",),scene=field)
        run.ack(start,True,1.01)
        blocked=run.offer(f,captured=2.,zone="MapA",kind="field",scene=field)
        assert blocked.offered==1 and blocked.action.kind=="wait"
        run.ack(blocked,True,2.01)
        run.offer(f,captured=2.9,zone="MapA",kind="field",scene=Scene("death"),deaths=1)
        assert len(run.policy.replay)==1
        assert run.policy.replay[-1][2]<=DEATH_PENALTY
    finally:
        run.close()


def test_world_guard_waits_are_not_learned_as_lost_opportunities(tmp_path):
    from types import SimpleNamespace
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import Scene
    run=ScoreRun(tmp_path)
    run.reward_net=SimpleNamespace(predict=lambda *args:(-1.,.1,np.zeros(64,np.float32)))
    run._maybe_hot_reload_reward_net=lambda:None
    run._queue_audit=lambda *args:None
    run.policy.choose=lambda x,m:0
    frame=np.full((576,960,3),60,np.uint8)
    try:
        def step(t,closed):
            view=Scene("field",life=1.,signals=("life_confirmed",),frame=frame,inventory_closed=closed)
            pick=run.offer(frame,captured=t,zone="MapA:1",kind="field",scene=view,bound=("move_left",))
            run.ack(pick,True,t+.01)
            return pick
        first=step(1.,False)
        assert first.offered==1
        run._revisiting=True
        assert step(2.,True).offered>1
        assert not run._revisiting
        assert run.policy.updates==0 and not any(run.totals.values())
        assert first.panel_checks["input_block"]=="inventory"
        step(3.,True)
        assert run.policy.updates==1 and run.totals["reward_net"]<0
    finally:
        run.close()


def test_panel_reward_requires_real_new_progress_not_an_idle_or_repeated_view(tmp_path):
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import Scene,Target
    from types import SimpleNamespace
    run=ScoreRun(tmp_path)
    frame=np.full((576,960,3),55,np.uint8)
    frame[29:42,934:947]=(10,10,180)
    run.reward_net=SimpleNamespace(predict=lambda *args:(1.8,.1,np.zeros(64,np.float32)))
    run._maybe_hot_reload_reward_net=lambda:None
    run.policy.choose=lambda x,m:0
    run._queue_audit=lambda *args:None
    def step(t,screen,signals):
        t+=5.
        scene=Scene(screen,(Target("close",(940,35)),),signals=signals,frame=frame)
        if screen=="hideout":
            scene=Scene(screen,inventory_closed=True)
        pick=run.offer(frame,scene=scene,zone="HideoutA:1",kind="hideout",bound=("move_up",),captured=t)
        assert pick is not None and pick.offered>1
        run.ack(pick,True,t+.01)
        return run.last_rewards.get("reward_net",0)
    try:
        frozen=Scene("stash",signals=("chat_open",),frame=frame)
        for n in (-3.,-2.,-1.):
            pick=run.offer(frame,zone="HideoutA:1",kind="hideout",scene=frozen,captured=n+5.,bound={})
            assert pick.offered==1
            run.ack(pick,True,n+5.01)
        assert run.policy.updates==0 and not any(run.totals.values())
        run.interrupt()
        for t in range(1,8):
            score=step(t,"stash",("inventory_only",))
            assert score<=0
        assert score < -1.
        unchanged=step(8,"atlas",("atlas",))
        assert unchanged<=0
        selection=("atlas","selected","slot_empty")
        assert step(9,"atlas",selection)>0
        assert step(10,"atlas",selection)<=0
        assert step(11,"stash",("inventory_only",))<=0
        assert step(12,"atlas",("atlas",))<=0
        assert step(13,"atlas",selection)<=0
        for t in range(14,22,2):
            assert step(t,"hideout",())<=0
            assert step(t+1,"stash",("personal",))<=0
        assert score<0 and run.last_rewards["reward_net"]<0
    finally:
        run.close()


def test_panel_credit_survives_zone_return_and_requires_a_new_verified_fact(tmp_path):
    from types import SimpleNamespace
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import Scene,Option
    run=ScoreRun(tmp_path)
    point=(750,350)
    old=SimpleNamespace(screen="atlas",signals=("atlas",),action=Option("hover",point=point,label="unread"),
                        observed_target=None,captured=1.,transfer_points=(point,))
    selected=Scene("atlas",signals=("atlas","selected","slot_empty"))
    identified=Scene("atlas",signals=("atlas",),transfer_points=(point,))
    def outcome(zone,after):
        return run._panel_result(old,after,zone,2.,2.,False)[0]
    try:
        assert outcome("one",selected)==2.
        assert outcome("two",selected)==2.
        assert outcome("one",selected)<=0
        assert outcome("one",identified)<=0
        old.transfer_points=()
        assert outcome("one",identified)==2.
        assert outcome("one",identified)<=0
        run.book.cycles+=1
        assert outcome("one",selected)==2.
    finally:
        run.close()


def test_reliable_online_feedback_accumulates_and_can_reverse_after_area_change(tmp_path):
    from play_runtime.vision_score_policy import ScorePolicy
    policy=ScorePolicy(tmp_path,5,2,seed=11,hidden_dim=8)
    policy.updates=100
    state=np.ones(5,dtype=np.float32)
    options=np.eye(2,dtype=np.float32)
    frozen=policy.encoder.copy()
    def learn(count, preferred):
        for j in range(count):
            action=j%2
            policy.update(state,options[action],1. if action==preferred else -1.,None,None,online=True)
        return policy.probabilities(state,options)
    first=learn(32,0)
    more=learn(224,0)
    assert more[0]>first[0]+.1
    policy.save()
    policy=ScorePolicy(tmp_path,5,2,seed=11,hidden_dim=8)
    policy.begin_guided_replay()
    assert np.allclose(more,policy.probabilities(state,options))
    reversed_result=learn(512,1)
    assert reversed_result[1]>.6
    assert np.array_equal(frozen,policy.encoder)


def test_zero_learning_rate_does_not_decay_a_validated_update(tmp_path):
    from play_runtime.vision_score_policy import ScorePolicy
    policy=ScorePolicy(tmp_path,4,2,seed=9)
    policy.weights[:]=.1
    before=policy.weights.copy()
    x=np.ones(4,dtype=np.float32)
    policy._train([(x,np.array([0.,1.]),.2,x,())],lr=0.,anchor=.08,update_encoder=False)
    assert np.array_equal(policy.weights,before)


def test_credit_follows_only_a_confirmed_new_result_and_survives_restart(tmp_path):
    from play_runtime.vision_expedition import Expedition
    from play_runtime.vision_approach import Approach
    book=Expedition(tmp_path)
    path=Approach(book)
    def target(y):
        return (("device",480,y),)
    assert path.move("hub",target(50),target(100),(0,50,50),1)
    assert not path.move("hub",target(100),target(50),(0,-50,50),2)
    assert not path.move("hub",target(50),target(100),(0,50,50),3)
    assert path.move("hub",target(100),target(148),(0,48,48),4)
    reward,delayed=path.confirm("hub", ("device",480,148),"atlas",1.8)
    assert [step for step,value in delayed]==[1,4]
    assert all(value>0 for step,value in delayed)
    assert abs(reward+sum(value for _,value in delayed)-1.8)<1e-6
    assert path.confirm("hub",("device",480,148),"atlas",1.8)==(0.,[])
    from_disk=Approach(Expedition(tmp_path))
    assert from_disk.confirm("hub",("device",480,148),"atlas",1.8)==(0.,[])
    from_disk.book.cycles+=1
    assert from_disk.confirm("hub",("device",480,148),"atlas",1.8)==(1.8,[])


def test_unconfirmed_or_unrelated_interaction_does_not_receive_path_credit(tmp_path):
    from play_runtime.vision_expedition import Expedition
    from play_runtime.vision_approach import Approach
    path=Approach(Expedition(tmp_path))
    a=(("stash",480,100),)
    b=(("stash",480,125),)
    assert not path.move("hub",a,b,(0,0,0),1)
    assert not path.move("hub",a+a,b,(0,25,25),2)
    assert not path.move("hub",a,b,(0,-26,26),3)
    assert path.move("hub",a,b,(0,25,25),4)
    assert path.confirm("hub",b[0],"waypoint",1.4)==(0.,[])
    assert path.confirm("hub",b[0],"stash",-1.)==(-1.,[])
    path.clear()
    assert path.move("hub",a,b,(0,25,25),5)
    assert path.confirm("other",b[0],"stash",1.2)==(1.2,[])


def test_online_approach_is_settled_only_by_the_actual_panel_once(tmp_path,monkeypatch):
    from play_runtime import vision_io_core
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import Scene, Target
    from unittest.mock import Mock
    run=ScoreRun(tmp_path)
    run.reward_net=Mock()
    run.policy.choose=Mock(side_effect=[2,1,0,0,1,0])
    monkeypatch.setattr(vision_io_core,"estimate_background_shift_vec",lambda *args:(0.,34.,34.))
    frame=np.full((576,960,3),40,np.uint8)
    frame[92:432:7,140:610]=100
    def step(t,view,score):
        run.reward_net.predict.return_value=(score,0.,np.zeros(64,dtype=np.float32))
        proposal=run.offer(frame,captured=t,zone="HideoutA:1",kind="hideout",scene=view,bound=("move_up",))
        run.ack(proposal,True,t+.03)
        return proposal
    def home(y):
        return Scene("hideout",(Target("device",(480,y)),),inventory_closed=True)
    world=Scene("atlas",signals=("atlas",))
    try:
        assert step(1,home(94),0.).action.keys==("move_up",)
        assert step(2,home(128),-.75).action.label=="device"
        assert run.policy.updates==0
        opening=np.zeros_like(frame)
        assert run.offer(opening,captured=2.8,zone="HideoutA:1",kind="hideout",
                         scene=Scene("unknown"),bound=("move_up",)) is None
        assert run.policy.updates==0 and run.pending is None and run.proposal is None
        assert run._awaiting_result.action.label=="device"
        step(3,world,1.6)
        assert run._awaiting_result is None
        assert run.policy.updates==2
        assert abs(sum(row[2] for row in run.policy.replay)-1.6)<.0001
        assert all(row[2]>0 for row in run.policy.replay)
        step(4,world,0.)
        step(5,home(128),0.)
        step(6,world,1.6)
        assert run.totals["reward_net"]==1.6
    finally:
        run.close()


def test_verified_current_waystone_clears_shortage_without_creating_supply_credit(tmp_path,monkeypatch):
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import Scene
    run=ScoreRun(tmp_path)
    zone="HideoutA:1"
    run.book.zone=run.book.private_hub=zone
    run.book.kind="hideout"
    run.book.desired_tier=4
    run.mark_waystone_supply_needed()
    try:
        def check(area,tier,signals=("personal","bag_marked")):
            s=Scene("stash",signals=signals,carried_tier=tier)
            return run._observe_carried(s,area,"hideout",4.)
        assert not check(zone,3)
        assert not check(zone,4,("non_personal_stash","bag_marked"))
        assert not check("HideoutB:1",4)
        assert run.need_waystone_supply()
        assert check(zone,4)
        assert not run.need_waystone_supply() and not run.book.supplied
        assert not run.book.paid_stages and not run.totals and run.policy.updates==0
        assert not check(zone,4)
        run.observe_log_scene("[SCENE] Set Source [아틀라스]")
        run.observe_log_scene("[SCENE] Set Source [성소 은신처]")
        assert not run.need_waystone_supply()
        monkeypatch.setattr("play_runtime.vision_waystone_supply.confirmed_empty_bag",lambda *a:True)
        raw=np.zeros((1080,1920,3),np.uint8)
        run._reconcile_supply(raw,None,6.,zone)
        assert not run.need_waystone_supply()
        run._reconcile_supply(raw,None,6.6,zone)
        assert run.need_waystone_supply() and run._carried_proof is None
    finally:
        run.close()


@pytest.mark.parametrize("repeated,personal,paid",[(False,True,False),(True,False,False),(True,True,True)])
def test_stalled_panel_uses_measured_elapsed_time_not_a_conflicting_prediction(tmp_path,monkeypatch,repeated,personal,paid):
    from play_runtime import vision_score_scene as sc
    from play_runtime.vision_score_run import ScoreRun
    from unittest.mock import Mock
    from types import SimpleNamespace
    run=ScoreRun(tmp_path)
    run.policy.choose=lambda state,m,**kw:len(m)-1
    run.policy.choice_head=SimpleNamespace(version=2)
    run.policy.update=Mock()
    run._queue_audit=lambda *args:None
    run._maybe_hot_reload_reward_net=lambda:None
    run.reward_net=SimpleNamespace(predict=lambda *a:(-9.,.1,np.zeros(64,np.float32)))
    zone=run.book.private_hub="HideoutTrial:1"
    run._panel_context=(zone,run.book.cycles)
    if repeated:
        run._unproductive_panels.add((zone,"stash"))
    f=np.zeros((576,960,3),np.uint8)
    try:
        goal=sc.Scene("hideout",(sc.Target("stash",(382,201)),),inventory_closed=True)
        picked=run.offer(f,captured=1.,zone=zone,kind="hideout",scene=goal)
        run.ack(picked,True,1.05)
        after=f.copy()
        after[0,0]=1
        monkeypatch.setattr(sc,"personal_stash_visible",lambda a:personal and bool(a[0,0,0]))
        panel=sc.Scene("stash",signals=("personal",),frame=after)
        run.offer(after,captured=2.25,zone=zone,kind="hideout",scene=panel)
        assert run.policy.update.called==paid
        assert run.last_rewards["reward_net"]==(-1.25 if paid else 0.)
    finally:
        run.policy.choice_head=None
        run.close()


def test_supply_fact_cannot_manufacture_a_delivery_or_repeat_rewards(tmp_path):
    from play_runtime.vision_expedition import Expedition
    book=Expedition(tmp_path)
    book.kind="hideout"
    book.private_hub=book.zone="HideoutA:1"
    book.supplied=True
    book.paid_stages.add("supplied")
    book.save()
    assert not book.correct_empty_bag("HideoutB:1")
    for field in ("active_tier","slot_tier"):
        setattr(book,field,1)
        assert not book.correct_empty_bag(book.zone)
        setattr(book,field,None)
    for stage in ("inserted","activated"):
        book.stages.add(stage)
        assert not book.correct_empty_bag(book.zone)
        book.stages.remove(stage)
    assert book.correct_empty_bag(book.zone)
    assert not book.correct_empty_bag(book.zone)
    restored=Expedition(tmp_path)
    assert restored.need_supply and not restored.supplied
    assert restored.paid_stages=={"supplied"} and not restored.cycles


def test_black_map_between_title_and_contents_is_not_arrival():
    from play_runtime.vision_score_scene import atlas_content_visible
    frame=np.zeros((576,960,3),np.uint8)
    frame[5:22,390:612]=230
    assert not atlas_content_visible(frame)
    frame[231:260,411:440]=255
    assert not atlas_content_visible(frame)
    frame[100:260,155:295]=50
    assert not atlas_content_visible(frame)
    frame[104:432,145:597]=48
    assert atlas_content_visible(frame)


def test_empty_bag_corrects_stale_supply_even_on_non_map_tab(tmp_path,monkeypatch):
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_expedition import Expedition
    from play_runtime import vision_waystone_supply as stock
    from play_runtime import vision_score_scene as scene
    from types import SimpleNamespace
    import ui_header_detector as ui
    run=ScoreRun(tmp_path)
    frame=np.zeros((576,960,3),np.uint8)
    native=np.zeros((1351,2560,3),np.uint8)
    run.book.private_hub=run.book.zone=zone="HideoutA:1"
    run.book.kind="hideout"
    run.book.supplied=run._hideout_resupplied=True
    run.book.save()
    actual=[(0,60,())]
    headers=SimpleNamespace(visible_panels={"stash","inventory"},scores=dict(stash=.96,inventory=.97))
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:headers)
    monkeypatch.setattr(scene,"paired_storage_panels",lambda frame:True)
    monkeypatch.setattr(scene,"_bag_occupied_cells",lambda raw:())
    monkeypatch.setattr(stock,"stash_tier_slot",lambda *args:None)
    monkeypatch.setattr(stock,"_bag_stock",lambda *args:actual[0])
    def observe(t):
        assert not run._observed_stash_withdrawal(native,frame,None,t,zone,"hideout",0)
    try:
        observe(1.)
        assert run.book.supplied
        actual[0]=(0,59,())
        observe(1.5)
        actual[0]=(0,60,())
        observe(2.)
        assert run.book.supplied
        run.book.slot_tier=1
        observe(3.)
        assert run.book.supplied
        run.book.slot_tier=None
        headers.visible_panels={"inventory"}
        observe(4.)
        headers.visible_panels={"stash","inventory"}
        observe(5.)
        assert run.book.supplied
        observe(5.5)
        assert not run.book.supplied and not run._hideout_resupplied
        assert run.need_waystone_supply() and run._progress_sensors(zone,"hideout",False)[3]
        restored=Expedition(tmp_path/"score_rl")
        assert restored.need_supply and not restored.supplied
        assert not run.approved and not run.policy.updates
    finally:
        run.close()


def test_guide_inventory_probe_updates_only_verified_supply_facts(tmp_path,monkeypatch):
    from play_runtime import guide_demonstrations as d, vision_waystone_supply
    from play_runtime.vision_expedition import Expedition
    from unittest.mock import Mock
    import json
    book=Expedition(tmp_path/"score_rl")
    book.zone=book.private_hub="HideoutA:1"
    book.kind="hideout"
    book.supplied=True
    book.atlas_reset_for_supply=True
    book.paid_stages.add("supplied")
    book.save()
    before=json.loads(book.path.read_text())
    frame=np.zeros((1080,1920,3),np.uint8)
    def views():
        return Mock(side_effect=[(frame,21.,(502,290)),(frame.copy(),21.5,(502,290))])
    monkeypatch.setattr(vision_waystone_supply,"confirmed_empty_bag",lambda *args:True)
    monkeypatch.setattr(d,"confirm_open",lambda *args,**kw:True)
    check=Mock(side_effect=[None,RuntimeError("stopped")])
    with pytest.raises(RuntimeError):
        d.observe_supply(tmp_path,book.zone,views(),check)
    assert json.loads(book.path.read_text())==before
    _,data=d.observe_supply(tmp_path,book.zone,views(),lambda:None)
    assert data["outcome"]=="empty_inventory" and data["changed"] is True
    assert json.loads(book.path.read_text())==dict(before,supplied=False,need_supply=True)
