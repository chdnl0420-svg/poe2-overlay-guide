from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from play_runtime.vision_score_scene import Scene, Option, options, aim_relation
from play_runtime import vision_session as session


def test_m4_requires_the_bound_ice_tipped_arrows_slot(monkeypatch):
    from play_runtime import skill_bar
    config = """[GENERAL]
user_input_mode=wasd
last_selected_KBM_input_mode=wasd
[WASD_ACTION_KEYS]
move_up=87
move_down=83
move_left=65
move_right=68
use_bound_skill2=5
use_bound_skill3=2
use_bound_skill4=81
use_bound_skill5=69
use_bound_skill6=82
use_bound_skill8=70
"""
    bindings,slots = session._play_bindings(config)
    assert bindings[5] == "skill_2" and slots["skill_2"] == 2
    frame = np.zeros((576,960,3),np.uint8)
    names = {2:"Ice-Tipped_Arrows",3:"Ice_Shot",4:None,5:"Barrage",6:"Snipe",8:"Escape_Shot"}
    monkeypatch.setattr(skill_bar,"identify",lambda f,s: names[s])
    actual = session._score_controls(frame,bindings,slots)
    assert actual["skill_2"] == "Ice-Tipped_Arrows"
    assert actual["skill_6"] == "Snipe" and actual["skill_5"] == "Barrage"
    assert "skill_4" not in actual
    names[2] = "Barrage"
    assert "skill_2" not in session._score_controls(frame,bindings,slots)
    with pytest.raises(session._Stop):
        session._play_bindings(config+"inventory=5\n")


def test_native_skill_read_is_shared_by_candidate_and_fresh_attack_validation(monkeypatch):
    from play_runtime import skill_bar
    import cv2
    raw=np.random.default_rng(2026).integers(0,256,size=(1351,2560,3),dtype=np.uint8)
    frame=cv2.resize(raw,(960,576))
    expected=cv2.resize(raw,(960,576),interpolation=cv2.INTER_AREA)[509:533,779:803]
    def identify(f,slot):
        if slot==1 and np.array_equal(f[509:533,779:803],expected):
            return "Freezing_Mark"
    monkeypatch.setattr(skill_bar,"identify",identify)
    bindings={1:"mouse_left"}
    assert identify(frame,1) is None
    skills=session._score_skill_frame(frame,raw)
    assert session._score_controls(skills,bindings,{})["mouse_left"]=="Freezing_Mark"
    assert session._verify_attacks(skills,["mouse_left"],{},expected="Freezing_Mark",bindings=bindings)
    raw[1170:1270,2010:2200]=0
    changed=session._score_skill_frame(frame,raw)
    with pytest.raises(session._Stop):
        session._verify_attacks(changed,["mouse_left"],{},expected="Freezing_Mark",bindings=bindings)


def test_m4_cannot_be_used_by_generic_click_or_ctrl(monkeypatch):
    import threading
    monkeypatch.setattr(session,"_hands_off",lambda **kw:None)
    monkeypatch.setattr(session,"_cursor_position",lambda:(480,200))
    sent = []
    def send(command,params):
        sent.append(params["button"])
        return {"ok":True}
    params=dict(x=480,y=200,button="x1",aimed=True,holdMs=45)
    for allowed,extra in [(False,{}),(True,{"ctrl":True}),(True,{"button":"x2"})]:
        with pytest.raises(session._Stop):
            session._dispatch(send,threading.Event(),"click",dict(params,**extra),allow_m4=allowed)
    session._dispatch(send,threading.Event(),"click",params,allow_m4=True)
    assert sent == ["x1"]


def test_ranger_preparation_follows_crowd_elite_and_confirmed_attacks():
    from play_runtime.vision_ranger import RangerCombat
    ranger = RangerCombat()
    one = Scene("field",life=1.,mana=.9,bars=((510,165,62),))
    pack = replace(one,bars=one.bars+((560,177,52),(546,140,38)))
    controls={"mouse_right":"Ice_Shot","move_left":"","skill_4":"weapon_q",
              "skill_5":"Barrage","skill_6":"Snipe","skill_2":"Ice-Tipped_Arrows"}
    def check(scene,now):
        current,valid=ranger.prepare(scene,controls,now)
        return {choice.keys for choice in options(current,valid)}
    assert ("skill_4",) not in check(one,1.)
    assert ("skill_4",) in check(pack,2.)
    assert ("skill_4",) in check(replace(one,signals=("rare_focus",)),3.)
    assert ("skill_2",) in check(one,4.)
    ranger.accepted("Ice-Tipped_Arrows",4.)
    assert ("skill_2",) not in check(pack,5.)
    for t in (6.,7.,8.,9.):
        ranger.accepted("Ice_Shot",t)
    assert ("skill_2",) not in check(one,15.)
    assert ("skill_2",) in check(one,16.)
    ranger.accepted("weapon_q",17.)
    assert ("skill_4",) not in check(pack,17.5)
    assert ("mouse_right",) in check(pack,17.6)
    assert ("skill_6",) in check(pack,17.6)
    assert not any("skill_" in k for c in check(Scene("field",life=1.),18.) for k in c)


def test_ice_shot_and_snipe_keep_movement_and_use_observed_target():
    from play_runtime.vision_ranger import RangerCombat
    scene = Scene("field",life=1.,mana=.8,bars=((480,175,60),(545,210,58)),
                  focus=(545,210,58),signals=("frozen_focus","rare_focus"))
    controls={"mouse_right":"Ice_Shot","move_up":"","move_left":"","skill_6":"Snipe"}
    current,valid=RangerCombat().prepare(scene,controls,2.)
    choices=options(current,valid)
    for key in ("mouse_right","skill_6"):
        attacks=[c for c in choices if key in c.keys]
        assert attacks and all(aim_relation(c,(scene.focus,)) for c in attacks)
        assert any("move_left" in c.keys for c in attacks)
        assert len({c.duration for c in attacks})>1
    assert any(c.keys==("move_up",) for c in choices)
    assert any(c.kind=="wait" for c in choices)


def test_mark_is_only_aimed_at_one_rare_before_freeze_and_never_at_the_floor():
    from play_runtime.vision_ranger import RangerCombat
    ranger=RangerCombat()
    controls={"mouse_left":"Freezing_Mark","mouse_right":"Ice_Shot"}
    bar=(520,180,60)
    rare=Scene("field",life=1.,mana=.8,bars=(bar,),focus=bar,signals=("rare_focus",))
    def marks(scene,t):
        observed,valid=ranger.prepare(scene,controls,t)
        return [c for c in options(observed,valid) if c.keys==("mouse_left",)]
    assert not marks(replace(rare,focus=None),1.)
    assert not marks(replace(rare,signals=("rare_focus","frozen_focus")),2.)
    assert [c.point for c in marks(rare,3.)]==[(520,204)]
    ranger.accepted("Freezing_Mark",3.)
    assert not marks(rare,4.)


def test_snipe_projection_keeps_the_target_ray_and_is_safe_for_keyboard_skills():
    scene=Scene("field",life=1.,bars=((695,160,44),))
    options_list=options(scene,{"skill_6":"Snipe","mouse_right":"Ice_Shot"})
    snipe=next(c for c in options_list if c.keys==("skill_6",))
    assert snipe.point[0]<595 and aim_relation(snipe,scene.bars)=="projected"
    assert all(c.point!=(480,175) for c in options_list)


def test_actual_score_flow_learns_and_does_not_credit_preparation_as_damage(tmp_path,monkeypatch):
    from play_runtime.vision_score_run import ScoreRun
    run=ScoreRun(tmp_path,SimpleNamespace(encode=lambda frame:[.1]*96),"ranger")
    frame=np.random.default_rng(70).integers(0,100,size=(576,960,3),dtype=np.uint8)
    scene=Scene("field",life=1.,mana=1.,bars=((480,140,54),(490,210,46),(530,203,51)))
    keys={"skill_4":"weapon_q","mouse_right":"Ice_Shot","skill_6":"Snipe","move_left":""}
    sampled=[]
    def pick(state,vectors,*args):
        p=run.policy.probabilities(state,vectors,*args)
        assert np.isfinite(p).all() and p.sum()==pytest.approx(1.)
        sampled.append(p)
        return next(i for i,c in enumerate(options(scene,keys)) if c.keys==("skill_4",))
    monkeypatch.setattr(run.policy,"choose",pick)
    first=run.offer(frame,scene=scene,captured=5.,zone="MapA:4",kind="combat",atlas=True,deaths=0,bound=keys)
    assert first.skill_name=="weapon_q" and "crowd" in first.signals and sampled
    run.ack(first,True,5.1)
    assert run.shot is None
    monkeypatch.undo()
    run.offer(frame,scene=scene,captured=5.5,zone="MapA:4",kind="combat",atlas=True,deaths=0,bound=keys)
    run.offer(frame,scene=scene,captured=6.,zone="MapA:4",kind="combat",atlas=True,deaths=0,bound=keys)
    follow=run.offer(frame,scene=scene,captured=6.5,zone="MapA:4",kind="combat",atlas=True,deaths=0,bound=keys)
    assert "q_primed" in follow.signals
    run.close()


def test_aim_must_land_and_the_visible_bar_must_still_be_present(monkeypatch):
    from play_runtime import vision_score_scene
    action=Option("play",("mouse_right",),(480,240))
    shot=SimpleNamespace(action=action,bars=((480,216,45),),skill_name="Ice_Shot")
    rect=(-1000,30,1920,1152)
    monkeypatch.setattr(session,"_cursor_position",lambda:(-41,510))
    monkeypatch.setattr(vision_score_scene,"overhead_bars",lambda frame:shot.bars)
    with pytest.raises(session._Stop):
        session._verify_aimed_attack(shot,rect,None)
    monkeypatch.setattr(session,"_cursor_position",lambda:(-40,510))
    session._verify_aimed_attack(shot,rect,None)
    for stale in ((),((520,180,40),),((480,216,44),(476,219,42))):
        monkeypatch.setattr(vision_score_scene,"overhead_bars",lambda frame:stale)
        with pytest.raises(session._Stop):
            session._verify_aimed_attack(shot,rect,None)


def test_boss_combo_preference_follows_evidence_and_can_be_interrupted():
    from play_runtime.vision_ranger import RangerCombat,combat_preferences
    ranger=RangerCombat()
    controls={"mouse_left":"Freezing_Mark","skill_2":"Ice-Tipped_Arrows","skill_4":"weapon_q",
              "mouse_right":"Ice_Shot","skill_5":"Barrage","skill_6":"Snipe","move_up":"","dodge":""}
    bar=(515,183,56)
    boss=Scene("field",life=1.,mana=1.,bars=(bar,),focus=bar,signals=("boss_visible",))
    frozen=replace(boss,signals=("boss_visible","frozen_focus"))
    def preferred(scene,t):
        scene,available=ranger.prepare(scene,controls,t)
        choices=options(scene,available)
        assert any(c.keys==("dodge",) for c in choices)
        assert any(c.keys==("move_up",) for c in choices)
        weights=combat_preferences(scene,choices,available)
        return {c.keys[-1] for c,w in zip(choices,weights) if w>1 and w==weights.max() and c.keys}
    assert preferred(boss,1.)=={"mouse_left"}
    ranger.accepted("Freezing_Mark",1.1)
    assert preferred(boss,2.)=={"skill_2"}
    ranger.accepted("Ice-Tipped_Arrows",2.1)
    assert preferred(boss,3.)=={"skill_4"}
    ranger.accepted("weapon_q",3.1,(515,207))
    assert preferred(boss,4.)=={"mouse_right"}
    ranger.accepted("Ice_Shot",4.1)
    assert preferred(frozen,5.)=={"skill_5"}
    ranger.accepted("Barrage",5.1)
    assert preferred(frozen,6.)=={"skill_6"}
    assert not preferred(replace(frozen,life=.26),6.1)


def test_channel_can_shorten_renewal_lease_but_never_extend_it():
    hold=dict(attack="channel:R",direction="left",owner="a"*32,seq=1,leaseMs=95)
    assert session._valid_vision_hold_params(hold)
    for lease in (0,351,False,0.5):
        assert not session._valid_vision_hold_params(dict(hold,leaseMs=lease))
    assert not session._valid_vision_hold_params(dict(hold,attack="right"))


def test_freeze_prior_ranks_the_skill_across_moving_and_still_variants(tmp_path):
    from play_runtime.vision_ranger import RangerCombat,combat_preferences
    from play_runtime.vision_score_policy import ScorePolicy
    from play_runtime.vision_score_scene import features,STATE_DIM,ACTION_DIM,action_groups
    policy=ScorePolicy(tmp_path,STATE_DIM,ACTION_DIM,seed=1,group_by=action_groups)
    ranger=RangerCombat()
    frame=np.zeros((576,960,3),np.uint8)
    controls={"skill_5":"Barrage","skill_6":"Snipe","mouse_right":"Ice_Shot","move_left":"","dodge":""}
    bar=(533,192,48)
    enemy=Scene("field",life=1.,mana=1.,bars=(bar,),focus=bar,signals=("frozen_focus",))
    def distribution(at):
        scene,bound=ranger.prepare(enemy,controls,at)
        actions=options(scene,bound)
        policy.skill_prior=combat_preferences(scene,actions,bound)
        state,vectors=features(frame,scene,actions,[0.]*96,None)
        p=policy.probabilities(state,vectors)
        assert p.sum()==pytest.approx(1.) and np.all(p>0)
        return {key:sum(v for v,c in zip(p,actions) if key in c.keys) for key in controls}
    first=distribution(1.)
    assert first["skill_5"]>first["skill_6"]
    ranger.accepted("Barrage",1.1)
    second=distribution(1.7)
    assert second["skill_6"]>second["mouse_right"] and second["skill_5"]==0


def test_channel_lease_includes_time_spent_rechecking_the_shot(monkeypatch):
    import threading
    monkeypatch.setattr(session,"_hands_off",lambda **kw:None)
    monkeypatch.setattr(session.time,"monotonic",lambda:10.0625)
    sent=[]
    def send(cmd,params):
        sent.append(params["leaseMs"])
        return dict(params,ok=True)
    hold=dict(attack="channel:R",direction="left",owner="a"*32,seq=1,leaseMs=95)
    lost=threading.Event()
    assert session._dispatch(send,lost,"vision_hold",hold,hold_deadline=10.095)["ok"]
    assert not session._dispatch(send,lost,"vision_hold",hold,hold_deadline=9.995)["ok"]
    assert not lost.is_set()
    assert sent==[32]


def test_motion_or_an_old_vortex_alone_is_not_an_enemy(monkeypatch):
    scene=Scene("field",life=1.,enemy=.85,motion=((521,177),),vortex=(513,186))
    assert not any("mouse_right" in c.keys for c in options(scene,{"mouse_right":"Ice_Shot"}))
    monkeypatch.setattr(session,"_cursor_position",lambda:(521,177))
    shot=SimpleNamespace(action=Option("play",("mouse_right",),(521,177)),bars=(),skill_name="Ice_Shot")
    with pytest.raises(session._Stop):
        session._verify_aimed_attack(shot,(0,0,960,576),None)


def test_boss_header_alone_does_not_turn_old_cursor_into_a_target(monkeypatch):
    from play_runtime import vision_enemy_focus,vision_score_run
    s=Scene("field",life=1.,enemy=.85,signals=("boss_visible",),cursor=(555,198))
    keys={"mouse_right":"Ice_Shot","skill_6":"Snipe","skill_4":"weapon_q","move_up":""}
    assert not any("mouse_right" in o.keys or "skill_6" in o.keys for o in options(s,keys))
    target=(565,180)
    seen=replace(s,boss_point=target)
    attack=next(o for o in options(seen,keys) if o.keys==("mouse_right",))
    shot=SimpleNamespace(action=attack,bars=(),skill_name="Ice_Shot",boss_point=target)
    monkeypatch.setattr(session,"_cursor_position",lambda:target)
    monkeypatch.setattr(vision_score_run,"health_bar",lambda f:None)
    with pytest.raises(session._Stop):
        session._verify_aimed_attack(shot,(0,0,960,576),None)
    monkeypatch.setattr(vision_score_run,"health_bar",lambda f:((35,12,15),np.zeros((15,126),bool),133))
    monkeypatch.setattr(vision_enemy_focus,"_braccus_body",lambda f,n:complex(566,179))
    session._verify_aimed_attack(shot,(0,0,960,576),None)
    monkeypatch.setattr(vision_enemy_focus,"_braccus_body",lambda f,n:complex(595,120))
    with pytest.raises(session._Stop):
        session._verify_aimed_attack(shot,(0,0,960,576),None)


def test_vortex_tracks_each_held_frame_and_expires_on_an_interruption():
    from play_runtime.vision_ranger import RangerCombat
    ranger=RangerCombat()
    ranger.accepted("weapon_q",3.,(515,207))
    ranger.observe_motion(10+2j,3.2)
    ranger.observe_motion(3+4j,3.4)
    scene=Scene("field",life=1.,bars=((502,177,60),))
    current,_=ranger.prepare(scene,{"mouse_right":"Ice_Shot"},3.6)
    assert current.vortex==(502,201)
    ranger.observe_motion(None,3.7)
    gone,_=ranger.prepare(scene,{"mouse_right":"Ice_Shot"},3.8)
    assert gone.vortex is None and "q_primed" not in gone.signals


def test_death_summary_comes_from_the_same_session_only(tmp_path):
    from play_runtime.vision_score_run import ScoreRun
    import json
    run=ScoreRun(tmp_path,SimpleNamespace(encode=lambda frame:[.1]*96),"death_sample")
    frame=np.zeros((576,960,3),np.uint8)
    def decision(scene,t):
        return run.offer(frame,scene=scene,captured=t,zone="MapTrial:2",kind="combat",
                         atlas=True,deaths=0,bound=("move_up",))
    first=decision(Scene("field",life=.22,signals=("life_confirmed","flask_empty")),1.)
    run.ack(first,True,1.1)
    decision(Scene("death"),2.)
    run.close()
    report=json.loads((tmp_path/"score_rl"/"death_review_latest.json").read_text(encoding="utf8"))
    assert "22%" in report["summary"] and report["currency_action"]=="save_currency"


def test_supply_targets_are_limited_to_verified_screens_and_require_fresh_matches():
    from play_runtime.vision_score_scene import Target
    targets = (Target("supply_vendor",(411,163)),Target("supply_shop",(430,290)),Target("buy_t1",(121,205)))
    for screen,expected in (("hideout","supply_vendor"),("vendor_dialog","supply_shop"),("vendor","buy_t1")):
        current=Scene(screen,targets,inventory_closed=screen=="hideout")
        choices=[c for c in options(current,()) if c.kind!="wait"]
        assert {c.label for c in choices}=={expected}
        offer=SimpleNamespace(action=choices[0],screen=screen)
        sent=[]
        def dispatch(cmd,params):
            sent.append((cmd,params))
            return {"ok":True}
        views=iter((current,Scene(screen)))
        assert not session._score_ui(offer,{"client":(0,0,960,576)},lambda:next(views),dispatch)
        assert [cmd for cmd,p in sent]==["mouse_curve"]
        if screen=="vendor":
            assert session._score_ui(offer,{"client":(0,0,960,576)},lambda:current,dispatch)
            assert sent[-1][1]["ctrl"] is True
    for screen in ("field","atlas","stash","waypoint"):
        assert all(not c.label for c in options(Scene(screen,targets),()))
