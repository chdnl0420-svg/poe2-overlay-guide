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


def test_enemy_group_and_strength_do_not_suppress_equipped_q():
    from play_runtime.vision_ranger import RangerCombat
    ranger=RangerCombat()
    bar=(510,165,62)
    one=Scene("field",life=1.,bars=(bar,))
    controls={"skill_4":"weapon_q","skill_2":"Ice-Tipped_Arrows","skill_5":"Barrage"}
    for scene in (one,replace(one,signals=("frozen_focus",)),replace(one,signals=("rare_focus",)),
                  replace(one,bars=(bar,(560,177,52),(546,140,38)))):
        current,valid=ranger.prepare(scene,controls,2.)
        assert valid==controls
        assert any("skill_4" in c.keys for c in options(current,valid))
        assert ("crowd" in current.signals)==(len(scene.bars)==3)


@pytest.mark.parametrize("life,frozen",[(1.,False),(.26,False),(1.,True),(.26,True)])
def test_prior_inputs_and_health_do_not_remove_observed_combat_alternatives(life,frozen):
    from play_runtime.vision_ranger import RangerCombat
    ranger=RangerCombat()
    first,other=(480,175,60),(545,210,58)
    signals=("rare_focus","frozen_focus") if frozen else ("rare_focus",)
    scene=Scene("field",life=life,bars=(first,other),focus=other,signals=signals)
    controls={"mouse_left":"Freezing_Mark","skill_2":"Ice-Tipped_Arrows","skill_4":"weapon_q",
              "mouse_right":"Ice_Shot","skill_5":"Barrage","skill_6":"Snipe","move_left":"","dodge":""}
    def choices(at):
        current,valid=ranger.prepare(scene,controls,at)
        return set(options(current,valid)),current.signals
    before,_=choices(1.)
    for i,skill in enumerate(("Freezing_Mark","Ice-Tipped_Arrows","weapon_q","Barrage")):
        ranger.accepted(skill,1.05+i*.12)
        after,signals=choices(1.1+i*.12)
        assert after==before
    assert "ice_primed" in signals and "mark_primed" in signals and "barrage_primed" in signals
    assert Option("wait") in before and Option("play",("move_left",)) in before
    for key in ("mouse_left","skill_4","mouse_right","skill_6"):
        stationary=[c for c in before if c.keys==(key,)]
        assert stationary
        assert {c.point for c in stationary}=={(480,199),(545,234)}
    for key in ("mouse_right","skill_6"):
        assert {c.point for c in before if c.keys==("move_left",key)}=={(480,199),(545,234)}
    assert {("skill_2",),("skill_5",)}.issubset({c.keys for c in before})


def test_mark_is_available_on_real_targets_and_never_aims_at_the_floor_or_ui():
    from play_runtime.vision_ranger import RangerCombat
    ranger=RangerCombat()
    controls={"mouse_left":"Freezing_Mark","mouse_right":"Ice_Shot","skill_4":"weapon_q","skill_6":"Snipe"}
    def available(scene):
        current,valid=ranger.prepare(scene,controls,1.)
        return [c for c in options(current,valid) if c.keys]
    bar=(520,180,60)
    assert any(c.keys==("mouse_left",) and c.point==(520,204) for c in available(Scene("field",bars=(bar,))))
    assert not available(Scene("field",signals=("boss_visible",),motion=((550,150),),enemy=.7))
    assert not any(c.keys==("mouse_left",) for c in available(Scene("field",bars=((760,60,50),))))
    assert not any("mouse_right" in c.keys for c in options(Scene("field",motion=((550,150),)),("mouse_right",)))


def test_snipe_projection_keeps_the_target_ray_and_is_safe_for_keyboard_skills():
    scene=Scene("field",life=1.,bars=((695,160,44),))
    options_list=options(scene,{"skill_6":"Snipe","mouse_right":"Ice_Shot"})
    snipe=next(c for c in options_list if c.keys==("skill_6",))
    assert snipe.point[0]<595 and aim_relation(snipe,scene.bars)=="projected"
    assert all(c.point!=(480,175) for c in options_list)


def test_coincident_projected_aims_do_not_duplicate_one_skill_choice():
    scene=Scene("field",bars=((620,221,44),(640,221,38)),signals=("rare_focus",))
    choices=options(scene,{"skill_6":"Snipe","skill_4":"weapon_q","move_left":""})
    assert len(choices)==len(set(choices))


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


def test_verify_aimed_attack_follows_single_moved_enemy_within_32px_and_options_match_safety(monkeypatch):
    from play_runtime import vision_score_scene, vision_io_core
    rect = (0, 0, 960, 576)
    direct_action = Option("play", ("mouse_right",), (480, 240))
    direct_shot = SimpleNamespace(action=direct_action, bars=((480, 216, 45),), skill_name="Ice_Shot")
    monkeypatch.setattr(session, "_cursor_position", lambda: (480, 240))
    monkeypatch.setattr(vision_score_scene, "overhead_bars", lambda frame: ((498, 216, 45),))
    session._verify_aimed_attack(direct_shot, rect, None)

    projected_bar = (695, 210, 44)
    projected_opt = next(
        c for c in options(Scene("field", bars=(projected_bar,)), {"skill_6": "Snipe"})
        if c.keys == ("skill_6",)
    )
    projected_shot = SimpleNamespace(action=projected_opt, bars=(projected_bar,), skill_name="Snipe")
    monkeypatch.setattr(session, "_cursor_position", lambda: projected_opt.point)
    monkeypatch.setattr(vision_score_scene, "overhead_bars", lambda frame: ((695, 218, 44),))
    session._verify_aimed_attack(projected_shot, rect, None)

    monkeypatch.setattr(vision_score_scene, "overhead_bars", lambda frame: ((480, 216, 44), (495, 220, 44)))
    with pytest.raises(session._Stop):
        session._verify_aimed_attack(direct_shot, rect, None)

    frame = np.zeros((576, 960, 3), np.uint8)
    mask = np.zeros((576, 960), np.uint8)
    zones = SimpleNamespace(forbidden=mask, waypoint_mask=mask, attack_mask=mask)
    monkeypatch.setattr(vision_io_core, "ground_label_at", lambda f, pt: pt == (480, 204))
    monkeypatch.setattr(vision_io_core, "waypoint_destination", lambda f, pt: pt == (520, 204))
    scene = Scene("field", bars=((480, 180, 40), (520, 180, 40), (592, 180, 40)), zones=zones, frame=frame)
    pool = options(scene, {"mouse_right": "Ice_Shot", "skill_8": "Fire_Arrow", "mouse_left": "Freezing_Mark"})
    assert not any(c.point in ((480, 204), (520, 204)) for c in pool)
    assert any(c.keys == ("skill_8",) and c.point == (592, 204) for c in pool)


def test_clear_aim_handles_right_boundary_attack_mask_without_numpy_global():
    frame = np.zeros((576, 960, 3), np.uint8)
    empty = np.zeros((576, 960), np.uint8)
    atk = np.zeros((576, 960), np.uint8)
    bot = SimpleNamespace(
        build_interaction_zones_bgr=lambda f: SimpleNamespace(forbidden=empty, waypoint_mask=empty, attack_mask=atk),
        ground_label_at=lambda f, pt: False,
        waypoint_destination=lambda f, pt: False,
    )
    assert session._score_aim_safe(bot, frame, (595, 240), False, None) == (True, "")
    atk[240, 595] = 255
    with pytest.raises(session._Stop) as exc:
        session._clear_aim(bot, frame, (595, 240))
    assert exc.value.code == "aim_forbidden_zone"


def test_channel_can_shorten_renewal_lease_but_never_extend_it():
    hold=dict(attack="channel:R",direction="left",owner="a"*32,seq=1,leaseMs=95)
    assert session._valid_vision_hold_params(hold)
    for lease in (0,351,False,0.5):
        assert not session._valid_vision_hold_params(dict(hold,leaseMs=lease))
    assert not session._valid_vision_hold_params(dict(hold,attack="right"))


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


def test_escape_shot_has_safe_evasion_choices_without_a_confirmed_enemy():
    scene=Scene("field",life=.49)
    controls={"skill_8":"Escape_Shot","mouse_right":"Ice_Shot","dodge":""}
    choices=options(scene,controls)
    assert {c.point for c in choices if "skill_8" in c.keys} == {c.point for c in choices if "dodge" in c.keys}
    assert any(c.keys==("skill_8",) for c in choices)
    assert not any("mouse_right" in c.keys for c in choices)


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
