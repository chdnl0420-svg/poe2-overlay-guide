from types import SimpleNamespace

import numpy as np

from play_runtime import vision_session as session
from play_runtime.vision_score_scene import Scene, Target, Option


def test_each_aim_frame_has_one_full_safety_pass_and_never_reuses_a_previous_result():
    import pytest
    im=np.zeros((576,960,3),np.uint8)
    bot=SimpleNamespace()
    assert session._score_aim_safe(bot,im,(646,259),True,None)==(True,"")
    assert session._score_aim_safe(bot,im,(488,246),False,None)==(True,"")
    with pytest.raises(session._Stop) as err:
        session._score_aim_safe(bot,im,(5,259),True,None)
    assert err.value.code == "aim_out_of_bounds"


def test_fresh_aim_runs_check_before_aim_clear():
    import threading
    from concurrent.futures import ThreadPoolExecutor
    import pytest
    frame=np.zeros((576,960,3),np.uint8)
    checked=threading.Event()
    bot=SimpleNamespace()
    def inspect(f):
        assert f is frame
        checked.set()
    with ThreadPoolExecutor(max_workers=1) as pool:
        def run(pt=(646,259)):
            return session._score_aim_safe(bot,frame,pt,True,None,pool=pool,check=inspect)
        assert run()==(True,"")
        assert checked.is_set()
        with pytest.raises(session._Stop) as err:
            run((5,259))
        assert err.value.code == "aim_out_of_bounds"


def test_score_fresh_camera_barrier_rejects_old_and_pre_mouse_frames():
    assert session._score_frame_barrier(5.,6.,0.)>=5.98
    assert session._score_frame_barrier(5.999,6.,0.)==5.999
    assert session._score_frame_barrier(5.,6.,5.9999)==5.9999


def test_score_ui_dispatches_only_reconfirmed_button():
    calls = []
    choice = Option("click",point=(720,522),label="button")
    offer = SimpleNamespace(action=choice,screen="field")
    def view():
        return Scene("field", (Target("button", choice.point),), inventory_closed=True)
    def send(command,params):
        calls.append((command,params))
        return {"ok":True}
    assert session._score_ui(offer,{"client":(4,2,1920,1152)},view,send)
    assert [c[0] for c in calls] == ["mouse_curve","click"]
    assert calls[-1][1]["x"] == 1444
    assert calls[-1][1]["y"] == 1046
    assert "ctrl" not in calls[-1][1]


def test_sample_error_releases_current_turn_and_is_recoverable_without_reissuing_an_action():
    import pytest
    from unittest.mock import Mock
    run=SimpleNamespace(offer=Mock(side_effect=[ValueError("invalid probabilities"),"next"]))
    with pytest.raises(session._Stop) as err:
        session._score_decision(run,None,zone="A")
    assert err.value.code=="score_frame_invalid"
    assert err.value.code not in session._STICKY_STOP_CODES | session._FATAL_CODES
    assert run.offer.call_count==1
    assert session._score_decision(run,None,zone="A")=="next"
    run.offer.side_effect=session._Stop(code="escape")
    with pytest.raises(session._Stop) as esc:
        session._score_decision(run,None,zone="A")
    assert esc.value.code=="escape"


def test_map_guard_is_an_observation_until_the_ai_selects_an_input():
    import inspect
    from play_runtime.vision_io_core import TabOverlayMapGuard
    from play_runtime.vision_score_scene import options
    guard=TabOverlayMapGuard()
    frame=np.zeros((576,960,3),np.uint8)
    bot=SimpleNamespace(count_tab_overlay_wall_pixels_bgr=lambda f:0)
    def read(t, fresh=False, detail="", screen="field"):
        return session._score_map_scene(Scene(screen,inventory_closed=True),frame,frame,guard,bot,t,detail,None,fresh=fresh)
    for i in range(4):
        assert "tab_map_closed" not in read(i).signals
    ready=read(4.)
    pool=options(ready,("move_up",))
    assert {"panel","wait","play"} <= {c.kind for c in pool}
    assert "tab_map_closed" in read(5.).signals
    assert "tab_map_closed" in read(5.1,True).signals
    assert guard._last_toggle_mono < 0
    assert "tab_map_closed" not in read(5.2,True,detail="일시정지 메뉴 또는 대화창").signals
    assert "tab_map_closed" not in read(5.3,screen="death").signals
    assert "tab_map_closed" not in read(6.).signals
    for i in range(7,12):
        ready=read(float(i))
    assert "tab_map_closed" in ready.signals
    guard.record_toggle(0,11.)
    assert "tab_map_closed" not in read(12.).signals
    bot.count_tab_overlay_wall_pixels_bgr=lambda f:1200
    assert "tab_map_closed" not in read(58.,True).signals
    score=inspect.getsource(session._play).split("def _play_score_frame():",1)[1].split("if cleanup:",1)[0]
    assert "_maybe_toggle_tab_overlay_map(" not in score


def test_pure_score_route_is_exclusive_and_blocks_legacy_input():
    import inspect
    program = inspect.getsource(session._play)
    gate = program.index("if score_run is not None:", program.index("sample = dict("))
    end_loop = program.index("except (_Stop, demo._End)", gate)
    assert "_play_score_frame(" in program[gate:end_loop]
    assert "continue" in program[gate:end_loop]
    assert "hideout_executor" not in program
    assert "town_gate" not in program


def test_ring_animation_cancels_if_target_disappears():
    choice = Option("click", point=(483,198),label="ring")
    offer = SimpleNamespace(action=choice,screen="field")
    calls = []
    def send(command,params):
        calls.append((command,params))
        return {"ok":True}
    assert not session._score_ui(offer,{"client":(0,0,960,576)},lambda:Scene("field",()),send)
    assert not calls


def test_guard_failure_reaches_session_with_original_reason():
    import pytest
    from play_runtime.vision_actions import VisionActions
    choice = Option("play", keys=("move_up",))
    def reject():
        raise session._Stop("대상 없음", code="capture_no_frame", category="guard")
    with pytest.raises(session._Stop) as err:
        VisionActions().step_sustained(
            {"keys": ["move_up"], "confidence": .05, "cursor": [480/960, 200/576]},
            shot={"client":(0,0,960,576)}, frame=np.zeros((576,960,3),np.uint8),
            bindings={87:"move_up"}, sampled=choice, allow=reject,
            worker=lambda *a: {"ok":True})
    assert err.value.code == "capture_no_frame"


def test_waypoint_requires_visible_destination():
    choice = Option("click",point=(434,339),label="waypoint")
    offer = SimpleNamespace(action=choice,screen="town")
    shot = {"client": (0,0,960,576)}
    def send(action,params):
        if action == "click":
            assert params["x"] == 434 and params["y"] == 339
        return {"ok":True}
    assert session._score_ui(offer, shot, lambda:Scene("town", (Target("waypoint", choice.point),), inventory_closed=True), send)


def test_same_moving_hub_label_can_be_verified_locally_only_when_unambiguous():
    from play_runtime.vision_score_scene import tracked_point
    rng=np.random.default_rng(71)
    a=rng.integers(0,160,(576,960,3),np.uint8)
    b=rng.integers(0,160,(576,960,3),np.uint8)
    b[259:272,608:633]=a[289:302,441:466]
    t=Target("stash",(620,265))
    current=Scene("hideout",(t,),inventory_closed=True)
    action=Option("click",point=(453,295),label="stash")
    assert tracked_point(action,a,b,current)==t.point
    assert tracked_point(action,a,b,Scene("hideout",(t,t),inventory_closed=True)) is None
    assert tracked_point(action,a,b,Scene("hideout",(t,))) is None
    assert tracked_point(action,a,b,Scene("stash",(t,),inventory_closed=True)) is None
    assert tracked_point(action,a,a,current) is None
    assert tracked_point(Option("transfer",point=action.point,label="stash"),a,b,current) is None


def test_moving_landmark_requires_matching_camera_motion_and_unique_name():
    from play_runtime.vision_score_scene import tracked_point
    rng=np.random.default_rng(324)
    a=rng.integers(0,210,(576,960,3),np.uint8)
    b=np.roll(a,31,axis=1)
    action=Option("click",point=(435,289),label="device")
    fresh=Scene("hideout",(Target("device",(466,289)),))
    assert tracked_point(action,a,b,fresh)==(466,289)
    assert tracked_point(action,a,a,fresh) is None
    assert tracked_point(action,a,b,Scene("hideout", (Target("stash",(466,289)),))) is None
    assert tracked_point(action,a,b,Scene("hideout", fresh.targets*2)) is None
    assert tracked_point(Option("transfer",point=(435,289),label="stone"),a,b,fresh) is None
