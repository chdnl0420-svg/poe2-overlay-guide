import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


def test_demo_scope_has_no_free_input_and_requires_a_new_request(monkeypatch, tmp_path):
    from play_runtime import input_options as ctl, guide_control
    assert set(guide_control.DEMO_STEPS) == {"point_stash", "open_stash", "inspect_stash", "point_close", "close_stash",
                                             "observe_supply","inspect_inventory","point_inventory_close","close_inventory"}
    target = (20, 30, 40.)
    monkeypatch.setattr(ctl, "game_identity", lambda: target)
    monkeypatch.setattr(ctl.demo, "_foreground_game", lambda: target)
    monkeypatch.setattr(ctl.demo, "_last_input_tick", lambda: 658)
    monkeypatch.setattr(ctl, "_stop_flags", lambda: ())
    page = SimpleNamespace(_closing=False, _job=None, _recording=False, root=tmp_path,
                           block_play=lambda: False, _launch=Mock(), _cancel=Mock(), _reset_cancel=Mock(),
                           _consume_mcp_request=Mock(return_value=True))
    args = dict(step="point_stash", request_id="3"*32, confirmed=True, issued_at=time.time())
    assert "error" in ctl.request(page,args)
    for change in (dict(step="open_stash"), dict(step="click"), dict(x=5), dict(ctrl=True),
                   dict(step="close_stash"),dict(confirmed=1),dict(issued_at=0)):
        assert "error" in ctl.request(page,dict(args,**change),demonstration=True)
    for key in ("_recording","_job","_closing"):
        setattr(page,key,True)
        assert "error" in ctl.request(page,args,demonstration=True)
        setattr(page,key,False)
    page._launch.assert_not_called()
    assert ctl.request(page,args,demonstration=True)["accepted"]
    assert page._launch.call_args.args[0] == "interaction_demo"
    page._consume_mcp_request.return_value=False
    assert "error" in ctl.request(page,args,demonstration=True)


def test_proof_excludes_a_guild_prefix_and_a_different_label():
    from play_runtime.vision_score_scene import personal_label
    label = dict(x=89,y=45,w=22,h=10,text="보관함")
    guild = dict(x=70,y=45,w=17,h=10,text="길드")
    assert personal_label([label,dict(guild,x=128)],(100,50))
    assert not personal_label([label,guild],(100,50))
    assert not personal_label([dict(label,text="길드 보관함")],(100,50))
    assert not personal_label([label],(125,50))
    assert not personal_label([dict(label,text="유물 보관함")],(100,50))


def test_demo_worker_record_has_fresh_cursor_and_outcome(monkeypatch, tmp_path):
    from play_runtime import guide_demonstrations as d
    target = (1,2,3.)
    point = (85, 49)
    prior = dict(step="point_stash",target=target,point=point,zone="HideoutA:1",
                 rect=(0,0,960,576), tick=22, until=time.monotonic()+10,config="s",series="b"*32)
    assert d.follows("open_stash", prior, target, 22)
    for change in (dict(step="point_close"),dict(target=(1,2,4.)),dict(tick=21),dict(until=0.)):
        assert not d.follows("open_stash",dict(prior,**change),target,22)
    frame = np.full((576,960,3), 90, np.uint8)
    record = d.save_observation(tmp_path, "before", frame, 1., point)
    assert record["cursor"] == [85,49]
    assert len(record["sha256"]) == 64
    import cv2
    decoded = cv2.imdecode(np.frombuffer((tmp_path / record["file"]).read_bytes(),np.uint8),1)
    assert not decoded[301:350,0:200].any()
    assert decoded[40:51,85:95].mean() > 60


@pytest.mark.parametrize("problem", ["none","guild","moved","zone","receipt","cursor","last_changed","last_menu"])
def test_only_a_verified_transition_is_recorded_as_success(monkeypatch,tmp_path,problem):
    import json
    from play_runtime import guide_demonstrations as d
    tracker = Mock(instance_key="HideoutA:1")
    tracker.poll.return_value = ("hideout",False)
    monkeypatch.setattr(d.session,"_build_zone_tracker",lambda **kw:tracker)
    frame = np.full((576,960,3),60,np.uint8)
    frame[117:124,291:306] = 220
    rect = (0,10,960,576)
    point = (300,121)
    target = (1,2,3.)
    prior = dict(step="point_stash",target=target,point=point,zone="HideoutA:1",
                 rect=rect,tick=99,until=time.monotonic()+120,config="sig",series="b"*32)
    monkeypatch.setattr(d.demo,"_last_input_tick",lambda:99)
    monkeypatch.setattr(d.game_frames,"_cursor",lambda:(300,130 if problem=="cursor" else 131))
    monkeypatch.setattr(d.scene,"Reader",Mock)
    monkeypatch.setattr(d.input_options,"can_open",lambda a:problem!="last_menu")
    times = []
    def capture(**kw):
        times.append(time.monotonic())
        if len(times)==2 and problem=="zone":
            tracker.instance_key="HideoutA:2"
        if (len(times)==2 and problem=="moved") or (len(times)==3 and problem=="last_changed"):
            return 255-frame,rect,times[-1]
        return frame,rect,times[-1]
    monkeypatch.setattr(d.game_frames,"current_client_frame",capture)
    monkeypatch.setattr(d,"observed",lambda r,raw,t,c,**kw:(d.scene.Scene("hideout",frame=raw),
                                                      d.scene.Option("click",point=point,label="stash")))
    monkeypatch.setattr(d.scene,"personal_stash_visible",lambda f:problem!="guild")
    if problem=="guild":
        now = [time.monotonic()]
        def clock():
            now[0]+=.25
            return now[0]
        monkeypatch.setattr(d,"time",SimpleNamespace(time=time.time,monotonic=clock))
    send=Mock(return_value=dict(clicks=1,ctrl=problem=="receipt",button="left",holdMs=40,releasedAtTick=100))
    folder=tmp_path/"new"
    args=("open_stash",folder,prior,None,target,rect,"sig",lambda:None,send)
    if problem=="none":
        flow, result = d.record(*args)
        assert flow["step"]=="open_stash" and result["outcome"]=="personal_stash"
        assert len(times)==5
        data = json.loads((folder/"evidence.json").read_text(encoding="utf-8"))
        assert not data["autonomous"] and data["source"]=="guide_computer_use_demo"
        assert data["before"]["captured"] < data["proof"]["captured"] < data["completed"] < data["after"]["captured"]
        assert data["released"]==100
    else:
        with pytest.raises(RuntimeError):
            d.record(*args)
        if problem in ("zone","moved","cursor","last_changed","last_menu"):
            send.assert_not_called()
        if (folder/"evidence.json").exists():
            data = json.loads((folder/"evidence.json").read_text(encoding="utf-8"))
            assert data["outcome"]=="unverified"


def test_native_glyph_change_in_new_frame_is_not_a_new_lease():
    from play_runtime.guide_demonstrations import matching_label
    raw = np.zeros((1152,1920,3),np.uint8)
    raw[300:312,221:248] = 225
    assert matching_label(raw,raw.copy(),(120,153))
    shifted = raw.copy()
    shifted[300:312,226:231] = 0
    assert not matching_label(raw,shifted,(120,153))
    assert not matching_label(raw,raw[:500],(120,153))
    assert not matching_label(raw,raw,(700,240))


def test_guide_step_accepts_only_an_observed_movement_choice(monkeypatch):
    from play_runtime import guide_demonstrations as d, guide_control
    assert set(guide_control.WALK_STEPS)=={"move_up","move_right","move_down","move_left"}
    frame=np.zeros((576,960,3),np.uint8)
    r=Mock()
    r.read.return_value=d.scene.Scene("hideout",inventory_closed=True)
    monkeypatch.setattr(d.input_options,"can_open",lambda frame:True)
    assert d.validate_walk(r,frame,1.,"move_up").keys == ("move_up",)
    for invalid in ("open_market","skill_1","W","move_up+left","flask"):
        with pytest.raises(RuntimeError):
            d.validate_walk(r,frame,1.,invalid)
    for panel in ("town","field","stash","unknown"):
        r.read.return_value=d.scene.Scene(panel,inventory_closed=True)
        with pytest.raises(RuntimeError):
            d.validate_walk(r,frame,1.,"move_up")
    r.read.return_value=d.scene.Scene("hideout",inventory_closed=False)
    with pytest.raises(RuntimeError):
        d.validate_walk(r,frame,1.,"move_up")


def test_movement_receipt_must_match_key_release_and_last_user_input(monkeypatch):
    from play_runtime import input_options as s
    monkeypatch.setattr(s.demo,"_last_input_tick",lambda:121)
    receipt=dict(keys="W",holdMs=180,releasedAtTick=121)
    assert s.walk_receipt(receipt,"W")==121
    for change in (dict(keys="A"),dict(releasedAtTick=119),dict(holdMs=125),dict(releasedAtTick=None)):
        with pytest.raises(RuntimeError):
            s.walk_receipt(dict(receipt,**change),"W")


def test_guide_walk_saves_only_an_independent_unscored_demonstration(monkeypatch,tmp_path):
    from play_runtime import guide_demonstrations as d
    import json
    pixels = np.full((576,960,3),40,np.uint8)
    reader=Mock()
    reader.read.return_value=d.scene.Scene("hideout",inventory_closed=True)
    monkeypatch.setattr(d.scene,"Reader",lambda:reader)
    monkeypatch.setattr(d.input_options,"can_open",lambda a:True)
    now=time.monotonic()
    capture=Mock(side_effect=[(pixels,now+t,(31,130)) for t in (-.3,-.1,.01,.42)])
    send=Mock(return_value=dict(keys="A",holdMs=180,releasedAtTick=100))
    flow,report=d.record_walk("move_left",tmp_path,"HideoutA:1","A",capture,send,Mock(),target=(1,2,3.))
    assert flow is None and report["outcome"]=="needs_review"
    command,params,stamp=send.call_args.args
    assert send.call_count==1 and command=="press_key" and params==dict(keys="A",holdMs=180)
    data=json.loads((tmp_path/"evidence.json").read_text(encoding="utf8"))
    assert data["proof"]["captured"]==stamp and data["after"]["captured"] > data["completed"]
    assert data["autonomous"] is False and "reward" not in data


def test_horizontal_caption_recovers_label_against_moving_lights_without_guild_suffix(monkeypatch):
    from play_runtime import vision_score_scene as s
    reader=s.Reader()
    frame=np.full((576,960,3),17,np.uint8)
    frame[212:220,380:401:2]=210
    frame[221:240,386:398]=210
    def read(_frame,box,scale):
        return [dict(x=380-box[0],y=212-box[1],w=21,h=8,text="보관함")]
    monkeypatch.setattr(reader,"region",read)
    assert [q.name for q in reader._landmark_targets(frame)]==["stash"]
    frame[212:220,361:374:2]=210
    assert not list(reader._landmark_targets(frame))


def test_foreground_motion_outside_unchanged_lettering_is_not_a_changed_caption():
    from play_runtime.guide_demonstrations import matching_label
    frame=np.full((1152,1920,3),28,np.uint8)
    frame[299:313,221:260:3]=220
    current=frame.copy()
    current[292:320,189:207]=(0,117,248)
    assert matching_label(frame,current,(120,153))
    current[299:313,189:207:3]=230
    assert not matching_label(frame,current,(120,153))


def test_confirmed_caption_separates_neighbouring_glare_without_losing_either_side():
    from play_runtime import guide_demonstrations as d
    old=np.full((1152,1920,3),22,np.uint8)
    old[298:314,210:271:3]=219
    new=old.copy()
    new[277:320,173:199]=245
    bounds=[(105,135),(105,136)]
    assert d.isolated_caption(old,new,(120,153),bounds)
    for start in (211,238,265):
        other=new.copy()
        other[298:314,start:start+5]=0
        assert not d.isolated_caption(old,other,(120,153),bounds)
    new[298:314,196:218]=241
    assert not d.isolated_caption(old,new,(120,153),bounds)


def test_ocr_span_keeps_external_characters_past_dark_spaces_in_the_middle():
    from play_runtime import guide_demonstrations as d
    before=np.full((576,960,3),18,np.uint8)
    before[157:164,290:311:2]=225
    before[157:164,282:285]=before[157:164,316:319]=225
    assert not d.isolated_caption(before,before,(300,160),[])
    spans=[(282,319),(281,319)]
    assert d.isolated_caption(before,before,(300,160),spans)
    changed=before.copy()
    changed[157:164,316:319]=0
    assert not d.isolated_caption(before,changed,(300,160),spans)
    changed=before.copy()
    changed[157:164,322:324]=225
    probe=Mock()
    probe.region.side_effect=lambda f,box,scale:[dict(text="지도 장치 외",x=282-box[0],y=157-box[1],w=42,h=7)]
    assert not d.rechecked_device(probe,changed,3.,(300,160),spans)


def test_native_center_is_stable_and_one_ocr_vote_is_never_enough():
    from play_runtime import vision_score_scene as s
    frame=np.zeros((576,960,3),np.uint8)
    native=np.zeros((1152,1920,3),np.uint8)
    native[393:408,580:621:2]=225
    assert s.caption_center(native,(299,199))==s.caption_center(native,(300,200))==(300,200)
    reader=Mock(frame=frame,original=native)
    reader.read_text.return_value=[dict(text="보관함")]
    reader.region.return_value=[]
    assert not s.verified_stash_caption(reader,frame,(300,200))
    outer=[dict(text="보관함",x=33,y=10,w=20,h=8)]
    inner=[dict(text="보관함",x=24,y=10,w=20,h=8)]
    reader.region.side_effect=lambda frame,box,scale:outer if box[2]-box[0]>100 else [dict(text="길드 보관함",x=9,y=10,w=36,h=8)]
    assert not s.verified_stash_caption(reader,frame,(300,200))
    reader.region.side_effect=lambda frame,box,scale:outer if box[2]-box[0]>100 else []
    assert not s.verified_stash_caption(reader,frame,(300,200))
    reader.region.side_effect=lambda frame,box,scale:outer if box[2]-box[0]>100 else inner
    assert s.verified_stash_caption(reader,frame,(300,200))
    reader.read_text.return_value=[dict(text="길드 보관함")]
    assert not s.verified_stash_caption(reader,frame,(300,200))


@pytest.mark.parametrize("readable",[3.,6.])
def test_intermediate_ocr_scale_keeps_both_independent_prefix_checks(readable):
    from play_runtime import vision_score_scene as s
    frame=np.zeros((576,960,3),np.uint8)
    reader=Mock(frame=frame,original=frame)
    def rows(_,box,scale):
        if scale!=readable:
            return []
        return [dict(text="보관함",x=290-box[0],y=10,w=20,h=8)]
    reader.region.side_effect=rows
    assert s.verified_stash_caption(reader,frame,(300,200))
    reader.region.side_effect=lambda f,b,z:rows(f,b,z) if b[2]-b[0]>100 else [
        dict(text="길드 보관함",x=10,y=10,w=40,h=8)]
    assert not s.verified_stash_caption(reader,frame,(300,200))


def test_stash_owner_requires_native_headers_at_the_paired_panels(monkeypatch):
    import ui_header_detector as headers
    from play_runtime import guide_demonstrations as guide
    raw=np.zeros((1351,2560,3),np.uint8)
    small=np.zeros((576,960,3),np.uint8)
    monkeypatch.setattr(guide.scene,"paired_storage_panels",lambda f:True)
    monkeypatch.setattr(guide.scene,"stash_border_only",lambda f,c:True)
    monkeypatch.setattr(guide.scene,"_stash_close",lambda f:(294,35))
    detected=SimpleNamespace(visible_panels={"stash","inventory"}, scores=dict(stash=.95,inventory=.97),
                boxes=dict(stash=(254,43,338,68),inventory=(1809,19,530,106)))
    monkeypatch.setattr(headers,"detect_ui_headers",lambda f:detected if f is raw else None)
    assert guide.confirm_open(raw,small)
    titles=[]
    assert guide.confirm_open(raw,small,titles=titles)
    fresh=raw.copy()
    assert guide.confirm_open(fresh,small,titles=titles)
    fresh[65,336]=1
    assert not guide.confirm_open(fresh,small,titles=titles)
    fresh=raw.copy()
    fresh[66,1920]=1
    assert not guide.confirm_open(fresh,small,titles=titles)
    for extra in ({"inventory"}, {"stash"}, {"stash","inventory","guild"}, {"gem_cutting"}):
        detected.visible_panels=extra
        assert not guide.confirm_open(raw,small)
    detected.visible_panels={"stash","inventory"}
    detected.scores["stash"]=.6
    assert not guide.confirm_open(raw,small)
    detected.scores["stash"]=.97
    detected.boxes["stash"]=(1200,43,338,68)
    assert not guide.confirm_open(raw,small)


def test_standalone_closing_requires_a_fresh_in_memory_inspection_of_the_same_game():
    from play_runtime import guide_demonstrations as d
    target=(120,230,502.)
    assert not d.follows("point_close",None,target,219)
    assert not d.follows("close_stash",None,target,219)
    inspect=dict(step="inspect_stash",target=target,tick=219,until=time.monotonic()+10)
    assert d.follows("point_close",inspect,target,219)
    assert not d.follows("point_close",dict(inspect,step="open_stash"),target,219)
    assert not d.follows("close_stash",inspect,target,219)
    assert not d.follows("point_close",inspect,(120,231,502.),219)
    assert not d.follows("point_close",inspect,(120,230,505.),219)
    assert not d.follows("point_close",inspect,target,220)
    assert not d.follows("point_close",dict(inspect,until=1),target,219)


def test_inspection_never_sends_or_replays_an_input(monkeypatch,tmp_path):
    from play_runtime import guide_demonstrations as d
    tracker = Mock(instance_key="HideoutA:1")
    tracker.poll.return_value = ("hideout",False)
    monkeypatch.setattr(d.session,"_build_zone_tracker",lambda **kw:tracker)
    rect=(0,0,1200,800)
    target=(1,2,3.)
    raw=np.zeros((800,1200,3),np.uint8)
    monkeypatch.setattr(d.game_frames,"current_client_frame",lambda **kw:(raw,rect,time.monotonic()))
    monkeypatch.setattr(d.game_frames,"_cursor",lambda:(501,197))
    monkeypatch.setattr(d.demo,"_last_input_tick",lambda:201)
    monkeypatch.setattr(d.scene,"Reader",Mock)
    monkeypatch.setattr(d.scene,"_stash_close",lambda f:(280,38))
    monkeypatch.setattr(d,"confirm_open",lambda raw,small,titles:True)
    def probe(reader,raw,stamp,close,*,titles=None,device=False,reference=None,node=False,inventory=False):
        assert not node and not inventory
        assert close
        if titles is not None:
            titles.extend([(np.s_[5:20,20:90],raw[5:20,20:90].copy()),
                           (np.s_[5:20,900:1050],raw[5:20,900:1050].copy())])
        return d.scene.Scene("stash",frame=raw),d.scene.Option("click",label="close",point=(280,38))
    monkeypatch.setattr(d,"observed",probe)
    send=Mock()
    flow,res=d.record("inspect_stash",tmp_path/"inspection",None,None,target,rect,"s",lambda:None,send)
    assert res["outcome"]=="no_input" and flow["target"]==target and flow["tick"]==201
    assert not list(tmp_path.rglob("evidence.json"))
    raw[7,35]=10
    with pytest.raises(RuntimeError):
        d.record("point_close",tmp_path/"point",flow,None,target,rect,"s",lambda:None,send)
    send.assert_not_called()
    raw[7,35]=0
    flow["titles"][0]=(np.s_[5:20,15:95],raw[5:20,15:95].copy())
    with pytest.raises(RuntimeError):
        d.record("point_close",tmp_path/"shifted",flow,None,target,rect,"s",lambda:None,send)
    send.assert_not_called()


def test_fresh_walk_check_never_needs_text_for_unrelated_targets(monkeypatch):
    from play_runtime import vision_score_scene as s, demo_recording as demo
    frame=np.zeros((576,960,3),np.uint8)
    reader=s.Reader()
    reader.bind(frame,frame,0.)
    monkeypatch.setattr(demo,"physical_esc_triggered",lambda:False)
    monkeypatch.setattr(demo,"_pause_menu_info",lambda *args:(False,None))
    monkeypatch.setattr(s,"workbench_modal_close",lambda *args:None)
    monkeypatch.setattr(reader,"hub",Mock(side_effect=AssertionError("unexpected landmark OCR")))
    fast=reader.read(frame,"hideout","",None,False,False,private_hub=True,verify_movement=True)
    assert fast.inventory_closed and fast.screen=="hideout"
    assert any(q.keys==("move_right",) for q in s.guided_options(fast,("move_right",)))
    monkeypatch.setattr(s,"workbench_modal_close",lambda *args:(640,41))
    assert reader.read(frame,"hideout","",None,False,False,private_hub=True,verify_movement=True) is None
    monkeypatch.setattr(demo,"physical_esc_triggered",lambda:True)
    stopped=reader.read(frame,"hideout","",None,False,False,private_hub=True,verify_movement=True)
    assert not any(q.kind=="play" for q in s.guided_options(stopped,("move_right",)))


def test_atlas_demo_is_bound_to_an_independent_inspection_and_has_no_item_or_activation_command():
    from play_runtime import guide_control, guide_demonstrations as d
    assert set(guide_control.INPUT_STEPS["record_device_demo"]) == {
        "point_device","open_device","inspect_atlas","point_atlas_close","close_atlas","point_node","select_node"}
    target=(10,20,30.)
    prior=dict(step="point_device",target=target,tick=50,until=time.monotonic()+60)
    assert d.follows("open_device",prior,target,50)
    assert not d.follows("open_device",dict(prior,step="point_stash"),target,50)
    assert not d.follows("point_atlas_close",dict(prior,step="open_device"),target,50)
    assert d.follows("point_atlas_close",dict(prior,step="inspect_atlas"),target,50)
    assert d.follows("close_atlas",dict(prior,step="point_atlas_close"),target,50)
    assert d.follows("point_node",dict(prior,step="inspect_atlas"),target,50)
    assert not d.follows("select_node",dict(prior,step="inspect_atlas"),target,50)
    assert not d.follows("select_node",dict(prior,step="point_node"),target,51)
    assert d.follows("select_node",dict(prior,step="point_node"),target,50)
    for label in ("open_stash","point_close","close_stash","transfer","activate","click","node"):
        assert not d.follows(label,prior,target,50)


def test_atlas_preview_requires_a_visible_unselected_node_and_never_an_item_or_activation(monkeypatch):
    from play_runtime import guide_demonstrations as d
    from play_runtime.vision_atlas_mapping import AtlasObservation, AtlasNodeCandidate
    from dataclasses import replace
    frame=np.zeros((576,960,3),np.uint8)
    valid=AtlasNodeCandidate("one",.53,.31)
    data=AtlasObservation("hideout",atlas_ui_open=True,inventory_open=False,
                          atlas_nodes=(valid,replace(valid,x=.82),replace(valid,x=.48,completed=True),
                                       replace(valid,x=.36,reachable=False)))
    monkeypatch.setattr(d.scene,"atlas_content_visible",lambda frame:True)
    monkeypatch.setattr(d.scene,"_confirmation_visible",lambda frame:False)
    assert d.available_nodes(frame,data)==((509,179),)
    for attr in ("atlas_node_selected","inventory_open","waystone_inserted","destroy_confirm_open"):
        assert not d.available_nodes(frame,replace(data,**{attr:True}))
    assert not d.available_nodes(frame,replace(data,activate_button_point=(.4,.6)))
    assert not d.available_nodes(frame,replace(data,atlas_ui_open=False))
    selected=replace(data,atlas_node_selected=True,inventory_open=True,waystone_slot_point=(.4,.5),
                     activate_button_enabled=False)
    assert d.empty_node(selected)
    for attr in ("activate_button_enabled","waystone_inserted","destroy_confirm_open"):
        assert not d.empty_node(replace(selected,**{attr:True}))


def test_only_a_current_one_use_node_reference_can_move_the_cursor(monkeypatch,tmp_path):
    from play_runtime import input_options as ctl
    target=(71,72,73.)
    monkeypatch.setattr(ctl,"game_identity",lambda:target)
    monkeypatch.setattr(ctl.demo,"_foreground_game",lambda:target)
    monkeypatch.setattr(ctl.demo,"_last_input_tick",lambda:11)
    monkeypatch.setattr(ctl,"_stop_flags",lambda:())
    token="e"*32
    flow=dict(target=target,step="inspect_atlas",until=time.monotonic()+15,tick=11,nodes={token:(440,201)})
    page=SimpleNamespace(_closing=False,_job=None,_recording=False,root=tmp_path,_demo_flow=flow,
                         block_play=lambda:False,_launch=Mock(),_cancel=Mock(),_reset_cancel=Mock(),
                         _consume_mcp_request=Mock(return_value=True))
    args=dict(step="point_node",confirmed=True,issued_at=time.time(),request_id="b"*32)
    def request(payload):
        return ctl.request(page,payload,demonstration=True,device=True)
    for payload in (args,dict(args,choice="1"*32),dict(args,choice=token,x=9),dict(args,choice=[200,40]),
                    dict(args,step="select_node"),dict(args,step="activate",choice=token)):
        assert "error" in request(payload)
    page._launch.assert_not_called()
    assert request(dict(args,choice=token))["accepted"]
    assert page._demo_flow is None
    assert "error" in request(dict(args,choice=token,request_id="a"*32))
    page._launch.assert_called_once()


def test_hover_change_cannot_replace_a_map_landmark_or_hide_panning():
    from play_runtime import guide_demonstrations as d
    rng=np.random.default_rng(4100)
    old=rng.integers(5,100,(576,960,3),dtype=np.uint8)
    new=old.copy()
    new[220:315,370:584]=14
    point=(467,215)
    nodes=(point,(220,150),(335,320),(506,300))
    assert d.same_node_scene(old,new,point,nodes,nodes)
    assert not d.same_node_scene(old,new,point,nodes,nodes[1:])
    assert not d.same_node_scene(old,new,point,nodes,(point,))
    assert not d.same_node_scene(old,np.roll(old,12,axis=1),point,nodes,nodes)
    assert not d.same_node_scene(old,np.zeros_like(old),point,nodes,nodes)


def test_masked_map_uses_visible_quadrants_without_relaxing_live_preconditions():
    from play_runtime import guide_demonstrations as d
    rng=np.random.default_rng(551)
    frame=np.zeros((576,960,3),np.uint8)
    frame[90:230,135:612]=rng.integers(20,128,(140,477,3),np.uint8)
    frame[230:440,384:404]=rng.integers(20,128,(210,20,3),np.uint8)
    assert not d.scene.atlas_content_visible(frame)
    assert d.recorded_atlas_content(frame)
    assert not d.recorded_atlas_content(np.zeros_like(frame))
    frame[90:230,135:612]=0
    assert not d.recorded_atlas_content(frame)


def test_atlas_decoration_and_close_icon_must_not_be_averaged():
    from play_runtime import guide_demonstrations as d
    frame=np.zeros((576,960,3),np.uint8)
    frame[9:23,593:607]=(10,25,100)
    for k in range(-3,4):
        frame[16+k,600+k]=frame[16+k,600-k]=(55,130,210)
    frame[22:42,614:633]=(90,117,136)
    assert d.atlas_close(frame) is None
    frame[6:27,410:552]=(42,127,159)
    close=d.atlas_close(frame)
    assert close and abs(close[0]-600)<=2 and abs(close[1]-16)<=2
    frame[9:23,593:607]=0
    assert d.atlas_close(frame) is None


def test_node_preview_requires_repeated_observations_and_no_activation(monkeypatch,tmp_path):
    from play_runtime import guide_demonstrations as d
    from play_runtime.vision_atlas_mapping import AtlasObservation
    tracker=Mock(instance_key="HideoutTest:1")
    tracker.poll.return_value=("hideout",False)
    target=(1,2,3.)
    point=(400,186)
    raw=np.zeros((576,960,3),np.uint8)
    rect=(0,0,960,576)
    monkeypatch.setattr(d.session,"_build_zone_tracker",lambda **kw:tracker)
    monkeypatch.setattr(d.demo,"_last_input_tick",lambda:12)
    monkeypatch.setattr(d.game_frames,"current_client_frame",lambda **kw:(raw,rect,time.monotonic()))
    monkeypatch.setattr(d.game_frames,"_cursor",lambda:point)
    reader=Mock()
    monkeypatch.setattr(d.scene,"Reader",lambda:reader)
    monkeypatch.setattr(d,"confirm_atlas",lambda *a,**kw:True)
    monkeypatch.setattr(d,"available_nodes",lambda *a,**kw:(point,))
    monkeypatch.setattr(d,"same_node_scene",lambda *a:True)
    response=AtlasObservation("hideout",atlas_ui_open=True,atlas_node_selected=True,
                              activate_button_enabled=False,waystone_slot_point=(.4,.5))
    after=Mock(return_value=response)
    monkeypatch.setattr(d,"atlas_observation",after)
    prev=dict(step="point_node",target=target,until=time.monotonic()+60,tick=12,zone=tracker.instance_key,
              config="safe",point=point,cursor=point,anchor=point,rect=rect,series="f"*32,titles=[],
              node_view=d.scene.Scene("atlas",frame=raw))
    send=Mock(return_value=dict(button="left",ctrl=False,holdMs=40,clicks=1,releasedAtTick=1099))
    report=d.record("select_node",tmp_path/("a"*32),prev,None,target,rect,"safe",lambda:None,send)
    send.assert_called_once()
    assert send.call_args.args[0]=="click" and report[1]["outcome"]=="node_selected"
    assert after.call_count>=5
    send.reset_mock()
    monkeypatch.setattr(d,"available_nodes",lambda *a,**kw:())
    with pytest.raises(RuntimeError):
        d.record("select_node",tmp_path/("b"*32),prev,None,target,rect,"safe",lambda:None,send)
    send.assert_not_called()


def test_device_must_have_centered_exact_caption_without_a_portal(monkeypatch):
    from play_runtime import guide_demonstrations as d
    frame=np.zeros((576,960,3),np.uint8)
    reader=Mock()
    reader.region.side_effect=lambda f,box,scale:[dict(text="지도 장치",x=300-box[0]-14,y=200-box[1]-4,w=28,h=8)]
    monkeypatch.setattr(d.scene,"_portal_ellipses",lambda f:([],None,None))
    monkeypatch.setattr(d.scene,"_portal_avoid_ellipses",lambda *a:[])
    monkeypatch.setattr(d.scene,"_safe_device_point",lambda x,y,*a,**kw:(x,y))
    assert d.device_caption(reader,frame,(300,200))
    assert not d.device_caption(reader,frame,(320,200))
    reader.region.side_effect=lambda *a:[dict(text="지도 장치 포탈",x=3,y=6,w=29,h=8)]
    assert not d.device_caption(reader,frame,(300,200))
    monkeypatch.setattr(d.scene,"_portal_ellipses",lambda f:([(310,210,50,50,0)],None,None))
    assert not d.clear_device(frame,(300,200))
    assert d.clear_device(frame,(120,200))


def test_inventory_remainder_only_offers_verified_title_close_and_rejects_other_panels(monkeypatch):
    from play_runtime import guide_demonstrations as d
    import ui_header_detector as headers
    raw=np.zeros((1152,1920,3),np.uint8)
    frame=raw[::2,::2].copy()
    h=SimpleNamespace(visible_panels={"inventory"},boxes={"inventory":(1340,15,380,84)},scores={"inventory":.98})
    monkeypatch.setattr(headers,"detect_ui_headers",lambda f:h)
    monkeypatch.setattr(d.scene,"_has_inventory_grid_frame",lambda f:True)
    monkeypatch.setattr(d.scene,"_is_inventory_panel_open",lambda f:True)
    monkeypatch.setattr(d.scene,"_close_button",lambda f,area:(942,34))
    monkeypatch.setattr(d,"atlas_close",lambda f:None)
    monkeypatch.setattr(d.scene,"_stash_close",lambda f:None)
    monkeypatch.setattr(d.scene.panels,"_is_red_close_at",lambda *a,**kw:True)
    assert d.inventory_close(raw,frame)==(942,34)
    for panel in ("stash","world","vendor","skills"):
        h.visible_panels={"inventory",panel}
        assert d.inventory_close(raw,frame) is None
    h.visible_panels={"inventory"}
    for p in ((940,90),(815,35),(400,36),(600,16)):
        monkeypatch.setattr(d.scene,"_close_button",lambda f,area:p)
        assert d.inventory_close(raw,frame) is None
    previous=dict(target=(1,2,3.),tick=2,step="inspect_inventory",until=time.monotonic()+10)
    assert not d.follows("close_inventory",previous,previous["target"],2)
    assert d.follows("point_inventory_close",previous,previous["target"],2)
    assert d.follows("close_inventory",dict(previous,step="point_inventory_close"),previous["target"],2)


def test_visible_title_survives_subtle_lighting_but_rejects_changed_text_or_shape():
    from play_runtime import guide_demonstrations as d
    old=np.full((48,360,3),120,np.uint8)
    old[14:32,141:219:4]=8
    titles=[(np.s_[:,:],old.copy())]
    glow=old.copy()
    glow[::3,::7,:]+=1
    glow[2:6,:18]+=5
    assert d.same_titles(glow,titles,atlas=True)
    crossed=glow.copy()
    crossed[24,155:190]=5
    assert not d.same_titles(crossed,titles,atlas=True)
    assert not d.same_titles(glow[:,1:],titles,atlas=True)
    assert not d.same_titles(glow,titles*2,atlas=False)
    assert not d.same_titles(np.full_like(old,122),[(np.s_[:,:],np.full_like(old,120))],atlas=True)


def test_fresh_inventory_check_reuses_only_an_identical_title_and_checks_red_x_again(monkeypatch):
    import ui_header_detector as headers
    from play_runtime import guide_demonstrations as d
    raw=np.zeros((1152,1920,3),np.uint8)
    frame=raw[::2,::2].copy()
    box=(1310,19,420,66)
    check=Mock(return_value=SimpleNamespace(visible_panels={"inventory"},boxes={"inventory":box},scores={"inventory":.99}))
    monkeypatch.setattr(headers,"detect_ui_headers",check)
    monkeypatch.setattr(d.scene,"_has_inventory_grid_frame",lambda f:True)
    monkeypatch.setattr(d.scene,"_is_inventory_panel_open",lambda f:True)
    monkeypatch.setattr(d,"atlas_close",lambda f:None)
    monkeypatch.setattr(d.scene,"_stash_close",lambda f:None)
    monkeypatch.setattr(d.scene,"_close_button",lambda f,area:(942,34))
    monkeypatch.setattr(d.scene.panels,"_is_red_close_at",lambda *a,**kw:True)
    titles=[]
    assert d.inventory_close(raw,frame,titles)==(942,34)
    assert d.inventory_close(raw,frame,titles)==(942,34)
    assert check.call_count==1
    changed=raw.copy()
    changed[35,1510]=1
    assert d.inventory_close(changed,frame,titles) is None
    monkeypatch.setattr(d,"atlas_close",lambda f:(600,14))
    assert d.inventory_close(raw,frame,titles) is None
    monkeypatch.setattr(d,"atlas_close",lambda f:None)
    monkeypatch.setattr(d.scene.panels,"_is_red_close_at",lambda *a,**kw:False)
    assert d.inventory_close(raw,frame,titles) is None


def test_atlas_inspection_requires_world_and_a_safe_close_control(monkeypatch):
    import ui_header_detector as headers
    from play_runtime import guide_demonstrations as d, vision_atlas_mapping as atlas
    frame=np.zeros((576,960,3),np.uint8)
    title=SimpleNamespace(visible_panels={"world"},boxes={"world":(410,8,130,16)},scores={"world":.97})
    monkeypatch.setattr(d,"atlas_close",lambda f:(599,16))
    monkeypatch.setattr(atlas,"_detect_atlas_top_chrome",lambda *args:True)
    monkeypatch.setattr(d.scene.panels,"_is_red_close_at",lambda *args,**kw:True)
    monkeypatch.setattr(d.scene,"_is_inventory_panel_open",lambda f:False)
    monkeypatch.setattr(headers,"detect_ui_headers",lambda f:title)
    cache=[]
    assert d.confirm_atlas(frame,frame,titles=cache)
    shimmer=frame.copy()
    shimmer[14,411,0]=1
    shimmer[8,465,0]=1
    assert d.confirm_atlas(shimmer,shimmer,titles=cache)
    widespread=shimmer.copy()
    widespread[8,419:457]=1
    assert not d.confirm_atlas(widespread,widespread,titles=cache)
    shimmer[14,411,0]=2
    assert not d.confirm_atlas(shimmer,shimmer,titles=cache)
    different=frame.copy()
    different[14,440]=1
    assert not d.confirm_atlas(different,different,titles=cache)
    title.visible_panels={"world","inventory"}
    assert not d.confirm_atlas(frame,frame)
    title.visible_panels={"world"}
    monkeypatch.setattr(d.scene,"_confirmation_visible",lambda f:True)
    assert not d.confirm_atlas(frame,frame,titles=cache)


def test_atlas_close_reference_must_still_be_inside_the_same_red_x(monkeypatch):
    from play_runtime import guide_demonstrations as d
    from play_runtime import vision_atlas_mapping
    monkeypatch.setattr(vision_atlas_mapping,"_detect_atlas_top_chrome",lambda *args:True)
    frame=np.zeros((576,960,3),np.uint8)
    monkeypatch.setattr(d.scene,"_close_button",lambda f,b,**kw:(600,16))
    monkeypatch.setattr(d.scene.panels,"_is_red_close_at",lambda f,x,y,**kw:y==15)
    assert d.atlas_close(frame,(600,15))==(600,15)
    assert not d.atlas_close(frame,(598,15))
    assert not d.atlas_close(frame,(600,17))
    monkeypatch.setattr(d.scene,"_close_button",lambda f,b,**kw:None)
    assert not d.atlas_close(frame,(600,15))
