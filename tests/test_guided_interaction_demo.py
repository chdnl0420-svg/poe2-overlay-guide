import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest


def test_demo_scope_has_no_free_input_and_requires_a_new_request(monkeypatch, tmp_path):
    from play_runtime import input_options as ctl, guide_control
    assert set(guide_control.DEMO_STEPS) == {"point_stash", "open_stash", "point_close", "close_stash"}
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
    from play_runtime.guide_demonstrations import personal_label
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
    monkeypatch.setattr(d,"observed",lambda r,raw,t,c:(d.scene.Scene("hideout",frame=raw),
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
