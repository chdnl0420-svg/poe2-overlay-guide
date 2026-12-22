from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from play_runtime import panels, poe2_local_reflex_bot as bot
from play_runtime.computer import GameComputer
from play_runtime.live import accidental_waypoint


def test_recent_auto_move_only():
    app=SimpleNamespace(manual=False,stop=Event(),storage=None,inventory_opened=False,
                        passive_open=False,cards=[],farm_hover=None)
    agent=dict(mode="UI_OPEN_SAFE_PAUSE",running=True,uiAutoMoveAt=10)
    info=dict(supervisorMode="local")
    assert accidental_waypoint(app,agent,info,10,11)
    assert not accidental_waypoint(app,agent,info,10,14)
    assert not accidental_waypoint(app,agent,info,None,11)
    for key in ("farmDestination","pendingTownTask","travel","waypoint"):
        assert not accidental_waypoint(app,agent,{**info,key:True},10,11)
    for key in ("storage","manual","farm_hover"):
        setattr(app,key,True)
        assert not accidental_waypoint(app,agent,info,10,11)
        setattr(app,key,False)
    app.stop.set()
    assert not accidental_waypoint(app,agent,info,10,11)


@pytest.mark.parametrize("name",["waypoint","checkpoint"])
def test_sign_and_pad_from_same_frame(monkeypatch,name):
    feature=np.random.default_rng(3).integers(0,255,(12,24),dtype=np.uint8)
    monkeypatch.setattr(bot,"_label_features",lambda:{name:feature})
    frame=np.zeros((576,960,3),np.uint8)
    frame[160:172,300:324]=feature[:,:,None]
    assert bot.waypoint_destination(frame,(312,166))
    assert bot.waypoint_destination(frame,(312,246))
    assert not bot.waypoint_destination(frame,(650,246))
    frame[230:260,635:665]=(255,90,0)
    assert bot.waypoint_destination(frame,(650,246))
    monkeypatch.setattr(bot,"call_worker",lambda *args:pytest.fail("unexpected worker input"))
    reply=bot.send_frame_input({},frame,(650,246),"move",None,0,{},None,
                               SimpleNamespace(navigation={}),fast_verified_move=True,move_hold=True)
    assert reply["error"]=="FORBIDDEN_POINT"


@pytest.mark.parametrize("match",[(21,42,425,542,3),(24,40,443,512,4),None])
def test_waypoint_title_fallback(monkeypatch,match):
    import ui_header_detector
    from play_runtime import poe2_quest_goal_matcher as matcher
    frame=np.zeros((576,960,3),dtype=np.uint8)
    calls=[]

    def recognize(crop,*,upscale):
        y,x=divmod((crop.ctypes.data-frame.ctypes.data)//3,960)
        key=(y,y+crop.shape[0],x,x+crop.shape[1],upscale)
        calls.append(key)
        return [{"text":"순간이동" if key==match else "순간이등"}]

    monkeypatch.setattr(matcher,"PersistentWinRtOcr",lambda lang:
                        SimpleNamespace(recognize_bgr=recognize,close=lambda:None))
    monkeypatch.setattr(panels,"close_point",lambda f,x,y:(x,y)==(612,32))
    monkeypatch.setattr(ui_header_detector,"detect_ui_headers",
                        lambda f:SimpleNamespace(visible_panels={"waypoint"}))
    assert panels.waypoint_map(frame)==(match is not None)
    calls.clear()
    assert not panels.checkpoint_map(frame)
    assert all(key[:4]==(25,42,415,546) for key in calls)


def test_unrelated_panel(monkeypatch):
    import ui_header_detector
    monkeypatch.setattr(panels,"_map_title",lambda frame,title:title=="순간이동")
    monkeypatch.setattr(ui_header_detector,"detect_ui_headers",
                        lambda frame:SimpleNamespace(visible_panels={"inventory"}))
    assert not panels.waypoint_map(object())


@pytest.mark.parametrize("case",["ok","changed","stop","not_ready","travel"])
def test_exact_close_rechecks_before_click(monkeypatch,case):
    app=SimpleNamespace(stop=Event(),manual=False,review_until=0,ready=lambda:True)
    shot=dict(gameHwnd=1,imageWidth=960,imageHeight=576,cropWidth=960,cropHeight=576)
    calls=[]
    def capture():
        if case=="stop":
            app.stop.set()
        if case=="not_ready":
            app.ready=lambda:False
        return shot,case!="changed"
    app.capture=capture
    monkeypatch.setattr(panels,"waypoint_map",bool)
    monkeypatch.setattr(bot,"game_window_matches",lambda shot:True)
    monkeypatch.setattr(bot,"_LAST_CURSOR_XY",None)
    monkeypatch.setattr(bot,"call_worker",lambda name,args:calls.append((name,args)) or {"ok":True})
    ok=GameComputer.close_accidental_waypoint(app,shot,True,lambda:case!="travel" or not calls)
    assert ok==(case=="ok")
    assert [(p["x"],p["y"]) for n,p in calls if n=="click"]==([(612,32)] if ok else [])


@pytest.mark.parametrize("case", ["prior","other","travel","manual","move","expired","inactive","switch","order","menu"])
def test_initial_waypoint_once(monkeypatch,tmp_path,case):
    import queue
    from play_runtime import live
    monkeypatch.setattr(live,"log_event",lambda *args:None)
    client=live.Live.__new__(live.Live)
    client.root=tmp_path
    client.messages=queue.Queue()
    client.stop=Event()
    client.connected=case!="inactive"
    client.sessions=1
    client.order=SimpleNamespace(stage=None)
    client._startup_until=live.time.monotonic()+(-1 if case=="expired" else 30)
    app=client.computer=SimpleNamespace(manual=case=="manual",stop=client.stop,storage=None,
        inventory_opened=False,passive_open=False,cards=[],farm_hover=None,ready=lambda:True)
    agent=dict(mode="MOVE" if case=="move" else "UI_OPEN_SAFE_PAUSE",running=True)
    info=dict(supervisorMode="local",travel=case=="travel",menu=case=="menu")
    order=dict(stage="bought" if case=="order" else None)
    monkeypatch.setattr(live,"read",lambda path:{"reflex_bot_status.json":agent,
        "continuous_stream_status.json":info,"boot_order.json":order}[path.name])
    calls=[]
    def close(shot,frame,eligible):
        if case=="switch":
            app.manual=True
        if eligible():
            calls.append(shot)
            return True
        return False
    app.close_accidental_waypoint=close
    monkeypatch.setattr(panels,"waypoint_map",bool)
    for frame in (case!="other",True):
        startup=client._startup_allowed(agent,order,None)
        if startup:
            client._try_startup_waypoint("shot",frame)
        app.manual=False
        agent["mode"]="UI_OPEN_SAFE_PAUSE"
        info.clear()
        info.update(supervisorMode="local")
        order.clear()
    assert calls==(["shot"] if case=="prior" else [])


@pytest.mark.parametrize("event",["move_start",None])
def test_move_survives_loading_and_ui_flicker(event):
    stats={}
    bot.recent_move(stats,10,reply=dict(ok=True,moveHoldAction=event),ordinary=True,
                    point=(490,302),origin=(480,270),zone="field",instance="a")
    bot.recent_move(stats,10.1)  # LOADING before first UI pause
    bot.recent_move(stats,10.2,reply=dict(ok=False))
    bot.recent_move(stats,10.3,ui=True)
    bot.recent_move(stats,10.4,reply=dict(ok=True,moveHoldAction="move_keep"))
    bot.recent_move(stats,10.5)  # MODULES_NOT_READY
    assert stats["uiAutoMoveAt"]==10
    bot.recent_move(stats,10.6,ui=True)
    assert stats["autoMove"]["uiAt"]==10.3
    for kwargs in (dict(zone="other"),dict(instance="b"),dict(clear=True),dict(reply=dict(ok=True))):
        copy=stats.copy()
        bot.recent_move(copy,11,**kwargs)
        assert copy["uiAutoMoveAt"] is None
    bot.recent_move(stats,13.01,ui=True)
    assert stats["autoMove"] is None


def test_new_waypoint_after_bag_check(monkeypatch,tmp_path):
    import queue
    from play_runtime import live, farm_travel
    client=live.Live.__new__(live.Live)
    client.root=tmp_path
    client.messages=queue.Queue()
    client.stop=Event()
    client.order=SimpleNamespace(stage=None)
    moved=live.time.time()
    agent=dict(mode="LOADING_SAFE_PAUSE",running=True,uiAutoMoveAt=moved)
    monkeypatch.setattr(live,"read",lambda path:{"reflex_bot_status.json":agent,
        "continuous_stream_status.json":dict(supervisorMode="local")}.get(path.name,{}))
    monkeypatch.setattr(live,"log_event",lambda *args:None)
    monkeypatch.setattr(farm_travel,"sync_portal",lambda *args:None)
    monkeypatch.setattr(panels,"waypoint_layout",bool)
    calls=[]
    def close(shot,frame,eligible,consume):
        assert eligible()
        consume()
        calls.append(shot)
        return True
    app=client.computer=SimpleNamespace(manual=False,stop=client.stop,storage=None,
        inventory_opened=True,passive_open=False,cards=[],farm_hover=None,ready=lambda:True,
        capture=lambda:("shot",False),close_accidental_waypoint=close)
    client.tick(None)
    app.capture=lambda:("shot",True)
    agent["mode"]="MODULES_NOT_READY_PAUSE"
    client.tick(None)
    assert not calls
    app.inventory_opened=False
    client.tick(None)
    assert calls==["shot"] and client._seen_move==moved


def test_detour_only_blocks_recent_direction(monkeypatch):
    analysis=SimpleNamespace(navigation=dict(originImg=(300,200)))
    block=dict(closed=10,origin=(100,100),point=(140,100))
    monkeypatch.setattr(bot,"safe_move_point",lambda a,p:p[1]<200)
    assert bot.waypoint_detour(analysis,(380,200),block,11)[1]<200
    assert bot.waypoint_detour(analysis,(300,120),block,11)==(300,120)
    assert bot.waypoint_detour(analysis,(380,200),block,19)==(380,200)
