import numpy as np
import pytest

from play_runtime import roll_relock


@pytest.fixture
def relock(monkeypatch):
    def fake_same_title(bar, title):
        return np.array_equal(bar[2], title)

    monkeypatch.setattr(roll_relock, "same_title", fake_same_title)
    return roll_relock.RollRelock()


@pytest.fixture
def title():
    return np.array([[0, 255], [255, 0]], dtype=np.uint8)


def boss_box(title, **overrides):
    box = {
        "trackId": 7,
        "cursorBoss": True,
        "bossTitle": title.copy(),
        "aimX": 100,
        "aimY": 200,
        "confirmed": True,
        "misses": 0,
        "attackAllowed": True,
    }
    box.update(overrides)
    return box


def test_same_boss_changed_id(relock, title):
    old = boss_box(title)
    fresh = boss_box(title, trackId=42, aimX=720, aimY=480)
    relock.arm(old, 10.0)

    result = relock.prioritize([fresh], ("boss",80,title,None), 10.5)

    assert result is not None
    assert result is not fresh
    assert result["trackId"] == 42
    assert result["rollRelock"] is True
    assert "rollRelock" not in fresh
    assert np.array_equal(result["bossTitle"], title)
    assert result["bossTitle"] is not old["bossTitle"]


def test_no_stale_aim(relock, title):
    old = boss_box(title)
    relock.arm(old, 10.0)
    bar = ("boss",80,title,None)

    assert relock.prioritize([], bar, 10.1) is None

    incomplete = boss_box(title, markLocked=True)
    del incomplete["aimX"]
    assert relock.prioritize([incomplete], bar, 10.2) is None

    fresh = {
        "trackId": 99,
        "markLocked": True,
        "aimX": 900,
        "aimY": 600,
    }
    result = relock.prioritize([fresh], bar, 10.3)

    assert (result["aimX"], result["aimY"]) == (900, 600)
    assert np.array_equal(result["bossTitle"], title)
    assert "bossTitle" not in fresh


def test_hold_rejected(relock, title):
    relock.arm(boss_box(title), 0.0)
    hold = boss_box(title, source="boss_hold", markLocked=True)

    assert relock.prioritize([hold], ("boss",80,title,None), 0.5) is None


def test_mark_priority(relock, title):
    relock.arm(boss_box(title), 0.0)
    boxes = [
        boss_box(title, trackId=1, confirmed=False, largeBody=True, hits=2),
        boss_box(title, trackId=2),
        boss_box(title, trackId=3, outlineVerified=True),
        boss_box(title, trackId=4, markLocked=True),
    ]
    bar = ("boss",80,title,None)

    for expected in (4, 3, 2, 1):
        result = relock.prioritize(boxes, bar, 0.5)
        assert result["trackId"] == expected
        boxes.pop()


def test_changed_boss_clears(relock, title):
    relock.arm(boss_box(title), 0.0)
    other = 255 - title
    fresh = boss_box(title, markLocked=True)

    assert relock.prioritize([fresh], ("boss",80,other,None), 0.2) is None
    assert relock.prioritize([fresh], ("boss",80,title,None), 0.3) is None


def test_different_candidate_title_rejected(relock, title):
    relock.arm(boss_box(title), 0.0)
    wrong = boss_box(255 - title, markLocked=True)
    right = boss_box(title, trackId=8)

    result = relock.prioritize([wrong, right], ("boss",80,title,None), 0.5)

    assert result["trackId"] == 8


def test_title_alone_rejected(relock, title):
    relock.arm(boss_box(title), 0.0)
    fresh = boss_box(title, confirmed=False)

    assert relock.prioritize([fresh], ("boss",80,title,None), 0.5) is None


def test_normal_same_track(relock):
    old = {"trackId": 12, "cursorBoss": False, "aimX": 10, "aimY": 20}
    relock.arm(old, 1.0)
    wrong = {"trackId": 13, "aimX": 30, "aimY": 40}
    fresh = {"trackId": 12, "aimX": 50, "aimY": 60}

    assert relock.prioritize([wrong], None, 1.1) is None
    result = relock.prioritize([wrong, fresh], None, 1.2)

    assert result == {**fresh, "rollRelock": True}
    assert result is not fresh


@pytest.mark.parametrize("track_id", [-81, -1, 0, None])
def test_normal_invalid_track_rejected(relock, track_id):
    box = {"trackId": track_id, "cursorBoss": False, "aimX": 1, "aimY": 2}
    relock.arm(box, 0.0)

    assert relock.prioritize([box], None, 0.1) is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"misses": 1},
        {"attackAllowed": False},
        {"confirmed": False, "largeBody": True, "hits": 1},
    ],
)
def test_ineligible_box_rejected(relock, title, overrides):
    relock.arm(boss_box(title), 0.0)
    fresh = boss_box(title, **overrides)

    assert relock.prioritize([fresh], ("boss",80,title,None), 0.5) is None


def test_death_clears(relock, title):
    relock.arm(boss_box(title), 0.0)
    bar = ("boss",80,title,None)

    assert relock.prioritize([boss_box(title, dead=True)], bar, 0.1) is None
    assert relock.prioritize([boss_box(title)], bar, 0.2) is None


def test_alive_boss_relock_survives_failed_candidates(relock,title):
    relock.arm(boss_box(title),1.0)
    bar=("boss",80,title,None)
    for ts in range(2,20):
        assert relock.prioritize([],bar,ts) is None
        assert relock.waiting
    current=boss_box(title,trackId=45,aimX=678,aimY=111)
    assert relock.prioritize([current],bar,21)["aimX"] == 678
    assert relock.prioritize([current],None,24) is None
    assert not relock.waiting


def test_regular_track_still_expires(relock):
    box=dict(trackId=4,aimX=200,aimY=250)
    relock.arm(box,1.0)
    assert relock.prioritize([box],None,4.0) is None
    assert not relock.waiting


def test_missing_bar_does_not_bind(relock, title):
    relock.arm(boss_box(title), 0.0)
    fresh = boss_box(title, markLocked=True)

    assert relock.prioritize([fresh], None, 0.1) is None
    assert relock.prioritize([fresh], ("boss",80,title,None), 0.2) is not None


def test_clear(relock, title):
    relock.arm(boss_box(title), 0.0)
    relock.clear()

    assert relock.prioritize([boss_box(title)], ("boss",80,title,None), 0.1) is None


@pytest.mark.parametrize("outline",[False,True])
def test_roll_relock_requires_fresh_outline(tmp_path,monkeypatch,outline):
    import cv2
    from play_runtime import poe2_local_reflex_bot as bot
    from types import SimpleNamespace
    import numpy as np,time
    from unittest.mock import Mock
    for key in ("STOP_FLAG","PAUSE_FLAG","STREAM_STATUS_FILE","DEBUG_BOXES_FILE"):
        monkeypatch.setattr(bot,key,tmp_path/key)
    shot=dict(ok=True,imageWidth=960,imageHeight=576,cropWidth=960,cropHeight=576)
    frame=np.zeros((576,960,3),np.uint8)
    old=dict(kind="hp_bar",aimX=260,aimY=205,x=250,y=180,w=20,h=50,barPixels=30,trackId=7)
    title=np.full((11,352),255,np.uint8)
    old.update(rollRelock=True,confirmed=True,kind="motion",bossTitle=title,damageConfirmed=True)
    shot.update(cursorX=260,cursorY=205)
    if outline:
        cv2.ellipse(frame,(260,205),(24,35),0,0,360,(0,0,255),2)
    ts=time.time()
    bot.write_json_safe(bot.DEBUG_BOXES_FILE,dict(ts=ts,mode="COMBAT",activeAim=dict(x=260,y=205),boxes=[bot.img_box_to_screen_box(old,shot)]))
    monkeypatch.setattr(bot,"game_window_matches",lambda *a:True)
    monkeypatch.setattr(bot,"load_tools_state",lambda:dict(auto_attack=True))
    monkeypatch.setattr(bot,"check_all_modules_ready",lambda *a:(True,""))
    monkeypatch.setattr(bot,"capture_game_frame",lambda **kw:(shot,frame,frame,None))
    monkeypatch.setattr(bot,"_zones_for_frame",lambda *a:SimpleNamespace(forbidden=frame[:,:,0],waypoint_mask=None,waypoints=[]))
    monkeypatch.setattr(bot,"detect_attack_cues",lambda *a:[])
    monkeypatch.setattr(bot,"predict_attacks",lambda *a:None)
    monkeypatch.setattr(bot,"special_bar",lambda f:("boss",75,title,None))
    monkeypatch.setattr(bot,"estimate_background_shift_vec",lambda *a:(45,0,45))
    monkeypatch.setattr(bot,"aim_and_fire_target",lambda fn,x,y,**kw:fn("click",dict(x=x,y=y)))
    monkeypatch.setattr(bot,"call_worker",Mock(return_value=dict(ok=True)))
    monkeypatch.setattr(bot,"log_event",Mock())
    skills=Mock(slots={"RMB":"Ice_Shot"})
    skills.confirm.return_value=True
    result=bot.send_frame_input(shot,frame,(260,205),"RMB",old,ts,{},Mock(step=lambda f:{}),
                                SimpleNamespace(danger=None,patterns=[]),skills,"RMB",bot.IceVolley())
    if outline:
        assert result["ok"]
        assert bot.call_worker.call_args.args[0]=="ice_start"
    else:
        assert result["error"]=="NO_HOVER_OUTLINE"
        bot.call_worker.assert_not_called()

def test_click_step_retains_boss_hold(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import time
    from play_runtime import poe2_local_reflex_bot as bot
    for key in ("STOP_FLAG","PAUSE_FLAG","STREAM_STATUS_FILE","DEBUG_BOXES_FILE"):
        monkeypatch.setattr(bot,key,tmp_path/key)
    frame=np.zeros((576,960,3),np.uint8)
    shot=dict(ok=True,imageWidth=960,imageHeight=576,cropWidth=960,cropHeight=576)
    bar=("boss",78,np.full((11,352),255,np.uint8),None)
    volley=bot.IceVolley()
    ts=time.time()
    volley.start(dict(trackId=9,cursorBoss=True,bossTitle=bar[2]),(580,260),ts,epoch=17)
    point=(340,215)
    bot.write_json_safe(bot.DEBUG_BOXES_FILE,dict(ts=ts,mode="EVADE",bossPattern=dict(state="STEP",escapePoint=dict(x=340,y=215))))
    zones=SimpleNamespace(forbidden=frame[:,:,0],transit_blocked=frame[:,:,0],waypoint_mask=None,waypoints=[])
    analysis=SimpleNamespace(danger=object(),patterns=[],navigation=dict(originImg=(480,288),centeredTab=True))
    worker=Mock(return_value=dict(ok=True,iceHeld=True))
    for name,fn in dict(game_window_matches=lambda *a:True,load_tools_state=lambda:dict(auto_attack=True,auto_move=True),
            check_all_modules_ready=lambda *a:(True,""),capture_game_frame=lambda **kw:(shot,frame,frame,None),
            _zones_for_frame=lambda *a:zones,ground_label_at=lambda *a:False,_verify_escape=lambda *a:True,
            path_rejection=lambda *a:None,special_bar=lambda *a:bar,call_worker=worker,
            smooth_click=lambda fn,x,y,**kw:fn("click",dict(x=x,y=y,button="left"))).items():
        monkeypatch.setattr(bot,name,fn)
    reply=bot.send_frame_input(shot,frame,point,"evade_step",None,ts,{},Mock(step=lambda f:{}),analysis,volley=volley)
    assert reply["ok"] and volley.active and volley.locked
    assert worker.call_count==1 and worker.call_args.args[0]=="ice_step"
    assert worker.call_args.args[1]["iceEpoch"]==17


def test_roll_again_renews_only_the_same_live_boss(relock,title):
    relock.arm(boss_box(title),1.0)
    bar=("boss",90,title,None)
    assert relock.rolled_again(bar,3.5)
    assert relock.prioritize([boss_box(title)],bar,5.0)["rollRelock"]
    assert not relock.rolled_again(("boss",90,255-title,None),5.1)
    assert not relock.waiting
    relock.arm(boss_box(title),6.0)
    assert not relock.rolled_again(bar,9.1)
    assert not relock.waiting
    relock.arm(boss_box(title),10.0)
    assert not relock.rolled_again(("boss",0,title,None),10.5)
    assert not relock.waiting
