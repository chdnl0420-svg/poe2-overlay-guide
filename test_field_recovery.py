from play_runtime import poe2_local_reflex_bot as bot
from play_runtime.inventory import classify

def test_reacquire_only_unambiguous_matching_bar():
    old=dict(kind="hp_bar",aimX=260,aimY=205,x=250,y=180,w=20,h=50,barPixels=30)
    moved=dict(old,aimX=315,x=305)
    assert bot.reacquire_bar(old,[moved],(45,0))==moved
    assert bot.reacquire_bar(old,[moved,dict(moved,aimX=319)],(45,0)) is None
    assert bot.reacquire_bar(old,[moved],(-45,0)) is None
    assert bot.reacquire_bar(old,[dict(moved,barPixels=11)],(45,0)) is None
    assert bot.reacquire_bar(dict(old,kind="motion"),[moved],(45,0)) is None

def test_looted_rare_sale_except_jewels(tmp_path):
    def item(slot,mods="최대 생명력 +100",rarity="희귀"):
        return f"아이템 종류: {slot}\n희귀도: {rarity}\n비범한 물건\n--------\n아이템 레벨: 34\n--------\n{mods}"
    for slot in ("장화","목걸이","반지","활","화살통"):
        assert classify(item(slot)).action=="review"
    for slot in ("주얼","심연 주얼","Jewels","스킬 젬","퀘스트 아이템"):
        assert classify(item(slot)).action!="review"
    assert classify(item("장갑","미확인")).action!="review"
    assert classify(item("장갑",rarity="고유")).action=="stash"
    for rarity in ("일반","마법","희귀","Normal","Magic","Rare"):
        assert classify(item("장갑",rarity=rarity)).action=="review"
        assert classify(item("주얼",rarity=rarity)).action=="stash"
    for rarity in ("고유","Unique"):
        assert classify(item("장갑",rarity=rarity)).action=="stash"
        assert classify(item("주얼",rarity=rarity)).action=="stash"
    assert classify(item("주얼")).action=="stash"

def test_verified_rare_starts_merchant_route_before_full(tmp_path,monkeypatch):
    from play_runtime import computer as c
    import threading,numpy as np
    app=c.GameComputer(tmp_path,threading.Event())
    app.gear_reference=np.zeros((576,960,3),np.uint8)
    app.gear_reference[322:345,625:645]=120
    monkeypatch.setattr(c,"find_poe2_log_path",lambda:None)
    monkeypatch.setattr(c,"read_latest_zone_from_log",lambda path:"field")
    app.begin_storage()
    assert not app.storage
    app.rare_sale_due=True
    app.begin_storage()
    assert app.storage=="town_portal" and not app.requested_stash and app.cleanup_authorized


def test_all_jewels_are_kept():
    def jewel(mods,rarity="마법"):
        return f"아이템 종류: 주얼\n희귀도: {rarity}\n푸른 주얼\n--------\n아이템 레벨: 34\n--------\n{mods}"
    bad="소환수 피해 12% 증가\n시전 속도 3% 증가"
    assert classify(jewel(bad)).action=="stash"
    assert classify(jewel(bad,"희귀")).action=="stash"
    assert classify(jewel(bad,"고유")).action=="stash"
    for useful in ("냉기 피해 10% 증가","투사체 피해 8% 증가","화염 저항 +7%","공격 속도 5% 증가","최대 생명력 +12","미확인","해석 불가"):
        assert classify(jewel(bad+"\n"+useful)).action=="stash"

def test_jewel_loot_exempts_only_jewels_from_blue_filter():
    from play_runtime.live import category
    for hint in ("파랑","노랑","흰색","주황"):
        assert category(hint,"심연 주얼")=="jewel"
        assert category(hint,"에메랄드")=="jewel"
    assert not category("파랑","루비 반지")
    assert not category("파랑","마법 장갑")

def test_recover_pending_gear_after_update(tmp_path,monkeypatch):
    from play_runtime import computer as c
    import threading,numpy as np
    app=c.GameComputer(tmp_path,threading.Event())
    app.gold_check=True
    bag=np.zeros((576,960,3),np.uint8)
    bag[324:375,625:675]=145
    monkeypatch.setattr(c,"find_poe2_log_path",lambda:None)
    monkeypatch.setattr(c,"read_latest_zone_from_log",lambda path:"field")
    app.complete_bag_check(bag,bag,"field")
    assert app.storage=="town_portal"
    app.storage=None
    app.complete_bag_check(bag,bag,"field")
    assert not app.storage


def test_charge_changes_do_not_hide_real_slot_changes():
    from play_runtime.panels import same_gear
    import numpy as np
    base=np.zeros((576,960,3),np.uint8)
    for x,ch in ((718,2),(851,0)):
        base[257:308,x-11:x+11]=90
        base[270:305,x-7:x+7]=0
        base[270:305,x-7:x+7,ch]=180
    used=base.copy()
    used[270:287,711:725]=0
    used[270:295,844:858]=0
    assert same_gear(base,used)
    used[257:308,707:729]=0
    assert not same_gear(base,used)
    changed=base.copy()
    changed[208:231,698:732]=128
    assert not same_gear(base,changed)


def test_local_recovery_requires_verified_bag_and_matching_hold(tmp_path,monkeypatch):
    import queue,threading,cv2,numpy as np
    from unittest.mock import Mock
    from play_runtime.live import Live
    client=Live(tmp_path,threading.Event(),queue.Queue())
    app=client.computer
    app.manual=True
    app.finish_bag_review=Mock(return_value={"ok":True})
    app.field_bag_hold=lambda:True
    client.tick(None)
    app.finish_bag_review.assert_not_called()
    client.order_next=0
    cv2.imwrite(str(tmp_path/"verified_bag.png"),np.zeros((576,960,3),np.uint8))
    app.field_bag_hold=lambda:False
    client.tick(None)
    app.finish_bag_review.assert_not_called()
    app.field_bag_hold=lambda:True
    client.tick(None)
    app.finish_bag_review.assert_called_once_with(True)


def test_reaim_updates_overlay_before_one_verified_attack(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import numpy as np,time
    from unittest.mock import Mock
    for key in ("STOP_FLAG","PAUSE_FLAG","STREAM_STATUS_FILE","DEBUG_BOXES_FILE"):
        monkeypatch.setattr(bot,key,tmp_path/key)
    shot=dict(ok=True,imageWidth=960,imageHeight=576,cropWidth=960,cropHeight=576)
    frame=np.zeros((576,960,3),np.uint8)
    old=dict(kind="hp_bar",aimX=260,aimY=205,x=250,y=180,w=20,h=50,barPixels=30,trackId=7)
    moved=dict(old,aimX=315,x=305)
    ts=time.time()
    bot.write_json_safe(bot.DEBUG_BOXES_FILE,dict(ts=ts,mode="COMBAT",boxes=[bot.img_box_to_screen_box(old,shot)]))
    monkeypatch.setattr(bot,"game_window_matches",lambda *a:True)
    monkeypatch.setattr(bot,"load_tools_state",lambda:dict(auto_attack=True))
    monkeypatch.setattr(bot,"check_all_modules_ready",lambda *a:(True,""))
    monkeypatch.setattr(bot,"capture_game_frame",lambda **kw:(shot,frame,frame,None))
    monkeypatch.setattr(bot,"_zones_for_frame",lambda *a:SimpleNamespace(forbidden=frame[:,:,0],waypoint_mask=None,waypoints=[]))
    monkeypatch.setattr(bot,"detect_attack_cues",lambda *a:[])
    monkeypatch.setattr(bot,"predict_attacks",lambda *a:None)
    monkeypatch.setattr(bot,"detect_monsters_with_boxes_bgr",lambda *a,**kw:([],[moved]))
    monkeypatch.setattr(bot,"estimate_background_shift_vec",lambda *a:(45,0,45))
    monkeypatch.setattr(bot,"aim_and_fire_target",lambda fn,x,y,**kw:fn("click",dict(x=x,y=y)))
    monkeypatch.setattr(bot,"call_worker",Mock(return_value=dict(ok=True)))
    monkeypatch.setattr(bot,"log_event",Mock())
    result=bot.send_frame_input(shot,frame,(260,205),"RMB",old,ts,{},Mock(step=lambda f:{}),SimpleNamespace(danger=None,patterns=[]))
    x,y=result["correctedAim"]
    assert 305<x<325 and 180<y<230
    bot.call_worker.assert_called_once_with("click",dict(x=x,y=y))


def test_stash_ocr_when_clipboard_verification_fails(tmp_path,monkeypatch):
    from play_runtime import computer as c
    import ui_header_detector as ui
    from unittest.mock import Mock
    import threading,numpy as np,cv2
    app=c.GameComputer(tmp_path,threading.Event())
    app.storage="deposit"
    frame=np.zeros((576,960,3),np.uint8)
    frame[322:345,625:645]=150
    app.gear_reference=frame
    app.capture=lambda:({"gameHwnd":5},frame)
    app.ready=lambda:True
    app.stop.wait=lambda t:False
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState({"inventory","stash"}))
    monkeypatch.setattr(c,"stash_title",lambda f:"stash")
    monkeypatch.setattr(c.bot,"game_window_matches",lambda s:True)
    monkeypatch.setattr(c.bot,"smooth_move_cursor",lambda fn,x,y,**kw:(x,y))
    path=str(tmp_path/"tooltip.png")
    cv2.imwrite(path,frame)
    monkeypatch.setattr(c.bot,"call_worker",Mock(side_effect=[dict(ok=False,error="BAG_OWNER_MISMATCH"),dict(ok=True,path=path)]))
    monkeypatch.setattr(c,"passive_text",lambda img:[dict(text="주얼")])
    assert app.local_tab(frame,(0,0))=="창고"

def test_ownerless_copy_requires_two_matching_new_samples():
    from pathlib import Path
    code=Path("play_runtime/game_worker.ps1").read_text(encoding="utf-8-sig")
    assert "owner != 0 && owner != pid" in code
    assert "BAG_COPY_UNCONFIRMED" in code and "confirmed != text" in code


def test_open_vendor_ocr_fallback_and_dialog_trade(monkeypatch,tmp_path):
    import numpy as np,threading,cv2
    from unittest.mock import Mock
    from play_runtime import inventory,computer as c
    import ui_header_detector as ui
    f=np.full((576,960,3),95,np.uint8)
    # Dark nameplate strip around OCR vendor text "자르카"
    f[200:222,740:800]=(18,18,18)
    f[206:216,748:792]=(210,190,130)
    rng=np.random.default_rng(9)
    blank=rng.integers(10,200,(12,34),np.uint8)
    monkeypatch.setattr(inventory,"_label_features",lambda:{"hood":blank,"zarka":blank,"zarkamap":blank})
    monkeypatch.setattr(inventory,"passive_text",lambda patch:[dict(text="자르카",x=706,y=149,w=36,h=13)])
    assert inventory.npc_point(f,"open_vendor","모래에 휩쓸린 습지",True)==(764,210)
    # Dialog trade menu detection
    dialog=np.full((576,960,3),22,np.uint8)
    monkeypatch.setattr(inventory,"passive_text",lambda patch:[dict(text="아이템 구매 및 판매",x=120,y=180,w=120,h=14)])
    assert inventory.vendor_dialog_trade(dialog,"모래에 휩쓸린 습지")==(430,357)
    # Protected newly swapped gear must never be classified as review/sell
    for name in ("고통의 밑창","마엘스트롬 손아귀","으스스한 관절","피의 손가락","굴착자","솔 구원","마음의 올가미","룬 문자 고삐"):
        raw=f"아이템 종류: 반지\n희귀도: 희귀\n{name}\n--------\n아이템 레벨: 34\n--------\n화염 저항 +10%"
        assert classify(raw).action=="stash",name
    # Computer offers vendor_trade when dialog menu is open instead of closing vendor
    app=c.GameComputer(tmp_path,threading.Event())
    app.storage="open_vendor"
    app.in_camp=True
    app.next_service=app.failures=0
    app.ready=lambda:True
    monkeypatch.setattr(ui,"detect_ui_headers",lambda *a:ui.UiHeaderState(set()))
    monkeypatch.setattr(c,"log_event",Mock())
    assert app.service_prompt(dialog,10,"모래에 휩쓸린 습지")
    assert list(app.service_cards.values())==[("vendor_trade",(430,357))]


def test_open_vendor_approaches_camp_before_skipping(monkeypatch,tmp_path):
    import numpy as np,threading
    from unittest.mock import Mock
    from play_runtime import inventory,computer as c
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    app.storage="open_vendor"
    app.in_camp=True
    app.safe_field=lambda *a:True
    app.failures=1
    app.next_service=0
    f=np.full((576,960,3),80,np.uint8)
    monkeypatch.setattr(ui,"detect_ui_headers",lambda *a:ui.UiHeaderState(set()))
    monkeypatch.setattr(inventory,"vendor_dialog_trade",lambda *a:None)
    monkeypatch.setattr(inventory,"vendor_exit",lambda *a:None)
    monkeypatch.setattr(inventory,"hood_exit",lambda *a:None)
    monkeypatch.setattr(inventory,"npc_point",lambda *a:None)
    monkeypatch.setattr(c,"log_event",Mock())
    assert app.service_prompt(f,10,"모래에 휩쓸린 습지")
    assert list(app.service_cards.values())==[("vendor_approach",None)]
    app.vendor_approached=True
    app.failures=4
    app.next_service=0
    assert app.service_prompt(f,12,"모래에 휩쓸린 습지") is None
    assert app.storage=="open_stash"


def test_story_zone_gold_farming_does_not_force_reset_and_live_skips_60s_bag_spam(tmp_path,monkeypatch):
    import queue,threading
    from unittest.mock import Mock
    from play_runtime.controller import FallbackFarmTracker
    from play_runtime.live import Live
    farm=FallbackFarmTracker()
    assert farm.gold_update("모래에 휩쓸린 습지",10500,3590,allow_reset=False)=="start"
    farm.update_progress("모래에 휩쓸린 습지",0,mode="MOVE",detected_monsters=0,has_frontier=True)
    farm.update_progress("모래에 휩쓸린 습지",1500,mode="MOVE",detected_monsters=0,has_frontier=True)
    assert not farm.instance_reset_needed
    client=Live(tmp_path,threading.Event(),queue.Queue())
    client.gold_target=10500
    client.computer.verified_gold=3590
    client.computer.cleanup_checked=True
    client.gold_next=0
    client.computer.inspect=Mock(return_value=None)
    client.tick("frame")
    assert client.computer.cleanup_checked is True


def test_field_travel_hold_recovers_and_reset_defers_in_field(tmp_path,monkeypatch):
    import json,numpy as np,threading,time
    from datetime import datetime,timezone,timedelta
    from unittest.mock import Mock
    from play_runtime import computer as c,farm_travel as ft
    import ui_header_detector as ui
    kst=timezone(timedelta(hours=9))
    flag=tmp_path/"panel_hold.flag"
    flag.touch()
    stamp=datetime.fromtimestamp(flag.stat().st_mtime,kst).isoformat()
    (tmp_path/"session.jsonl").write_text(
        json.dumps({"time":stamp,"event":"bag_blocked","reason":"반복 사냥 이동 조건을 확인하지 못해 입력을 중단했습니다."})+"\n",
        encoding="utf-8",
    )
    app=c.GameComputer(tmp_path,threading.Event())
    app.manual=True
    app.ready=lambda:True
    f=np.zeros((576,960,3),np.uint8)
    app.capture=lambda:({},f)
    monkeypatch.setattr(ui,"detect_ui_headers",lambda *a:ui.UiHeaderState(set()))
    monkeypatch.setattr(c.bot,"is_active_ingame_hud_bgr",lambda *a:True)
    monkeypatch.setattr(c,"log_event",Mock())
    assert app.field_travel_hold()
    assert app.recover_field_travel_hold()["ok"] and not app.manual and not flag.exists()
    # local_reset backs off in field instead of calling block_storage
    app.farm_next=0
    app.travel_failures=2
    app.block_storage=Mock()
    monkeypatch.setattr(ft,"read",lambda *a:{"mode":"MOVE","detectedMonsters":0,"currentZone":"모래에 휩쓸린 습지"})
    monkeypatch.setattr(ft,"passive_text",lambda *a:[])
    monkeypatch.setattr(ft,"waypoint_name",lambda *a:None)
    monkeypatch.setattr(ft,"service_label",lambda *a:(400,200))
    monkeypatch.setattr(ft,"step",lambda *a:{"ok":False})
    monkeypatch.setattr(ft,"log_event",Mock())
    assert ft.local_reset(app,{"farmDestination":"모래에 휩쓸린 습지"},time.monotonic())
    app.block_storage.assert_not_called()
    assert app.travel_failures==0


def test_reacquire_bar_pack_and_hp_orb_ignores_es_overlay():
    import numpy as np
    old=dict(kind="hp_bar",aimX=260,aimY=205,x=250,y=180,w=24,h=50,barPixels=30)
    best=dict(old,aimX=268,x=256,barPixels=26)
    other=dict(old,aimX=295,x=283,barPixels=28)
    assert bot.reacquire_bar(old,[other,best],(0,0))==best
    # Full red globe with right-edge cyan ES crescent must read near 1.0 and stay flat as ES changes
    f0=np.zeros((576,960,3),np.uint8)
    f0[474:556,28:96]=(12,18,195)
    f1=f0.copy()
    f1[476:554,82:96]=(220,190,70)
    r0,_=bot.estimate_hp_mp_ratio_bgr(f0)
    r1,_=bot.estimate_hp_mp_ratio_bgr(f1)
    assert r0>=0.98 and abs(r0-r1)<0.01


def test_bag_copy_timeout_retries_once_and_does_not_block_adjacent_cell(tmp_path,monkeypatch):
    import threading,numpy as np
    from unittest.mock import Mock
    from play_runtime import computer as c,inventory
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    app.storage="review"
    app.in_camp=True
    app.ready=lambda:True
    app.stop.wait=lambda *a:False
    frame=np.zeros((576,960,3),np.uint8)
    frame[321:345,624:646]=120
    frame[321:345,651:673]=120
    app.gear_reference=frame.copy()
    app.capture=lambda:({"imageWidth":960,"imageHeight":576,"cropWidth":960,"cropHeight":576},frame.copy())
    monkeypatch.setattr(ui,"detect_ui_headers",lambda *a:ui.UiHeaderState({"inventory"}))
    monkeypatch.setattr(inventory,"vendor_open",lambda *a:True)
    monkeypatch.setattr(c.bot,"game_window_matches",lambda *a:True)
    monkeypatch.setattr(c.bot,"smooth_move_cursor",lambda fn,x,y,**kw:(x,y))
    monkeypatch.setattr(c,"log_event",Mock())
    worker=Mock(side_effect=[{"ok":False,"error":"BAG_COPY_TIMEOUT"},{"ok":True,"item":item_text()}])
    monkeypatch.setattr(c.bot,"call_worker",worker)
    assert app.read_cell(frame,(0,0))==item_text()
    assert worker.call_count==2
    # Persistent timeout during sell_cell leaves keep_cells[point]=None so adjacent cell still sells
    app.keep_cells={}
    app.candidate=((0,0),item_text())
    monkeypatch.setattr(app,"merchant_gold",lambda *a:3613)
    monkeypatch.setattr(c,"read_latest_zone_from_log",lambda *a:"모래에 휩쓸린 습지")
    monkeypatch.setattr(c,"find_poe2_log_path",lambda:None)
    monkeypatch.setattr(c.bot,"call_worker",Mock(return_value={"ok":False,"error":"BAG_COPY_TIMEOUT"}))
    app.storage_action("sell",frame,(0,0))
    assert app.keep_cells[(0,0)] is None
    assert item_text() not in app.keep_cells.values()


def item_text():
    return "아이템 종류: 투구\n희귀도: 일반\n평범한 투구\n--------\n아이템 레벨: 30\n--------\n방어도: 10"


def test_send_local_task_allows_gold_goal_and_blocks_stop(tmp_path):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from overlay_ui import Poe2OverlayWindow
    chat=Mock()
    chat.session.is_alive.return_value=True
    chat.session.live.connected=True
    owner=SimpleNamespace(_quitting=False,play_chat=chat)
    assert Poe2OverlayWindow._handle_play_command(owner,"send_local_task",{"message":"골드 목표 10500"})=={"state":"queued"}
    chat.send.assert_called_once_with("골드 목표 10500")
    assert "error" in Poe2OverlayWindow._handle_play_command(owner,"send_local_task",{"message":"골드 목표 10500 삭제"})
    assert "error" in Poe2OverlayWindow._handle_play_command(owner,"send_local_task",{"message":"정지"})


def _setup_move_input(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from unittest.mock import Mock
    for key in ("STOP_FLAG","PAUSE_FLAG","STREAM_STATUS_FILE","DEBUG_BOXES_FILE"):
        monkeypatch.setattr(bot,key,tmp_path/key)
    shot=dict(ok=True,imageWidth=960,imageHeight=576,cropWidth=960,cropHeight=576)
    frame=np.full((576,960,3),90,np.uint8)
    zero=np.zeros((576,960),np.uint8)
    monkeypatch.setattr(bot,"game_window_matches",lambda *a:True)
    monkeypatch.setattr(bot,"load_tools_state",lambda:dict(auto_move=True))
    monkeypatch.setattr(bot,"check_all_modules_ready",lambda *a:(True,""))
    monkeypatch.setattr(bot,"capture_game_frame",lambda **kw:(shot,frame,frame,None))
    monkeypatch.setattr(bot,"_zones_for_frame",lambda *a:SimpleNamespace(
        forbidden=zero,transit_blocked=zero,waypoint_mask=None,waypoints=[]))
    monkeypatch.setattr(bot,"ground_label_at",lambda *a:False)
    monkeypatch.setattr(bot,"detect_attack_cues",lambda *a:[])
    monkeypatch.setattr(bot,"predict_attacks",lambda *a:None)
    monkeypatch.setattr(bot,"extract_tab_fog_bgr",lambda roi,w:np.zeros(roi.shape[:2],np.uint8))
    monkeypatch.setattr(bot,"smooth_click",lambda fn,x,y,**kw:fn("click",dict(x=x,y=y,button="left",holdMs=30)))
    monkeypatch.setattr(bot,"call_worker",Mock(return_value=dict(ok=True)))
    monkeypatch.setattr(bot,"log_event",Mock())
    goal={"currentZone":"모래에 휩쓸린 습지"}
    quest=Mock(step=lambda f:{"currentZone":"모래에 휩쓸린 습지","zoneChanged":False})
    analysis=SimpleNamespace(danger=None,patterns=[],navigation={"originImg":(480,288),"centeredTab":True,"mapScale":0.25})
    return shot,frame,goal,quest,analysis


def test_send_frame_input_move_clears_origin_marker_radius_only(tmp_path,monkeypatch):
    import numpy as np,time
    shot,frame,goal,quest,analysis=_setup_move_input(tmp_path,monkeypatch)
    wall_offset={"px":6}
    def fake_walls(roi,rx0,ry0,w,h):
        mask=np.zeros(roi.shape[:2],np.uint8)
        mask[288-ry0,480+wall_offset["px"]-rx0]=255
        return mask,1
    monkeypatch.setattr(bot,"extract_tab_minimap_walls_bgr",fake_walls)
    ts=time.time()
    bot.write_json_safe(bot.DEBUG_BOXES_FILE,dict(ts=ts,mode="MOVE",boxes=[]))
    ok_reply=bot.send_frame_input(shot,frame,(600,288),"move",None,ts,goal,quest,analysis)
    assert ok_reply.get("ok") is True and ok_reply.get("error")!="PATH_BLOCKED"
    wall_offset["px"]=14
    blocked_reply=bot.send_frame_input(shot,frame,(600,288),"move",None,ts,goal,quest,analysis)
    assert blocked_reply=={"ok":False,"error":"PATH_BLOCKED","observedOrigin":(480,288)}


def test_send_frame_input_move_stale_frame_window_and_ts_match(tmp_path,monkeypatch):
    import numpy as np
    shot,frame,goal,quest,analysis=_setup_move_input(tmp_path,monkeypatch)
    monkeypatch.setattr(bot,"extract_tab_minimap_walls_bgr",lambda roi,*a:(np.zeros(roi.shape[:2],np.uint8),0))
    now={"t":1000.0}
    monkeypatch.setattr(bot.time,"time",lambda:now["t"])
    publish_ts=998.8
    bot.write_json_safe(bot.DEBUG_BOXES_FILE,dict(ts=publish_ts,mode="MOVE",boxes=[]))
    res=bot.send_frame_input(shot,frame,(600,288),"move",None,publish_ts,goal,quest,analysis)
    assert res.get("ok") is True
    bot.write_json_safe(bot.DEBUG_BOXES_FILE,dict(ts=publish_ts-0.1,mode="MOVE",boxes=[]))
    assert bot.send_frame_input(shot,frame,(600,288),"move",None,publish_ts,goal,quest,analysis)=={"ok":False,"error":"STALE_FRAME"}
    bot.write_json_safe(bot.DEBUG_BOXES_FILE,dict(ts=publish_ts,mode="MOVE",boxes=[]))
    now["t"]=publish_ts+1.8
    assert bot.send_frame_input(shot,frame,(600,288),"move",None,publish_ts,goal,quest,analysis)=={"ok":False,"error":"STALE_FRAME"}


def test_record_block_uses_latest_timestamp_and_revisiting_stuck_escapes_atlas_path():
    import numpy as np,time
    from types import SimpleNamespace
    v=bot.ReflexVision()
    try:
        old_now=time.time()-2.5
        v.record_block(old_now,2)
        assert v.blocked_until[2]>=time.time()+9.0
        v.record_block(old_now+0.8,2)
        v.record_block(old_now+1.6,2)
        assert v.stuck_count==3
        assert v.blocked_until[1]>=time.time()+1.5
        assert v.blocked_until[3]>=time.time()+1.5
        # Stuck >= 4 with revisiting and blocked atlasPath escapes via detour and records obstruction
        v.stuck_count=4
        v.atlas.position=(100,100)
        v.atlas_next=999.0
        mask=np.zeros((576,960),np.uint8)
        info=dict(usedTabRidge=True,roiRect=(0,0,960,576),wallMaskRoi=mask,wallGrid=mask,movementGrid=mask)
        nav=dict(originImg=(480,288),moveImg=None,goalKind="corridor",zone="모래에 휩쓸린 습지",
                 atlasPath=[(480,288),(490,288),(500,288),(510,288),(520,288)],
                 destinationActive=True,revisiting=True,renderInfo=info)
        zones=SimpleNamespace(forbidden=mask,waypoint_mask=mask,transit_blocked=mask)
        analysis=SimpleNamespace(navigation=nav,hsv=np.full((576,960,3),120,np.uint8),
                                 zones=zones,hazards=[],patterns=[],boxes=[])
        now=time.time()
        v.blocked_until[2]=now+10
        v.direction=2
        escaped=v.explore_point(analysis,now)
        assert escaped is not None
        assert "atlasGuidance" not in nav
        assert v.atlas_next==0.0
        assert len(v.atlas.blocks)>=1
        # Unblocked atlasPath with destinationActive & revisiting still stays on route
        v.blocked_until.clear()
        kept=v.explore_point(analysis,now)
        assert kept is not None and nav.get("atlasGuidance") is True and kept[0]>480
    finally:
        v.close()


def test_sell_cell_polls_delayed_removal_and_blocks_on_timeout_or_gear_change(tmp_path,monkeypatch):
    import threading,numpy as np
    from unittest.mock import Mock
    from play_runtime import computer as c,inventory
    from play_runtime.panels import bag_mask
    import ui_header_detector as ui
    shot={"imageWidth":960,"imageHeight":576,"cropWidth":960,"cropHeight":576}
    before=np.zeros((576,960,3),np.uint8)
    before[403:426,624:647]=120
    cleared=before.copy()
    cleared[401:428,622:649]=0
    gear_changed=before.copy()
    gear_changed[100:140,700:740]=200
    monkeypatch.setattr(ui,"detect_ui_headers",lambda *a:ui.UiHeaderState({"inventory"}))
    monkeypatch.setattr(inventory,"vendor_open",lambda *a:True)
    monkeypatch.setattr(c.bot,"game_window_matches",lambda *a:True)
    monkeypatch.setattr(c.bot,"smooth_move_cursor",lambda fn,x,y,**kw:(x,y))

    def make_app(subdir):
        root=tmp_path/subdir
        root.mkdir(parents=True,exist_ok=True)
        app=c.GameComputer(root,threading.Event())
        app.storage="review"
        app.in_camp=True
        app.ready=lambda:True
        app.stop.wait=lambda *a:False
        app.gear_reference=before.copy()
        app.candidate=((0,3),item_text())
        return app

    # read_cell uses timeout=1.8 and retries once on HTTP_ERROR
    app_read=make_app("read")
    app_read.capture=lambda:(shot,before.copy())
    worker=Mock(side_effect=[{"ok":False,"error":"HTTP_ERROR"},{"ok":True,"item":item_text()}])
    monkeypatch.setattr(c.bot,"call_worker",worker)
    monkeypatch.setattr(c,"log_event",Mock())
    assert app_read.read_cell(before,(0,3))==item_text()
    assert worker.call_count==2
    assert all(call.args[0]=="inspect_bag" and call.kwargs.get("timeout")==1.8 for call in worker.call_args_list)

    # sell_cell succeeds when [0, 3] clears on 3rd (attempt == 2) post-sale capture
    app_ok=make_app("ok")
    log=Mock()
    monkeypatch.setattr(c,"log_event",log)
    monkeypatch.setattr(app_ok,"read_cell",lambda *a,**kw:item_text())
    monkeypatch.setattr(app_ok,"merchant_gold",lambda f:3613 if bag_mask(f)[3,0] else 3701)
    cap_ok=Mock(side_effect=[(shot,before.copy()),(shot,before.copy()),(shot,cleared.copy())])
    app_ok.capture=cap_ok
    assert app_ok.sell_cell(before,(0,3))=={"ok":True,"sold":True,"goldGain":88,"gearUnchanged":True}
    assert cap_ok.call_count==3
    assert app_ok.verified_gold==3701
    assert any(call.args[:2]==("session","vendor_sale_verified")
               and call.kwargs.get("before")==3613
               and call.kwargs.get("after")==3701
               and call.kwargs.get("gain")==88 for call in log.call_args_list)

    # sell_cell blocks if [0, 3] remains occupied across all 6 post-sale captures
    app_timeout=make_app("timeout")
    monkeypatch.setattr(app_timeout,"read_cell",lambda *a,**kw:item_text())
    monkeypatch.setattr(app_timeout,"merchant_gold",lambda f:3613)
    app_timeout.block_storage=Mock(wraps=app_timeout.block_storage)
    cap_timeout=Mock(side_effect=[(shot,before.copy()) for _ in range(6)])
    app_timeout.capture=cap_timeout
    res_timeout=app_timeout.sell_cell(before,(0,3))
    assert res_timeout.get("ok") is False
    assert cap_timeout.call_count==6
    app_timeout.block_storage.assert_called_once_with("판매한 칸과 골드 증가를 확인할 수 없어 추가 판매를 중지했습니다.")

    # sell_cell blocks immediately when same_gear fails mid-polling
    app_gear=make_app("gear")
    monkeypatch.setattr(app_gear,"read_cell",lambda *a,**kw:item_text())
    monkeypatch.setattr(app_gear,"merchant_gold",lambda f:3613)
    app_gear.block_storage=Mock(wraps=app_gear.block_storage)
    cap_gear=Mock(side_effect=[(shot,before.copy()),(shot,gear_changed.copy())])
    app_gear.capture=cap_gear
    res_gear=app_gear.sell_cell(before,(0,3))
    assert res_gear.get("ok") is False
    assert cap_gear.call_count==2
    app_gear.block_storage.assert_called_once_with("판매 후 상점과 장착품을 대조할 수 없어 다음 판매를 멈췄습니다.")


def test_vendor_sale_hold_recovers_only_with_matching_reason_and_gear(tmp_path,monkeypatch):
    import json,threading,numpy as np
    from datetime import datetime,timezone,timedelta
    from unittest.mock import Mock
    from play_runtime import computer as c,inventory
    import ui_header_detector as ui
    kst=timezone(timedelta(hours=9))
    shot={"imageWidth":960,"imageHeight":576,"cropWidth":960,"cropHeight":576}
    before=np.zeros((576,960,3),np.uint8)
    gear_changed=before.copy()
    gear_changed[100:140,700:740]=200
    flag=tmp_path/"panel_hold.flag"
    flag.touch()
    stamp=datetime.fromtimestamp(flag.stat().st_mtime,kst).isoformat()
    reason="판매한 칸과 골드 증가를 확인할 수 없어 추가 판매를 중지했습니다."
    (tmp_path/"session.jsonl").write_text(
        json.dumps({"time":stamp,"event":"bag_blocked","reason":reason})+"\n",
        encoding="utf-8",
    )
    app=c.GameComputer(tmp_path,threading.Event())
    app.manual=True
    app.ready=lambda:True
    app.gear_reference=before.copy()
    app.storage=None
    app.cleanup_authorized=False
    app.reviewed={(0,0)}
    app.keep_cells={(0,1):"keep"}
    app.candidate=((0,3),item_text())
    app.verified_gold=3613
    app.capture=lambda:(shot,before.copy())
    monkeypatch.setattr(app,"merchant_gold",lambda *a:3701)
    monkeypatch.setattr(ui,"detect_ui_headers",lambda *a:ui.UiHeaderState({"inventory"}))
    monkeypatch.setattr(inventory,"vendor_open",lambda *a:True)
    monkeypatch.setattr(c.bot,"game_window_matches",lambda *a:True)
    log=Mock()
    monkeypatch.setattr(c,"log_event",log)

    assert app.vendor_sale_hold()
    assert app.recover_vendor_sale_hold()=={"ok":True,"mode":"vendor_open"}
    assert not flag.exists()
    assert app.manual is False
    assert app.storage=="review"
    assert app.cleanup_authorized is True
    assert app.reviewed==set()
    assert app.keep_cells=={}
    assert app.candidate is None
    assert app.verified_gold==3701
    assert any(call.args[:2]==("session","vendor_sale_hold_recovered") for call in log.call_args_list)

    # Gear mismatch preserves panel_hold.flag and rejects recovery
    flag.touch()
    stamp=datetime.fromtimestamp(flag.stat().st_mtime,kst).isoformat()
    (tmp_path/"session.jsonl").write_text(
        json.dumps({"time":stamp,"event":"bag_blocked","reason":reason})+"\n",
        encoding="utf-8",
    )
    app.manual=True
    app.capture=lambda:(shot,gear_changed.copy())
    assert app.vendor_sale_hold()
    assert app.recover_vendor_sale_hold()=={"ok":False,"reason":"gear_mismatch"}
    assert flag.exists()
    assert app.manual is True

    # Different bag_blocked reason fails vendor_sale_hold() and preserves flag
    (tmp_path/"session.jsonl").write_text(
        json.dumps({"time":stamp,"event":"bag_blocked","reason":"보관함의 장착품 대조가 일치하지 않습니다."})+"\n",
        encoding="utf-8",
    )
    assert app.vendor_sale_hold() is False
    assert flag.exists()


def test_sell_all_identified_gear_and_flasks_and_never_loot_flasks(tmp_path, monkeypatch):
    import queue
    import threading
    from types import SimpleNamespace
    from unittest.mock import Mock
    import cv2
    import numpy as np
    from play_runtime import computer as c, flask_upgrade, live
    import ui_header_detector as ui

    def make_item(slot, rarity="희귀", name="이름", mods="최대 생명력 +30"):
        return f"아이템 종류: {slot}\n희귀도: {rarity}\n{name}\n--------\n아이템 레벨: 35\n--------\n{mods}"

    # 1) Normal/magic/rare equipment & ALL grades of flasks sell ("review"); unique equipment is kept ("stash").
    for rarity in ("일반", "마법", "희귀", "Normal", "Magic", "Rare"):
        for slot in ("장갑", "갑옷", "투구", "활", "화살통", "반지", "목걸이", "허리띠", "부적", "호신부", "Charms", "버클러", "집중구", "셉터"):
            assert classify(make_item(slot, rarity=rarity)).action == "review", (slot, rarity)
    for rarity in ("고유", "Unique"):
        for slot in ("장갑", "갑옷", "활", "반지", "목걸이", "부적"):
            assert classify(make_item(slot, rarity=rarity)).action == "stash", (slot, rarity)
    for rarity in ("일반", "마법", "희귀", "고유", "Normal", "Magic", "Rare", "Unique"):
        for fslot in ("플라스크", "생명력 플라스크", "마나 플라스크", "Life Flasks", "Mana Flask"):
            assert classify(make_item(fslot, rarity=rarity, name="생명력 플라스크")).action == "review", (fslot, rarity)

    # 2) Jewels, currency, gems, maps, protected gear, unidentified, and quest items stay protected.
    for safe_slot in ("주얼", "심연 주얼", "Jewels", "화폐", "스킬 젬", "보조 젬", "지도", "경유석", "서판"):
        assert classify(make_item(safe_slot, rarity="희귀")).action == "stash", safe_slot
    for unid in ("미확인", "미식별", "식별되지 않은 아이템", "미감정", "Unidentified"):
        assert classify(make_item("장갑", rarity="고유", mods=unid)).action == "stash", unid
    for pname in ("승리자의 얼굴", "과부우박", "유황 창", "여우 그림자", "고통의 밑창", "마엘스트롬 손아귀", "으스스한 관절"):
        assert classify(make_item("장갑", rarity="고유", name=pname)).action == "stash", pname
    assert classify(make_item("퀘스트 아이템", rarity="일반")).action == "leave"

    # 3) local_tab keeps sellable gear/flasks out of stash (None), while stashing unique equipment and jewels.
    app = c.GameComputer(tmp_path, threading.Event())
    app.storage = "deposit"
    frame = np.zeros((576, 960, 3), np.uint8)
    frame[322:345, 625:645] = 150
    app.gear_reference = frame.copy()
    app.capture = lambda: ({"gameHwnd": 5}, frame)
    app.ready = lambda: True
    app.stop.wait = lambda t: False
    monkeypatch.setattr(ui, "detect_ui_headers", lambda f: ui.UiHeaderState({"inventory", "stash"}))
    monkeypatch.setattr(c, "stash_title", lambda f: "stash")
    monkeypatch.setattr(c.bot, "game_window_matches", lambda s: True)
    monkeypatch.setattr(c.bot, "smooth_move_cursor", lambda fn, x, y, **kw: (x, y))
    monkeypatch.setattr(c.bot, "call_worker", Mock(return_value={"ok": True, "item": make_item("생명력 플라스크", rarity="고유", name="고유 플라스크")}))
    assert app.local_tab(frame, (0, 0)) is None
    monkeypatch.setattr(c.bot, "call_worker", Mock(return_value={"ok": True, "item": make_item("갑옷", rarity="희귀", name="희귀 갑옷")}))
    assert app.local_tab(frame, (0, 0)) is None
    monkeypatch.setattr(c.bot, "call_worker", Mock(return_value={"ok": True, "item": make_item("갑옷", rarity="고유", name="고유 갑옷")}))
    assert app.local_tab(frame, (0, 0)) == "창고"
    monkeypatch.setattr(c.bot, "call_worker", Mock(return_value={"ok": True, "item": make_item("주얼", rarity="희귀", name="희귀 주얼")}))
    assert app.local_tab(frame, (0, 0)) == "창고"

    # 4) Ground flask drops of ALL grades are completely blocked in filter_loot & local_loot (inspect_drop NEVER called).
    inspect_spy = Mock(side_effect=AssertionError("flask_upgrade.inspect_drop must never be called"))
    monkeypatch.setattr(flask_upgrade, "inspect_drop", inspect_spy)
    client = live.Live(tmp_path, threading.Event(), queue.Queue())
    drop_img = np.full((140, 260, 3), 25, np.uint8)
    cv2.rectangle(drop_img, (40, 40), (160, 58), (0, 210, 240), -1)  # yellow/unique-tinted label
    for label_txt in ("생명력 플라스크", "마나 플라스크", "고급 생명력 플라스 크", "Ultimate Life Flask"):
        assert live.category("노랑 희귀 장비", label_txt) is None
        assert live.category("주황 고유 장비 후보", label_txt) is None
        client.local_skipped.clear()
        client.computer.skipped.clear()
        client.reader = SimpleNamespace(recognize_bgr=lambda patch, upscale=4, t=label_txt: [{"text": t}])
        kept = client.filter_loot(drop_img, {"f1": (40, 40, 120, 18)}, 10.0)
        assert kept == {}
        assert len(client.local_skipped) == 1 and len(client.computer.skipped) == 1

    # Even if a flask card reaches local_loot directly, it is skipped without calling inspect_drop or pick().
    loot_app = SimpleNamespace(
        cards={"f1": (40, 40, 120, 18), "c2": (40, 80, 120, 18)},
        image=drop_img,
        skipped=[],
        ready=lambda: True,
        pick=Mock(),
        skip=Mock(),
    )
    client.loot_kinds = {"f1": "flask", "c2": "currency"}
    client.local_skipped.clear()
    client.local_loot(loot_app)
    inspect_spy.assert_not_called()
    loot_app.pick.assert_called_once()
    assert loot_app.pick.call_args.args[:2] == ("c2", "currency")
