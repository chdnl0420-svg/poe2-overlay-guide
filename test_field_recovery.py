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
    assert classify(item("장갑",rarity="고유")).action!="review"
    for rarity in ("일반","마법","Magic","Normal"):
        assert classify(item("장갑",rarity=rarity)).action=="review"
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
