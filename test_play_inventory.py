import threading
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from play_runtime import computer as c,panels


@pytest.fixture(autouse=True)
def isolated_worker(monkeypatch):
    monkeypatch.setattr(c,"log_event",Mock())
    monkeypatch.setattr(c.bot,"call_worker",Mock(side_effect=AssertionError("test input")))


def item(kind="희귀",slot="장화",name="평범한 장화",mods="기절 한계치 +5"):
    return f"아이템 종류: {slot}\n희귀도: {kind}\n{name}\n--------\n아이템 레벨: 34\n--------\n{mods}"


def test_sale_excludes_protected_and_unidentified_gear():
    from play_runtime.inventory import classify
    assert classify(item()).action=="review"
    assert classify(item(slot="창",mods="힘 +10")).action=="review"
    assert classify(item(slot="플라스크")).action=="review"
    assert classify(item(kind="고유",slot="플라스크")).action=="review"
    assert classify(item(slot="부적")).action=="review"
    for raw in (item(slot="화폐"),item(slot="스킬 젬"),
                item(kind="고유"),
                item(name="여우 그림자"),item(name="유황 창"),item(name="과부우박"),
                item(slot="주얼"),item(slot="Jewels"),
                item(mods="미확인"),item(mods="미식별"),
                item(kind="일반",slot="주얼"),item(kind="마법",slot="주얼"),
                item(slot="심연 주얼"),
                item(slot="지도"),item(slot="미지원"),item(kind="Unknown")):
        assert classify(raw).action=="stash",raw
    for raw in ("", "상점 열기", item(slot="퀘스트 아이템")):
        assert classify(raw).action=="leave"


def test_no_sale_from_a_stash_or_without_merchant_and_inventory(monkeypatch):
    from play_runtime import inventory
    img=np.zeros((576,960,3),np.uint8)
    monkeypatch.setattr(inventory,"close_point",lambda *a:True)
    monkeypatch.setattr(inventory,"merchant_title",lambda f:"구매및판매")
    assert inventory.vendor_open(img,{"inventory"})
    assert not inventory.vendor_open(img,{"inventory","stash"})
    assert not inventory.vendor_open(img,set())
    for title in ("거래하기","길드보관함","분해","마법아이템분해","화폐거래소","보관함","소셜",""):
        monkeypatch.setattr(inventory,"merchant_title",lambda f:title)
        assert not inventory.vendor_open(img,{"inventory"})


def test_workflow_worker_checks_new_clipboard_owner_and_cell_bounds():
    src=Path("play_runtime/game_worker.ps1").read_text(encoding="utf-8-sig")
    assert "GetClipboardSequenceNumber" in src and "GetClipboardOwner" in src
    assert "CopyBagItem" in src and "INVALID_BAG_CELL" in src
    assert "'inspect_bag'" in src and "'open_vendor'" in src
    assert "TypeText(" not in src and "INVALID_KEY" in src
    assert "case \"esc\"" in src and "vk == VK_ESCAPE" in src


def test_stash_space_and_overflow_tabs_exclude_prices_and_guild(monkeypatch):
    from play_runtime import inventory
    mask=np.ones((12,12),bool)
    mask[1:5,1]=False
    mask[3:7,5]=False
    assert not panels.bag_fits(mask,2,4)
    mask[3:7,6]=False
    assert panels.bag_fits(mask,2,4)
    for name in ("~price 1 exalted","~b/o 3 chaos","길드 보관함","판매","가격 25","250ex","상점","거래","~price 5","잡지도","합성재료"):
        assert not inventory.safe_tab_name(name)
    for name in ("창고","창고 2","장비","개인 보관함","임시","25","보관함 3"):
        assert inventory.safe_tab_name(name)
    assert inventory.next_tab([("창고",203),("~price 2",215),("창고 2",227)],{"창고"})==("창고 2",227)
    assert inventory.next_tab([("창고",203),("~price 2",215)],{"창고"}) is None

def test_stash_grid_tracks_real_item_space_and_rejects_unselected_tabs(monkeypatch):
    from play_runtime import inventory
    f=np.full((576,960,3),12,np.uint8)
    f[82:406,13:337]=86
    assert not inventory.stash_space(f,2,4)
    f[82:190,13:40]=5
    f[109:217,40:67]=5
    assert not inventory.stash_space(f,2,4)
    f[82:109,40:67]=5
    assert inventory.stash_space(f,2,4)
    assert not inventory.stash_space(f[:300],1,1)
    monkeypatch.setattr(inventory,"tab_rows",lambda frame:[("창고",203),("제작전",155)])
    f[152:159,450:466,1]=120
    assert inventory.selected_tab(f) is None
    f[153:158,350:354,2]=138
    assert inventory.selected_tab(f)==("제작전",155)


def test_npc_must_match_a_service_label_in_the_safe_zone(monkeypatch):
    from play_runtime import inventory
    f=np.full((576,960,3),62,np.uint8)
    rng=np.random.default_rng(421)
    marker=rng.integers(2,213,(12,44),np.uint8)
    monkeypatch.setattr(inventory,"_label_features",lambda:{"hood":marker,"zarka":marker})
    f[259:271,342:386]=marker[:,:,None]
    assert inventory.npc_point(f,"identify","모래에 휩쓸린 습지",True)==(364,265)
    assert not inventory.npc_point(f,"identify","모래에 휩쓸린 습지",False)
    assert not inventory.npc_point(f,"identify","야외",False)
    assert not inventory.npc_point(f,"identify","야외",True)
    assert not inventory.npc_point(f,"anything","야영지",True)
    f[259:271,342:386]=12
    assert not inventory.npc_point(f,"identify","모래에 휩쓸린 습지",True)


def test_capacity_switches_only_to_a_verified_personal_tab_and_exhaustion_closes(monkeypatch,tmp_path):
    from play_runtime import inventory
    import ui_header_detector as ui
    f=np.full((576,960,3),91,np.uint8)
    app=c.GameComputer(tmp_path,threading.Event())
    app.storage="deposit"
    app.stash_opened=app.in_camp=True
    app.gear_reference=f.copy()
    app.next_service=app.failures=0
    monkeypatch.setattr(c,"log_event",Mock())
    monkeypatch.setattr(ui,"detect_ui_headers",lambda frame:ui.UiHeaderState({"inventory","stash"}))
    monkeypatch.setattr(inventory,"tab_rows",lambda frame:[("창고",203),("~price 1",215),("임시",184)])
    monkeypatch.setattr(inventory,"selected_tab",lambda frame:("창고",203))
    monkeypatch.setattr(inventory,"stash_space",lambda *args:False)
    monkeypatch.setattr(c,"personal_tab_selected",lambda f:True)
    assert app.service_prompt(f,10,"습지")
    assert list(app.service_cards.values())==[("stash_tab",("임시",184))]
    assert "창고" in app.full_tabs
    monkeypatch.setattr(inventory,"selected_tab",lambda frame:("임시",184))
    assert app.service_prompt(f,24,"습지")
    assert list(app.service_cards.values())==[("close_stash",None)]
    assert app.no_stash_space
    assert app.storage=="deposit" and not app.manual

def test_service_tries_identify_then_verified_shop_not_a_blind_sale(tmp_path,monkeypatch):
    from play_runtime import inventory
    import ui_header_detector as ui
    monkeypatch.setattr(c,"log_event",Mock())
    app=c.GameComputer(tmp_path,threading.Event())
    frame=np.full((576,960,3),51,np.uint8)
    app.storage="identify"
    app.next_service=app.failures=0
    app.in_camp=True
    app.origin="모래에 휩쓸린 습지"
    app.ready=lambda:True
    app.capture=lambda:({"imageWidth":960,"imageHeight":576,"cropWidth":960,"cropHeight":576},frame)
    app.safe_field=lambda f:True
    monkeypatch.setattr(c,"read_latest_zone_from_log",lambda _:app.origin)
    monkeypatch.setattr(c,"find_poe2_log_path",lambda:None)
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState())
    monkeypatch.setattr(inventory,"npc_point",lambda f,action,*a:(355,214) if action=="identify" else (431,389))
    monkeypatch.setattr(c.bot,"game_window_matches",lambda s:True)
    monkeypatch.setattr(c.bot,"smooth_move_cursor",lambda fn,x,y,**kw:(x,y))
    monkeypatch.setattr(c.bot,"call_worker",Mock(return_value={"ok":True}))
    assert app.service_prompt(frame,10,app.origin)
    assert list(app.service_cards.values())==[("identify",(355,214))]
    assert app.storage_action("identify",frame,(355,214))["ok"]
    assert c.bot.call_worker.call_args.args[0]=="ctrl_click"
    assert app.storage=="open_vendor"
    assert app.storage_action("open_vendor",frame,(431,389))["ok"]
    assert c.bot.call_worker.call_args.args[0]=="open_vendor"
    assert app.storage=="review"
    monkeypatch.setattr(inventory,"vendor_open",lambda *a:False)
    assert not app.storage_action("sell",frame,(0,0))["ok"]
    assert c.bot.call_worker.call_count==2


def test_Gemini_sale_guard_checks_cell_merchant_gear_and_text(tmp_path,monkeypatch):
    from play_runtime import inventory
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    frame=np.zeros((576,960,3),np.uint8)
    frame[321:345,624:646]=108
    app.storage="review"
    app.gear_reference=frame.copy()
    app.ready=lambda:True
    app.capture=lambda:({"imageWidth":960,"imageHeight":576,"cropWidth":960,"cropHeight":576},frame.copy())
    app.stop.wait=lambda _:False
    app.candidate=((0,0),item())
    monkeypatch.setattr(c,"log_event",Mock())
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState({"inventory"}))
    monkeypatch.setattr(inventory,"vendor_open",lambda f,p:False)
    monkeypatch.setattr(c.bot,"call_worker",Mock(return_value={"ok":True}))
    monkeypatch.setattr(c.bot,"smooth_move_cursor",lambda fn,x,y,**kw:(x,y))
    monkeypatch.setattr(c.bot,"game_window_matches",lambda s:True)
    assert not app.sell_cell(frame,(0,0))["ok"]
    monkeypatch.setattr(inventory,"vendor_open",lambda f,p:True)
    for point in ((-1,0),(12,1),(0,5),(0,-1),(False,0),(9,1)):
        assert not app.sell_cell(frame,point)["ok"]
    frame[124:184,661:708]=170
    assert not app.sell_cell(frame,(0,0))["ok"]
    c.bot.call_worker.assert_not_called()
    frame[124:184,661:708]=0
    monkeypatch.setattr(app,"merchant_gold",lambda _:125)
    c.bot.call_worker.return_value={"ok":True,"item":item(name="다른 아이템")}
    assert not app.sell_cell(frame,(0,0))["ok"]
    assert all(call.args[0]=="inspect_bag" for call in c.bot.call_worker.call_args_list)
    app.candidate=((0,0),item(slot="주얼"))
    c.bot.call_worker.return_value={"ok":True,"item":item(slot="주얼")}
    assert not app.sell_cell(frame,(0,0))["ok"]
    assert all(call.args[0]=="inspect_bag" for call in c.bot.call_worker.call_args_list)


def test_merchant_transfer_must_remove_only_the_checked_item_and_add_gold(tmp_path,monkeypatch):
    from play_runtime import inventory
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    app.storage="review"
    app.ready=lambda:True
    app.stop.wait=lambda _:False
    original=np.zeros((576,960,3),np.uint8)
    original[321:345,624:646]=120
    after=original.copy()
    after[321:345,624:646]=0
    app.gear_reference=original.copy()
    app.candidate=((0,0),item())
    pos={"imageWidth":960,"imageHeight":576,"cropWidth":960,"cropHeight":576}
    sent=[]
    app.capture=lambda:(pos,after.copy() if sent else original.copy())
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState({"inventory"}))
    monkeypatch.setattr(inventory,"vendor_open",lambda *a:True)
    monkeypatch.setattr(app,"merchant_gold",lambda f:125 if not f[325,630,0] else 100)
    monkeypatch.setattr(c.bot,"game_window_matches",lambda s:True)
    monkeypatch.setattr(c.bot,"smooth_move_cursor",lambda fn,x,y,**kw:(x,y))
    def worker(name,params,**kwargs):
        if name=="inspect_bag":
            return {"ok":True,"item":item()}
        sent.append((name,params))
        return {"ok":True}
    monkeypatch.setattr(c.bot,"call_worker",worker)
    monkeypatch.setattr(c,"log_event",Mock())
    result=app.sell_cell(original,(0,0))
    assert result.get("sold") and result["goldGain"]==25
    assert sent==[("stash_deposit",{"col":0,"row":0,"x":636,"y":334})]
    assert not app.sell_cell(original,(0,0))["ok"]
    assert len(sent)==1

def test_verified_vendor_offers_only_loaded_bag_item_and_only_once(tmp_path,monkeypatch):
    from play_runtime import inventory
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    frame=np.zeros((576,960,3),np.uint8)
    frame[321:345,624:646]=105
    frame[321:345,652:672]=104
    app.gear_reference=frame.copy()
    app.storage="review"
    app.in_camp=True
    app.next_service=app.failures=0
    app.ready=lambda:True
    app.capture=lambda:({},frame)
    app.read_cell=Mock(side_effect=[item(slot="주얼"),item()])
    monkeypatch.setattr(c,"log_event",Mock())
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState({"inventory"}))
    monkeypatch.setattr(c,"read_latest_zone_from_log",lambda p:"모래에 휩쓸린 습지")
    monkeypatch.setattr(c,"find_poe2_log_path",lambda:None)
    monkeypatch.setattr(inventory,"vendor_open",lambda *a:True)
    assert not app.service_prompt(frame,10,"모래에 휩쓸린 습지")
    assert app.keep_cells[(0,0)]
    assert app.service_prompt(frame,22,"모래에 휩쓸린 습지")
    assert set(app.service_cards.values())=={("sell",(1,0)),("keep",(1,0))}
    assert not app.storage_action("sell",frame,(0,0))["ok"]
    assert app.storage_action("keep",frame,(1,0))["ok"]
    assert app.candidate is None
    assert not app.storage_action("sell",frame,(1,0))["ok"]
    app.service_prompt(frame,40,"모래에 휩쓸린 습지")
    assert list(app.service_cards.values())==[("close_vendor",None)]


def test_review_never_touches_gear_even_when_a_cell_is_misreported(tmp_path,monkeypatch):
    from play_runtime import inventory
    app=c.GameComputer(tmp_path,threading.Event())
    frame=np.full((576,960,3),66,np.uint8)
    app.gear_reference=frame.copy()
    app.ready=lambda:True
    app.storage="review"
    monkeypatch.setattr(c.bot,"call_worker",Mock())
    for pt in (None,(0,5),(-1,1),(0,-1),(12,0),(True,0),(2.0,3)):
        assert app.read_cell(frame,pt) is None
    app.manual=True
    assert app.read_cell(frame,(0,0)) is None
    c.bot.call_worker.assert_not_called()

def test_service_after_portal_goes_to_identifier_before_any_item_action(tmp_path,monkeypatch):
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    app.storage="camp_approach"
    app.in_camp=True
    app.ready=lambda:True
    f=np.full((576,960,3),22,np.uint8)
    app.capture=lambda:({},f)
    app.camp_step=Mock(return_value={"ok":True})
    app.safe_field=lambda frame:True
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState())
    monkeypatch.setattr(c,"read_latest_zone_from_log",lambda _:"모래에 휩쓸린 습지")
    monkeypatch.setattr(c,"find_poe2_log_path",lambda:None)
    assert app.storage_action("camp_approach",f,None)["ok"]
    assert app.storage=="identify"


def test_check_bag_does_not_require_a_failed_pick_when_no_large_slot_remains(tmp_path,monkeypatch):
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    app.storage="check_bag"
    app.ready=lambda:True
    frame=np.full((576,960,3),22,np.uint8)
    bag=frame.copy()
    bag[320:401,622:946]=120
    app.capture=lambda:({},frame)
    app.safe_field=lambda f:True
    app.read_bag=Mock(return_value=bag)
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState())
    monkeypatch.setattr(c,"read_latest_zone_from_log",lambda _:"습지")
    monkeypatch.setattr(c,"find_poe2_log_path",lambda:None)
    monkeypatch.setattr(c,"log_event",Mock())
    assert app.storage_action("check_bag",frame,None)["ok"]
    assert app.storage=="town_portal" and app.space_needed==(2,4)
    assert app.gear_reference is not None
    app.storage="check_bag"
    bag[320:455,622:946]=0
    assert app.storage_action("check_bag",frame,None)["ok"]
    assert not app.storage and not app.manual


def test_security_of_non_sale_and_sell_review_when_unavailable(monkeypatch,tmp_path):
    from play_runtime import inventory
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    app.storage="review"
    app.in_camp=True
    app.origin="모래에 휩쓸린 습지"
    app.next_service=app.failures=0
    f=np.full((576,960,3),98,np.uint8)
    app.gear_reference=f.copy()
    app.capture=Mock()
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState({"inventory","stash"}))
    monkeypatch.setattr(c,"log_event",Mock())
    monkeypatch.setattr(inventory,"vendor_open",lambda *a:False)
    app.service_prompt(f,10,app.origin)
    assert not app.service_cards
    assert not app.candidate
    app.capture.assert_not_called()

def test_missing_gold_never_consumes_or_retries_a_sale(tmp_path,monkeypatch):
    from play_runtime import inventory
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    frame=np.full((576,960,3),64,np.uint8)
    app.gear_reference=frame.copy()
    app.ready=lambda:True
    app.capture=lambda:({},frame)
    app.read_cell=Mock()
    app.keep_cells={}
    app.in_camp=True
    app.storage="review"
    app.candidate=((2,0),item())
    monkeypatch.setattr(c,"read_latest_zone_from_log",lambda _:"모래에 휩쓸린 습지")
    monkeypatch.setattr(c,"find_poe2_log_path",lambda:None)
    monkeypatch.setattr(c,"log_event",Mock())
    monkeypatch.setattr(c.bot,"call_worker",Mock(return_value={"ok":False}))
    monkeypatch.setattr(ui,"detect_ui_headers",lambda _:ui.UiHeaderState({"inventory"}))
    monkeypatch.setattr(inventory,"vendor_open",lambda *a:True)
    monkeypatch.setattr(inventory,"gold_amount",lambda _:None)
    result=app.storage_action("sell",frame,(2,0))
    assert not result.get("sold") and result.get("kept")
    app.read_cell.assert_not_called()
    assert app.keep_cells[(2,0)]==item()
    assert not app.candidate and not app.manual


def test_close_merchant_must_recheck_its_title_not_just_the_inventory(tmp_path,monkeypatch):
    from play_runtime import inventory
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    frame=np.full((576,960,3),52,np.uint8)
    app.gear_reference=frame.copy()
    app.ready=lambda:True
    app.capture=lambda:({},frame)
    app.storage="review"
    monkeypatch.setattr(ui,"detect_ui_headers",lambda _:ui.UiHeaderState({"inventory"}))
    monkeypatch.setattr(c,"close_point",lambda *a:True)
    monkeypatch.setattr(inventory,"vendor_open",lambda *a:False)
    monkeypatch.setattr(c.bot,"call_worker",Mock(return_value={"ok":True}))
    monkeypatch.setattr(c.bot,"smooth_click",lambda fn,x,y,**kw:fn("click",dict(x=x,y=y)))
    monkeypatch.setattr(c.bot,"game_window_matches",lambda _:True)
    monkeypatch.setattr(c,"log_event",Mock())
    assert app.panel_action("close_panel",327,51,frame,{},{"inventory"}).get("state")!="sent"
    c.bot.call_worker.assert_not_called()


def test_merchant_cannot_sell_or_mark_other_cell_if_ui_changes(tmp_path,monkeypatch):
    from play_runtime import inventory
    assert inventory.gold_amount(None) is None
    frame=np.zeros((576,960,3),np.uint8)
    monkeypatch.setattr(inventory,"passive_text",lambda x:[{"text":"15,603"}])
    assert inventory.gold_amount(frame)==15603
    monkeypatch.setattr(inventory,"passive_text",lambda x:[{"text":"15,603"},{"text":"12"}])
    assert inventory.gold_amount(frame) is None
    src=Path("play_runtime/game_worker.ps1").read_text(encoding="utf-8-sig")
    assert "InventoryGold" in src

def test_town_portal_label_with_occluded_ring_still_requires_both_signals(monkeypatch):
    from play_runtime import poe2_quest_goal_matcher as goal,inventory
    rng=np.random.default_rng(101)
    tpl=rng.integers(0,200,(12,42),np.uint8)
    monkeypatch.setattr(goal,"_label_features",lambda:{"towngate":tpl,"marshreturn":255-tpl})
    frame=np.full((576,960,3),41,np.uint8)
    frame[125:137,459:501]=tpl[:,:,None]
    assert not panels.portal_marker(frame,"enter_portal","습지")
    cv2.ellipse(frame,(480,196),(35,46),0,35,318,(255,185,76),8)
    assert panels.portal_marker(frame,"enter_portal","습지")== (480,131)
    assert not panels.portal_marker(frame,"return","습지")
    assert not panels.portal_marker(frame,"return","모래에 휩쓸린 습지")


def test_multi_cell_kept_item_never_returns_as_sell_candidate(monkeypatch,tmp_path):
    from play_runtime import inventory
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    f=np.full((576,960,3),12,np.uint8)
    f[321:371,624:646]=159
    app.storage="review"
    app.next_service=app.failures=0
    app.in_camp=True
    app.gear_reference=f.copy()
    app.keep_cells={(0,0):item()}
    app.reviewed={(0,0)}
    app.read_cell=lambda *args:item()
    monkeypatch.setattr(inventory,"vendor_open",lambda *a:True)
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState({"inventory"}))
    app.service_prompt(f,9,"모래에 휩쓸린 습지")
    assert not app.candidate and not app.service_cards
    assert (0,1) in app.keep_cells

def test_inventory_flow_preserves_multi_cell_positions_and_never_asks_player_to_choose_a_sale(tmp_path,monkeypatch):
    from play_runtime import inventory
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    frame=np.full((576,960,3),12,np.uint8)
    frame[321:400,624:672]=107
    app.storage="deposit"
    app.origin="습지"
    app.keep_cells={(0,0):item(slot="갑옷")}
    app.gear_reference=frame.copy()
    app.next_service=app.failures=0
    app.stash_opened=app.in_camp=True
    app.capture=lambda:({},frame)
    app.ready=lambda:True
    monkeypatch.setattr(ui,"detect_ui_headers",lambda _:ui.UiHeaderState({"stash","inventory"}))
    monkeypatch.setattr(c,"log_event",Mock())
    monkeypatch.setattr(c,"read_latest_zone_from_log",lambda _:"습지")
    monkeypatch.setattr(c,"find_poe2_log_path",lambda:None)
    monkeypatch.setattr(inventory,"selected_tab",lambda _:("창고",203))
    monkeypatch.setattr(inventory,"tab_rows",lambda _:[("창고",203),("장비",155)])
    frame[82:406,13:337]=106
    frame[82:406,13:40]=0
    assert app.service_prompt(frame,10,"습지")
    assert list(app.service_cards.values())==[("stash_tab",("장비",155))]
    assert "창고" in app.full_tabs
    monkeypatch.setattr(inventory,"selected_tab",lambda _:("장비",155))
    frame[82:406,13:337]=5
    app.service_prompt(frame,24,"습지")
    assert list(app.service_cards.values())==[("deposit",(0,0))]
    app.deposit=Mock(return_value={"ok":True,"stored":True,"free":60})
    assert not app.storage_action("deposit",frame,(3,0))["ok"]
    assert app.storage_action("deposit",frame,(0,0))["stored"]
    app.service_prompt(frame,37,"습지")
    assert list(app.service_cards.values())==[("close_stash",None)]


def test_bad_cell_read_never_becomes_a_sale_or_an_equipment_click(tmp_path,monkeypatch):
    from play_runtime import inventory
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    frame=np.zeros((576,960,3),np.uint8)
    frame[321:345,624:646]=100
    app.storage="review"
    app.keep_cells={}
    app.gear_reference=frame.copy()
    app.read_cell=Mock(return_value=None)
    app.next_service=app.failures=0
    monkeypatch.setattr(inventory,"vendor_open",lambda *a:True)
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState({"inventory"}))
    monkeypatch.setattr(c,"log_event",Mock())
    app.service_prompt(frame,10,"습지")
    assert not app.service_cards and not app.candidate
    assert any(e.args[1]=="bag_item_unreadable" for e in c.log_event.call_args_list)

def test_pre_portal_enemy_yields_then_resumes_instead_of_losing_cleanup(tmp_path,monkeypatch):
    import base64
    app=c.GameComputer(tmp_path,threading.Event())
    app.cleanup_checked=True
    app.storage="town_portal"
    app.origin="습지"
    app.service_cards={"old":("town_portal",None)}
    agent=dict(running=True,mode="MOVE",currentZone="습지",detectedMonsters=1,lastHpRatio=.9)
    monkeypatch.setattr(c,"read",lambda _:agent)
    monkeypatch.setattr(c,"read_latest_zone_from_log",lambda _:"습지")
    monkeypatch.setattr(c,"find_poe2_log_path",lambda:None)
    clock=[10]
    monkeypatch.setattr(c.time,"monotonic",lambda:clock[0])
    app.safe_field=lambda f:True
    f=np.full((576,960,3),50,np.uint8)
    encoded=base64.b64encode(cv2.imencode(".jpg",f)[1]).decode()
    assert not app.inspect(encoded)
    assert not app.busy() and not app.service_cards
    agent["detectedMonsters"]=0
    clock[0]=11
    assert not app.inspect(encoded)
    clock[0]=17
    assert app.inspect(encoded)
    assert app.storage=="town_portal" and app.busy()
    assert list(app.service_cards.values())==[("town_portal",None)]
    assert not app.storage_step("old")["ok"]


def test_delay_after_inventory_x_does_not_open_the_bag_twice(tmp_path,monkeypatch):
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    app.inventory_opened=True
    app.storage="check_bag"
    app.capture=lambda:({},np.zeros((576,960,3),np.uint8))
    app.gear_reference=np.full((576,960,3),67,np.uint8)
    monkeypatch.setattr(c,"read",lambda _:dict(mode="MOVE",running=True))
    monkeypatch.setattr(c.bot,"is_active_ingame_hud_bgr",lambda f:True)
    monkeypatch.setattr(c,"find_poe2_log_path",lambda:None)
    monkeypatch.setattr(c,"read_latest_zone_from_log",lambda _:"습지")
    monkeypatch.setattr(ui,"detect_ui_headers",lambda _:ui.UiHeaderState())
    app.inspect("")
    assert not app.inventory_opened and app.cleanup_checked
    assert app.storage=="town_portal"

def test_gemini_cleanup_continues_safe_steps_without_selling_on_its_own(tmp_path,monkeypatch):
    import time
    app=c.GameComputer(tmp_path,threading.Event())
    f=np.full((576,960,3),71,np.uint8)
    app.ready=lambda:True
    app.storage="check_bag"
    app.service_cards={"confirm":("check_bag",None)}
    app.service_image=f
    app.next_service=time.monotonic()+10
    app.storage_action=Mock(return_value={"ok":True,"cleanup":True})
    assert not app.storage_step("bad")["ok"]
    assert not app.cleanup_authorized
    assert app.storage_step("confirm")["ok"]
    app.storage="camp_approach"
    app.next_service=time.monotonic()+10
    app.service_cards={"travel":("camp_approach",None)}
    assert app.continue_cleanup()
    assert app.storage_action.call_args.args[0]=="camp_approach"
    app.storage="review"
    app.next_service=time.monotonic()+10
    app.service_cards={"one":("sell",(2,2)),"two":("keep",(2,2))}
    assert not app.continue_cleanup()
    app.service_cards={"one":("sell",(2,2))}
    assert not app.continue_cleanup()
    app.service_cards={"b":("deposit",(2,2))}
    assert not app.continue_cleanup()
    app.manual=True
    app.service_cards={"travel":("camp_approach",None)}
    assert not app.continue_cleanup()
    assert app.storage_action.call_count==2


def test_unanswered_sale_choice_defaults_to_storage_without_an_input(monkeypatch,tmp_path):
    from play_runtime import inventory
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    f=np.full((576,960,3),50,np.uint8)
    app.storage="review"
    app.in_camp=True
    app.candidate=((0,0),item())
    app.keep_cells={}
    app.gear_reference=f.copy()
    app.failures=2
    app.next_service=11
    app.service_cards={"one":("sell",(0,0)),"two":("keep",(0,0))}
    monkeypatch.setattr(ui,"detect_ui_headers",lambda _:ui.UiHeaderState({"inventory"}))
    monkeypatch.setattr(inventory,"vendor_open",lambda *a:True)
    assert not app.service_prompt(f,20,"습지")
    assert not app.manual and not app.candidate and app.keep_cells[(0,0)]==item()
    assert not app.service_cards


def test_camp_check_recovers_verified_return_portal_and_never_confuses_personal_stash(tmp_path,monkeypatch):
    from play_runtime import inventory
    app=c.GameComputer(tmp_path,threading.Event())
    f=np.full((576,960,3),100,np.uint8)
    zone="모래에 휩쓸린 습지"
    monkeypatch.setattr(c,"read_latest_zone_from_log",lambda _:zone)
    monkeypatch.setattr(c,"find_poe2_log_path",lambda:None)
    monkeypatch.setattr(inventory,"in_marsh_camp",lambda frame:True)
    monkeypatch.setattr(inventory,"npc_point",lambda *a:None)
    monkeypatch.setattr(panels,"service_label",lambda frame,op,z:(480,157) if op=="return" else None)
    app.complete_bag_check(f,f,zone)
    assert app.in_camp and app.storage=="camp_approach" and not app.at_camp

def test_hood_dialog_requires_camp_and_exact_exit(monkeypatch):
    from play_runtime import inventory as inv
    f=np.full((576,960,3),20,np.uint8)
    monkeypatch.setattr(inv,"in_marsh_camp",lambda _:True)
    monkeypatch.setattr(inv,"npc_point",lambda *a:(358,176))
    monkeypatch.setattr(inv,"passive_text",lambda _:[dict(text="떠나기",x=20,y=5,w=24,h=10)])
    assert inv.hood_exit(f,"모래에 휩쓸린 습지")== (492,386)
    assert not inv.hood_exit(f,"다른 구역")
    monkeypatch.setattr(inv,"npc_point",lambda *a:(415,184))
    assert inv.hood_exit(f,"모래에 휩쓸린 습지")== (549,394)
    monkeypatch.setattr(inv,"passive_text",lambda _:[dict(text="패시브 반환")])
    assert not inv.hood_exit(f,"모래에 휩쓸린 습지")

def test_camp_dialog_never_reaches_loot_or_movement(tmp_path,monkeypatch):
    from play_runtime import inventory
    f=np.full((576,960,3),30,np.uint8)
    app=c.GameComputer(tmp_path,threading.Event())
    monkeypatch.setattr(inventory,"in_marsh_camp",lambda _:True)
    monkeypatch.setattr(c,"find_labels",lambda f:[(443,344,64,13)])
    assert not app.offer(f,1)


def test_refund_safety_closes_only_verified_x(monkeypatch,tmp_path):
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    f=np.zeros((576,960,3),np.uint8)
    app.ready=lambda:True
    app.capture=lambda:({},f)
    monkeypatch.setattr(c,"close_point",lambda *a:True)
    monkeypatch.setattr(c.bot,"game_window_matches",lambda s:True)
    monkeypatch.setattr(c.bot,"smooth_click",lambda fn,x,y,**kw:fn("click",{}))
    monkeypatch.setattr(c.bot,"call_worker",Mock(return_value={"ok":True}))
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState({"passive"}))
    assert not app.close_camp_ui({},f,"모래에 휩쓸린 습지")
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState({"passive","passive_refund"}))
    assert app.close_camp_ui({},f,"모래에 휩쓸린 습지")
    c.bot.call_worker.assert_called_once()

def test_marsh_vendor_with_map_overlay(monkeypatch):
    inv=c.inventory
    rng=np.random.default_rng(61)
    marker=rng.integers(0,200,(12,34),np.uint8)
    f=np.full((576,960,3),100,np.uint8)
    f[273:285,428:462]=marker[:,:,None]
    monkeypatch.setattr(inv,"_label_features",lambda:{"zarka":rng.integers(0,200,(12,34),np.uint8),"zarkamap":marker})
    assert inv.npc_point(f,"open_vendor","모래에 휩쓸린 습지",True)==(445,279)
    assert not inv.npc_point(f,"open_vendor","야영지",False)

def test_changed_cell_not_immediately_reoffered(tmp_path,monkeypatch):
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    app.storage="deposit"
    app.ready=lambda:True
    app.next_service=float("inf")
    app.service_cards={"one":("deposit",(5,0))}
    app.service_image=f=np.zeros((576,960,3),np.uint8)
    app.storage_action=lambda *a:{"ok":False,"reason":"bag_or_stash_changed"}
    app.storage_step("one")
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState({"inventory","stash"}))
    monkeypatch.setattr(c,"same_gear",lambda *a:True)
    monkeypatch.setattr(c,"bag_mask",lambda f:np.ones((5,12),bool))
    monkeypatch.setattr(c.inventory,"selected_tab",lambda f:("창고",0))
    monkeypatch.setattr(c.inventory,"stash_space",lambda *a:True)
    app.failures=0
    app.service_prompt(f,app.next_service+1,"야영지")
    assert app.service_cards and ("deposit",(5,0)) not in app.service_cards.values()

def test_offset_vendor_requires_exact_title_and_both_buttons(monkeypatch):
    inv=c.inventory
    f=np.zeros((576,960,3),np.uint8)
    for x,y in [(475,120),(938,51)]:
        f[y-6:y+7,x-6:x+7,2]=220
    monkeypatch.setattr(inv,"passive_text",lambda a:[{"text":"구매 또는 판매"}] if a.shape[:2]==(18,70) else [])
    assert inv.vendor_open(f,{"inventory"})
    assert inv.vendor_close(f)==(475,120)
    assert not c.close_point(f,474,120)
    f[45:58,932:945]=0
    assert not inv.vendor_open(f,{"inventory"})

def test_unreadable_items_skip_sales_and_use_safe_storage(tmp_path,monkeypatch):
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    f=np.full((576,960,3),120,np.uint8)
    app.storage="review"
    app.gear_reference=f.copy()
    app.next_service=app.failures=0
    app.read_cell=Mock(return_value=None)
    monkeypatch.setattr(c.inventory,"vendor_open",lambda *a:True)
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState({"inventory"}))
    monkeypatch.setattr(c,"bag_mask",lambda f:np.ones((5,12),bool))
    for i in range(5):
        app.service_prompt(f,10+i*14,"야영지")
        if app.service_cards:
            break
    assert list(app.service_cards.values())==[("close_vendor",None)]
    assert app.keep_cells is None and app.candidate is None

def test_expired_gemini_deposit_choices_only_allow_verified_close(tmp_path,monkeypatch):
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    frame=np.full((576,960,3),100,np.uint8)
    app.storage="deposit"
    app.gear_reference=frame.copy()
    app.cleanup_authorized=app.stash_opened=app.in_camp=True
    app.next_service=0
    app.failures=4
    app.service_cards={"old":("deposit",(3,1))}
    monkeypatch.setattr(ui,"detect_ui_headers",lambda _:ui.UiHeaderState({"inventory","stash"}))
    monkeypatch.setattr(c.inventory,"selected_tab",lambda f:("창고",203))
    monkeypatch.setattr(c,"bag_mask",lambda f:np.ones((5,12),bool))
    monkeypatch.setattr(c.inventory,"stash_space",lambda *args:True)
    app.service_prompt(frame,33,"습지")
    assert list(app.service_cards.values())==[("close_stash",None)]
    assert not app.storage_step("old")["ok"]
    assert app.deposit_deferred and not app.no_stash_space

def test_unanswered_startup_inspection_releases_movement_without_input(tmp_path,monkeypatch):
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    app.storage="check_bag"
    app.next_service=0
    app.failures=3
    app.service_cards={"old":("check_bag",None)}
    monkeypatch.setattr(ui,"detect_ui_headers",lambda _:ui.UiHeaderState(set()))
    monkeypatch.setattr(c,"log_event",Mock())
    app.safe_field=lambda _:True
    app.service_prompt(np.zeros((576,960,3),np.uint8),80,"습지")
    assert not app.storage and not app.manual and not app.service_cards
    assert app.check_bag_after>=140

def test_shifted_marsh_return_gate_requires_name_and_portal_ring(monkeypatch):
    from play_runtime import poe2_quest_goal_matcher as goal
    tpl=np.random.default_rng(6).integers(0,210,(12,78),np.uint8)
    monkeypatch.setattr(goal,"_label_features",lambda:{"marshreturn":tpl})
    f=np.zeros((576,960,3),np.uint8)
    f[52:64,533:611]=tpl[:,:,None]
    zone="모래에 휩쓸린 습지"
    assert not panels.marsh_camp(f,zone)
    cv2.ellipse(f,(572,120),(39,44),0,0,360,(255,180,70),8)
    assert panels.marsh_camp(f,zone)
    assert panels.portal_marker(f,"return",zone)==(572,58)
    assert not panels.marsh_camp(f,"다른 구역")


def test_unavailable_portal_defers_optional_cleanup_in_safe_field(tmp_path,monkeypatch):
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    app.storage="enter_portal"
    app.failures=5
    app.next_service=0
    app.cleanup_authorized=True
    app.safe_field=lambda f:True
    monkeypatch.setattr(c,"log_event",Mock())
    monkeypatch.setattr(ui,"detect_ui_headers",lambda _:ui.UiHeaderState(set()))
    app.service_prompt(np.zeros((576,960,3),np.uint8),15,"습지")
    assert not app.manual and not app.storage and not app.cleanup_authorized
    assert not app.cleanup_checked and app.check_bag_after>15

def test_verified_camp_portal_after_bag_check_resumes_hunt(tmp_path,monkeypatch):
    app=c.GameComputer(tmp_path,threading.Event())
    f=np.zeros((576,960,3),np.uint8)
    zone="모래에 휩쓸린 습지"
    app.cleanup_authorized=True
    monkeypatch.setattr(c,"bag_mask",lambda _:np.zeros((5,12),bool))
    monkeypatch.setattr(panels,"portal_marker",lambda *a:(572,58))
    app.complete_bag_check(f,f,zone)
    assert app.storage=="return" and app.origin==zone and app.in_camp
    monkeypatch.setattr(panels,"portal_marker",lambda *a:None)
    monkeypatch.setattr(c.inventory,"in_marsh_camp",lambda f:True)
    monkeypatch.setattr(panels,"service_label",lambda *a:(393,162))
    app.complete_bag_check(f,f,zone)
    assert app.storage=="camp_depart"
    app.complete_bag_check(f,f,"다른 구역")
    assert app.storage is None

def test_camp_depart_accepts_shifted_stash_only_on_clear_ground(tmp_path,monkeypatch):
    app=c.GameComputer(tmp_path,threading.Event())
    f=np.full((576,960,3),60,np.uint8)
    zone="모래에 휩쓸린 습지"
    f[157:170,379:407]=np.random.default_rng(16).integers(0,200,(13,28,1),np.uint8)
    monkeypatch.setattr(panels,"service_label",lambda *a:(393,162))
    monkeypatch.setattr(c.bot,"ground_label_at",lambda *a:False)
    monkeypatch.setattr(c.bot,"smooth_click",Mock(return_value={"ok":True}))
    monkeypatch.setattr(c.bot,"img_to_screen_xy",lambda x,y,shot:(x,y))
    app.safe_field=lambda f:True
    assert app.camp_step({},f,zone,"camp_depart")["ok"]
    monkeypatch.setattr(c.bot,"ground_label_at",lambda *a:True)
    assert not app.camp_step({},f,zone,"camp_depart")["ok"]
    c.bot.smooth_click.assert_called_once()

def test_vendor_exit_requires_exact_leave_text_and_camp(monkeypatch):
    inv=c.inventory
    f=np.full((576,960,3),15,np.uint8)
    monkeypatch.setattr(inv,"in_marsh_camp",lambda f:True)
    monkeypatch.setattr(inv,"npc_point",lambda f,action,*a:(475,289) if action=="open_vendor" else None)
    monkeypatch.setattr(inv,"passive_text",lambda f:[dict(text="떠나기",x=21,y=6,w=24,h=8)])
    assert inv.vendor_exit(f,"모래에 휩쓸린 습지")== (603,492)
    monkeypatch.setattr(inv,"passive_text",lambda f:[dict(text="아이템 구매 또는 판매")])
    assert not inv.vendor_exit(f,"모래에 휩쓸린 습지")


def test_stash_pair_uses_paired_labels_if_lower_label_scores_higher(monkeypatch):
    from play_runtime import poe2_quest_goal_matcher as goal
    rng=np.random.default_rng(14)
    guild=rng.integers(0,215,(12,48),np.uint8)
    stash=guild[:,17:47].copy()
    monkeypatch.setattr(goal,"_label_features",lambda:dict(guild=guild,stash=stash))
    g=np.zeros((576,960),np.uint8)
    g[117:129,358:406]=guild
    g[117:119,358:406]=100
    g[145:157,358:406]=guild
    assert goal.stash_pair(g)==((382,123),(390,151))

def test_boss_bar_interrupts_waiting_bag_check_without_monster_boxes(tmp_path,monkeypatch):
    import base64
    app=c.GameComputer(tmp_path,threading.Event())
    app.storage="check_bag"
    app.next_service=1e20
    app.service_cards={"old":("check_bag",None)}
    agent=dict(running=True,mode="MOVE",currentZone="습지",detectedMonsters=0,lastHpRatio=.9)
    monkeypatch.setattr(c,"read",lambda _:agent)
    monkeypatch.setattr(c,"log_event",Mock())
    monkeypatch.setattr(c,"find_poe2_log_path",lambda:None)
    monkeypatch.setattr(c,"read_latest_zone_from_log",lambda _:"습지")
    monkeypatch.setattr(c.bot,"detect_top_boss_bar_bgr",lambda f:True)
    frame=base64.b64encode(cv2.imencode(".jpg",np.full((576,960,3),50,np.uint8))[1]).decode()
    assert not app.inspect(frame)
    assert not app.busy() and not app.manual and not app.service_cards
    assert not app.storage_step("old")["ok"]

def test_gem_strictly_higher_than_current_and_equipped():
    from play_runtime import gem_upgrade as gu
    levels={"얼음 화살":12,"탈출 사격":9,"저격":10}
    active={"RMB":{"name":"얼음 화살","role":"primary"},"R":{"name":"탈출 사격","role":"retreat"}}
    assert gu.choose(levels,active,8)==[]
    assert gu.choose(levels,active,9)==[]
    assert gu.choose(levels,active,10)==["탈출 사격"]
    assert gu.choose(levels,active,12)==["탈출 사격"]
    assert gu.choose(levels,active,13)==["얼음 화살","탈출 사격"]
    assert not gu.choose({},active,13)
    assert not gu.choose(levels,{},13)


def test_gem_reading_excludes_other_types_and_ambiguous_levels():
    from play_runtime import gem_upgrade as gu
    assert gu.uncut(["미가공 스킬 젬 (10레벨)"])==10
    for s in ("미가공 정신력 젬 (10레벨)","미가공 보조 젬 (10레벨)","스킬 젬","미가공 스킬 젬 (21레벨)"):
        assert gu.uncut([s]) is None
    assert gu.uncut(["미가공 스킬 젬 (10레벨)","미가공 스킬 젬 (11레벨)"]) is None
    assert gu.upgrade_line("9레벨 → 10레벨",10)
    for s in ("10레벨","10레벨 → 10레벨","11레벨 → 10레벨","9레벨 → 12레벨","새로 생성"):
        assert not gu.upgrade_line(s,10)


def test_gem_new_cell_never_accepts_swaps_or_multiple_drops():
    from play_runtime import gem_upgrade as gu
    f=np.zeros((576,960,3),np.uint8)
    g=f.copy()
    g[325:345,635:645]=180
    assert gu.new_cell(f,g)==(0,0)
    assert gu.new_cell(g,f) is None
    g[325:345,664:674]=180
    assert gu.new_cell(f,g) is None
    assert gu.new_cell(None,g) is None
    g[80:120,770:810]=180
    assert gu.new_cell(f,g) is None

def test_gem_upgrade_flow_checks_current_level_against_tooltip_and_verifies_result(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from play_runtime import gem_upgrade as gu
    app=c.GameComputer(tmp_path,threading.Event())
    app.ready=lambda:True
    app.safe_field=lambda f:True
    app.stop=Mock()
    app.stop.is_set.return_value=app.stop.wait.return_value=False
    app.manual=False
    screen=["field"]
    level=[9]
    gem=[9]
    used=[]
    labels=["field","skills","inventory","gem_cutting","confirm"]
    def state(f):
        return labels[int(f[0,0,0])]
    def image():
        f=np.full((576,960,3),50,np.uint8)
        f[0,0]=labels.index(screen[0])
        return f
    def text(s,x=5,y=40):
        return dict(text=s,x=x,y=y,h=10,w=40)
    def ocr(patch,upscale):
        if screen[0]=="skills":
            return [text("탈출 사격"),text("레벨: "+str(level[0]),150)]
        if screen[0]=="inventory":
            return [text(f"미가공 스킬 젬 ({gem[0]}레벨)")]
        if screen[0]=="gem_cutting":
            return [text("탈출 사격"),text(f"{level[0]}레벨 → {gem[0]}레벨")]
        return [text("탈출 사격"),text("레벨 업",200,360)]
    def worker(name,args,**kw):
        if name=="screenshot":
            return dict(ok=True,path="fixture",imageWidth=960,imageHeight=576,cropWidth=960,cropHeight=576)
        if name=="game_panel":
            screen[0]=args["panel"]
        elif name=="click":
            if args["button"]=="right":
                assert screen[0]=="inventory" and gem[0]>level[0]
                screen[0]="gem_cutting"
            elif screen[0]=="gem_cutting":
                screen[0]="confirm"
            elif screen[0]=="confirm":
                level[0]=gem[0]
                used.append(level[0])
                screen[0]="field"
            else:
                screen[0]="field"
        return {"ok":True}
    monkeypatch.setattr(gu,"PersistentWinRtOcr",lambda lang:SimpleNamespace(recognize_bgr=ocr,close=lambda:None))
    monkeypatch.setattr(gu,"read",lambda _:dict(skills={"R":{"name":"탈출 사격","role":"retreat"}}))
    monkeypatch.setattr(gu,"detect_ui_headers",lambda f:SimpleNamespace(visible_panels={state(f)},gem_cutting_mode="skill" if state(f) in ("gem_cutting","confirm") else ""))
    monkeypatch.setattr(gu,"detect_skills_panel",lambda f:None)
    monkeypatch.setattr(gu,"detect_gem_cutting_panel",lambda f:(270,50,400,460))
    monkeypatch.setattr(gu,"close_point",lambda *a:True)
    monkeypatch.setattr(c.bot,"game_window_matches",lambda _:True)
    monkeypatch.setattr(c.bot,"foreground_game_hwnd",lambda:2)
    monkeypatch.setattr(c.bot,"smooth_move_cursor",lambda fn,x,y,**kw:(x,y))
    monkeypatch.setattr(c.bot,"smooth_click",lambda fn,x,y,**kw:fn("click",dict(x=x,y=y,button=kw["button"])))
    monkeypatch.setattr(c.bot,"call_worker",worker)
    monkeypatch.setattr(cv2,"imread",lambda _:image())
    assert gu.run(app,(0,0),image())["reason"]=="not_higher"
    assert screen[0]=="field" and not used
    gem[0]=10
    assert gu.run(app,(0,0),image())["reason"]=="upgraded"
    assert used==[10] and screen[0]=="field"

def test_stash_service_closes_only_verified_vendor_dialog_even_after_retries(tmp_path,monkeypatch):
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    app.storage="open_stash"
    app.cleanup_authorized=True
    app.next_service=0
    app.failures=5
    f=np.zeros((576,960,3),np.uint8)
    z="모래에 휩쓸린 습지"
    app.safe_field=lambda f:False
    app.ready=lambda:True
    app.capture=lambda:({},f)
    monkeypatch.setattr(c,"read_latest_zone_from_log",lambda _:z)
    monkeypatch.setattr(c,"find_poe2_log_path",lambda:None)
    monkeypatch.setattr(c,"log_event",Mock())
    monkeypatch.setattr(ui,"detect_ui_headers",lambda _:ui.UiHeaderState(set()))
    monkeypatch.setattr(c.inventory,"hood_exit",lambda *a:None)
    monkeypatch.setattr(c.inventory,"vendor_exit",lambda *a:(635,492))
    monkeypatch.setattr(c.bot,"game_window_matches",lambda _:True)
    monkeypatch.setattr(c.bot,"smooth_click",lambda fn,x,y,**kw:fn("click",{}))
    monkeypatch.setattr(c.bot,"call_worker",Mock(return_value={"ok":True}))
    import time
    app.service_prompt(f,time.monotonic(),z)
    assert not app.manual and list(app.service_cards.values())==[("leave_vendor",(635,492))]
    assert app.continue_cleanup()
    assert app.storage=="open_stash" and app.failures==0
    c.bot.call_worker.assert_called_once()
    monkeypatch.setattr(c.inventory,"vendor_exit",Mock(side_effect=[(635,492),None]))
    assert not app.storage_action("leave_vendor",f,(635,492))["ok"]
    c.bot.call_worker.assert_called_once()


def test_camp_movement_does_not_click_npc_bodies_or_labels(monkeypatch):
    monkeypatch.setattr(c.bot,"stash_pair",lambda g:((406,123),(418,151)))
    monkeypatch.setattr(c.inventory,"npc_point",lambda f,action,*a:(415,184) if action=="identify" else (507,289))
    f=np.full((576,960,3),98,np.uint8)
    zones=c.bot.build_interaction_zones_bgr(f,zone_name="모래에 휩쓸린 습지")
    assert zones.forbidden[310,506] and zones.forbidden[220,410]
    assert not zones.forbidden[310,748]


def test_gemini_stash_requires_user_request_and_personal_window(tmp_path,monkeypatch):
    app=c.GameComputer(tmp_path,threading.Event())
    app.manual=True
    frame=np.zeros((576,960,3),np.uint8)
    app.ready=lambda:True
    app.capture=lambda:({},frame)
    monkeypatch.setattr(c,"read_latest_zone_from_log",lambda _:"모래에 휩쓸린 습지")
    monkeypatch.setattr(c,"find_poe2_log_path",lambda:None)
    monkeypatch.setattr(c,"stash_title",lambda f:"guild_stash")
    assert not app.start_stash()["ok"]
    app.authorize_task("가방 화폐와 나머지 아이템을 보관하고 잔액 보고")
    assert not app.start_stash()["ok"] and app.manual
    monkeypatch.setattr(c,"stash_title",lambda f:"stash")
    assert app.start_stash()["ok"] and app.storage=="deposit" and not app.manual
    assert app.stash_opened and app.collect_all
    assert not app.start_stash()["ok"]


def test_stash_all_does_not_stop_after_first_free_space(tmp_path):
    app=c.GameComputer(tmp_path,threading.Event())
    app.collect_all=True
    app.space_needed=(2,4)
    cells=np.zeros((5,12),bool)
    cells[3,0]=True
    assert not app.stash_done(cells)
    assert app.stash_done(~np.ones_like(cells))


def test_vendor_ignores_scores_and_keeps_protected_items():
    from play_runtime.inventory import classify
    for name in ("마나 플라스크","생명력 플라스크"):
        assert classify(item(kind="마법",slot="플라스크",name=name,mods="회복량 51% 증가")).action=="review"
    assert classify(item(kind="고유",slot="플라스크",name="고유 플라스크")).action=="review"
    assert classify(item(kind="일반",slot="양손 검",name="원호 칼날",mods="")).action=="review"
    assert classify(item(slot="마법봉",name="진노의 노래",mods="주문 피해 36% 증가\n시전 속도 16% 증가")).action=="review"
    assert classify(item(slot="장갑",mods="공격 시 냉기 피해 10~17 추가\n힘 +17")).action=="review"
    assert classify(item(slot="장갑",name="승리자의 얼굴")).action=="stash"
    assert classify(item(slot="화폐",name="감정 주문서")).action=="stash"

def test_cash_report_requires_selected_tab_and_fresh_token(tmp_path,monkeypatch):
    import time
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    f=np.zeros((576,960,3),np.uint8)
    app.storage="deposit"
    app.gear_reference=f.copy()
    app.collect_all=app.balance_due=True
    app.next_service=app.failures=0
    app.ready=lambda:True
    app.capture=lambda:({},f)
    monkeypatch.setattr(c,"stash_title",lambda _:"stash")
    monkeypatch.setattr(ui,"detect_ui_headers",lambda _:ui.UiHeaderState({"stash","inventory"}))
    monkeypatch.setattr(c.inventory,"tab_rows",lambda _:[("화폐",70),("~price 1",201)])
    monkeypatch.setattr(c.inventory,"selected_tab",lambda _:("화폐",70))
    app.service_prompt(f,time.monotonic(),"캠프")
    assert list(app.service_cards.values())==[("balance",None)]
    token=next(iter(app.service_cards))
    assert not app.report_balance("old","10")["ok"]
    assert app.report_balance(token,"엑잘티드 오브 16개")["ok"]
    assert not app.report_balance(token,"16")["ok"]
    app.service_prompt(f,time.monotonic(),"캠프")
    assert list(app.service_cards.values())==[("close_stash",None)]

def test_return_never_loops_on_successful_click_without_actual_progress(tmp_path,monkeypatch):
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    f=np.zeros((576,960,3),np.uint8)
    app.in_camp=app.cleanup_authorized=True
    app.storage="return"
    app.origin="모래에 휩쓸린 습지"
    app.next_service=app.failures=0
    app.safe_field=lambda _:True
    monkeypatch.setattr(ui,"detect_ui_headers",lambda _:ui.UiHeaderState(set()))
    monkeypatch.setattr(panels,"service_label",lambda f,act,z:(393,162) if act=="open_stash" else None)
    for i in range(4):
        app.service_prompt(f,20*i+1,app.origin)
        if not app.storage:
            break
        app.failures=0
        app.storage="return"
    assert app.storage is None and not app.manual and not app.cleanup_authorized
    assert not app.service_cards


def test_gemini_can_request_storage_even_with_free_bag_space(tmp_path,monkeypatch):
    app=c.GameComputer(tmp_path,threading.Event())
    app.authorize_task("남은 젬과 화폐를 모두 보관")
    assert app.start_stash()["ok"]
    assert app.requested_stash
    f=np.zeros((576,960,3),np.uint8)
    bag=f.copy()
    bag[320:347,622:649]=140
    z="모래에 휩쓸린 습지"
    monkeypatch.setattr(c,"read_latest_zone_from_log",lambda p:z)
    monkeypatch.setattr(c,"find_poe2_log_path",lambda:None)
    monkeypatch.setattr(c.inventory,"in_marsh_camp",lambda f:True)
    monkeypatch.setattr(panels,"service_label",lambda f,action,zone:(393,162) if action=="open_stash" else None)
    app.complete_bag_check(bag,f,z)
    assert app.storage=="open_stash" and app.collect_all and not app.at_camp
    assert not app.requested_stash

def test_gemini_batch_rejects_non_deposit_and_stops_on_failed_cell(tmp_path):
    import time
    app=c.GameComputer(tmp_path,threading.Event())
    app.storage="deposit"
    app.service_cards={"a":("deposit",(0,0)),"b":("deposit",(1,0)),"c":("sell",(2,0))}
    app.service_image=np.zeros((576,960,3),np.uint8)
    app.next_service=time.monotonic()+12
    app.storage_action=Mock(side_effect=[{"ok":True,"stored":True},{"ok":False}])
    assert not app.batch_store(["a","c"])["ok"]
    assert not app.batch_store(["a","a"])["ok"]
    app.storage_action.assert_not_called()
    assert app.batch_store(["a","b"])["stored"]==1
    assert not app.service_cards
    assert not app.batch_store(["a"])["ok"]

def test_currency_tooltip_requires_matching_name_and_real_stack_count():
    inv=c.inventory
    def parts(*values):
        return [{"text":v,"y":i*23} for i,v in enumerate(values)]
    assert inv.currency_stack(parts("엑잘티드 오브","중첩 개수: 16/20"))==("엑잘티드 오브",16)
    assert inv.currency_stack(parts("확장의 오브","중첩 개수: 50/40"))==("확장의 오브",50)
    for lines in [parts("엑잘티드 오브"),parts("중첩 개수: 1/20"),parts("장화","레벨 33"),parts("신성한 오브","중첩 개수: ?/10"),parts("화폐","신성한 오브로 변경","중첩 개수: 2/10")]:
        assert inv.currency_stack(lines) is None


def test_currency_report_does_not_publish_unverified_amount(tmp_path,monkeypatch):
    import time
    app=c.GameComputer(tmp_path,threading.Event())
    f=np.zeros((576,960,3),np.uint8)
    app.storage="deposit"
    app.balance_due=True
    app.next_service=time.monotonic()+10
    app.service_cards={"user":("balance",None)}
    app.ready=lambda:True
    app.capture=lambda:({},f)
    app.gear_reference=f
    app.notice=Mock()
    monkeypatch.setattr(c,"stash_title",lambda f:"stash")
    monkeypatch.setattr(c.inventory,"selected_tab",lambda f:("화폐",70))
    app.currency_counts=lambda:{"엑잘티드 오브":1}
    assert app.report_balance("user","엑잘티드 오브 999개")["ok"]
    report=app.notice.call_args.args[0]
    assert "999" not in report and "엑잘티드 오브 1개" in report and "미확인" in report

def test_large_items_are_not_offered_to_currency_or_skills_tabs(tmp_path,monkeypatch):
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    app.gear_reference=f=np.zeros((576,960,3),np.uint8)
    f[320:428,622:730,2]=45
    f[352:370,660:665]=165
    app.organize_equipment=True
    app.storage="deposit"
    app.collect_all=app.stash_opened=app.cleanup_authorized=True
    app.next_service=app.failures=0
    monkeypatch.setattr(ui,"detect_ui_headers",lambda _:ui.UiHeaderState({"inventory","stash"}))
    monkeypatch.setattr(c.inventory,"selected_tab",lambda _:("화폐",70))
    monkeypatch.setattr(c.inventory,"tab_rows",lambda _:[("화폐",70),("스킬",179),("창고",203),("~price",99)])
    app.service_prompt(f,10,"습지")
    assert list(app.service_cards.values())==[("stash_tab",("창고",203))]
    monkeypatch.setattr(c.inventory,"selected_tab",lambda _:("창고",203))
    app.service_prompt(f,23,"습지")
    points=[p for a,p in app.service_cards.values() if a=="deposit"]
    assert (1,1) in points and (0,0) not in points
    app.failures=5
    app.service_cards.clear()
    app.service_prompt(f,39,"습지")
    assert not app.manual and list(app.service_cards.values())==[("close_stash",None)]

def test_gemini_cleanup_finishes_report_and_returns_to_hunting(tmp_path):
    import time
    app=c.GameComputer(tmp_path,threading.Event())
    app.storage="deposit"
    app.collect_all=app.balance_due=app.cleanup_authorized=True
    app.next_service=time.monotonic()+12
    app.ready=lambda:True
    app.service_cards={"only":("balance",None)}
    app.report_balance=Mock(return_value={"ok":True})
    assert app.continue_cleanup()
    app.report_balance.assert_called_once()
    app.report_balance.reset_mock()
    app.service_cards={"one":("deposit",(1,0)),"two":("deposit",(2,2))}
    assert not app.continue_cleanup()
    app.report_balance.assert_not_called()

def test_balance_hover_does_not_depend_on_unrelated_header_classification(monkeypatch):
    f=np.zeros((576,960,3),np.uint8)
    f[80:100,650:686]=140
    monkeypatch.setattr(c.inventory,"selected_tab",lambda _:("화폐",70))
    assert c.inventory.balance_view(f,f)
    changed=f.copy()
    changed[80:100,650:686]=0
    assert not c.inventory.balance_view(f,changed)
    monkeypatch.setattr(c.inventory,"selected_tab",lambda _:("창고",203))
    assert not c.inventory.balance_view(f,f)


def test_gemini_delegates_equipment_storage_only_in_a_named_private_tab(tmp_path):
    app=c.GameComputer(tmp_path,threading.Event())
    app.ready=lambda:True
    app.storage="deposit"
    app.collect_all=app.cleanup_authorized=True
    app.service_cards={"x":("stash_tab",("창고",203))}
    app.storage_step=Mock()
    assert not app.continue_cleanup()
    app.organize_equipment=True
    assert app.continue_cleanup()
    app.storage_step.assert_called_once_with("x")
    app.service_cards={"y":("stash_tab",("~price 5",215))}
    assert not app.continue_cleanup()

def test_mixed_tabs_require_matching_selected_tab_before_deposit(tmp_path,monkeypatch):
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    f=np.zeros((576,960,3),np.uint8)
    f[320:347,622:676]=130
    app.gear_reference=f
    app.collect_all=app.cleanup_authorized=app.stash_opened=True
    app.storage="deposit"
    app.keep_cells={(0,0):item(slot="화폐",name="엑잘티드 오브"),(1,0):item(slot="스킬 젬",name="미가공 스킬 젬")}
    app.next_service=app.failures=0
    monkeypatch.setattr(ui,"detect_ui_headers",lambda _:ui.UiHeaderState({"inventory","stash"}))
    monkeypatch.setattr(c.inventory,"selected_tab",lambda _:("화폐",70))
    monkeypatch.setattr(c.inventory,"tab_rows",lambda _:[("창고",203),("화폐",70),("스킬",179)])
    app.service_prompt(f,1,"습지")
    assert list(app.service_cards.values())==[("deposit",(0,0))]
    app.capture=lambda:({},f)
    app.ready=lambda:True
    app.in_camp=True
    monkeypatch.setattr(c,"read_latest_zone_from_log",lambda _:"습지")
    monkeypatch.setattr(c,"find_poe2_log_path",lambda:None)
    app.deposit=Mock(return_value={"ok":True,"stored":True})
    assert not app.storage_action("deposit",f,(1,0))["ok"]
    app.deposit.assert_not_called()
    del app.keep_cells[(0,0)]
    app.service_prompt(f,14,"습지")
    assert list(app.service_cards.values())==[("stash_tab",("스킬",179))]
    monkeypatch.setattr(c.inventory,"selected_tab",lambda _:("스킬",179))
    app.service_prompt(f,27,"습지")
    assert list(app.service_cards.values())==[("deposit",(1,0))]


def test_collect_all_timeout_reissues_fresh_choices_once(tmp_path,monkeypatch):
    import ui_header_detector as ui
    from unittest.mock import Mock
    app=c.GameComputer(tmp_path,threading.Event())
    frame=np.full((576,960,3),100,np.uint8)
    app.storage="deposit"
    app.gear_reference=frame.copy()
    app.collect_all=app.stash_opened=app.cleanup_authorized=True
    app.next_service=0
    app.service_cards={"old":("deposit",(3,1))}
    app.failures=4
    monkeypatch.setattr(c,"log_event",Mock())
    monkeypatch.setattr(ui,"detect_ui_headers",lambda _:ui.UiHeaderState({"inventory","stash"}))
    monkeypatch.setattr(c.inventory,"selected_tab",lambda f:("창고",203))
    monkeypatch.setattr(c.inventory,"tab_rows",lambda f:[])
    monkeypatch.setattr(app,"target_tab",lambda p:"창고")
    monkeypatch.setattr(c,"bag_mask",lambda f:np.ones((5,12),bool))
    app.service_prompt(frame,33,"field")
    assert not app.no_stash_space and "old" not in app.service_cards
    assert any(a=="deposit" for a,_ in app.service_cards.values())
    app.failures=4
    app.service_prompt(frame,90,"field")
    assert app.deposit_deferred and not app.no_stash_space
    assert list(app.service_cards.values())==[("close_stash",None)]

def test_resume_only_recovers_interrupted_gem_owner(tmp_path):
    import json
    from play_runtime.controller import pending_gem_review
    log=tmp_path/"session.jsonl"
    def save(pid,resume):
        log.write_text(json.dumps(dict(pid=12,event="gem_result",reason="bag_changed"))+chr(10)+
                       json.dumps(dict(pid=pid,event="end",resume=resume,fault=False))+chr(10))
    save(12,False)
    assert not pending_gem_review(log)
    save(13,True)
    assert not pending_gem_review(log)
    save(12,True)
    assert pending_gem_review(log)

def test_copy_failure_has_specific_stage_and_no_clipboard_payload():
    from pathlib import Path
    src=Path("play_runtime/game_worker.ps1").read_text(encoding="utf-8-sig")
    for stage in ("BAG_CURSOR_CHANGED","BAG_COPY_TIMEOUT","BAG_OWNER_MISMATCH","BAG_INVALID_HEADER"):
        assert stage in src
    assert "error = $copyError" in src


def test_deposit_waits_for_delayed_cell_change(tmp_path,monkeypatch):
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    before=np.full((576,960,3),80,np.uint8)
    after=before.copy()
    after[320:347,622:649]=0
    app.gear_reference=before
    app.capture=Mock(side_effect=[({},before),({},after)])
    app.stop=Mock()
    app.stop.wait.return_value=False
    monkeypatch.setattr(ui,"detect_ui_headers",lambda _:ui.UiHeaderState({"stash","inventory"}))
    assert app.verify_deposit(0,0)["stored"]
    assert app.capture.call_count==2


def test_footprint_returns_mace_and_equipment_sizes():
    from play_runtime import inventory
    mace_ko=item(slot="한손 철퇴",name="가시 몽둥이")
    mace_en="Item Class: One Hand Maces\nRarity: Rare\nSpiked Club\n--------\nItem Level: 34\n--------\n+5 to Strength"
    assert inventory.footprint(mace_ko)==(2,3)
    assert inventory.footprint(mace_en)==(2,3)
    assert inventory.footprint(item(slot="양손 철퇴",name="거대 철퇴"))==(1,4)
    assert inventory.footprint(item(slot="갑옷"))==(2,3)
    assert inventory.footprint(item(slot="장화"))==(2,2)
    assert inventory.footprint(item(slot="마법봉"))==(1,3)
    assert inventory.footprint(item(slot="허리띠"))==(2,1)
    assert inventory.footprint(item(slot="반지"))==(1,1)

    frame=np.full((576,960,3),12,np.uint8)
    frame[82:406,13:337]=86
    for row,col in ((0,0),(2,3),(5,7),(9,10)):
        frame[82+27*row:82+27*(row+1),13+27*col:13+27*(col+1)]=5
    assert inventory.stash_space(frame,1,1)
    assert not inventory.stash_space(frame,*inventory.footprint(mace_ko))


def test_deposit_cell_unchanged_marks_safe_tab_full_and_resets_failures(tmp_path,monkeypatch):
    from play_runtime import inventory
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    frame=np.zeros((576,960,3),np.uint8)
    frame[321:345,624:646]=120
    app.gear_reference=frame.copy()
    app.storage="deposit"
    app.stash_opened=app.in_camp=True
    app.keep_cells={(0,0):item(slot="한손 철퇴",name="가시 몽둥이")}
    app.failures=4
    app.ready=lambda:True
    app.capture=lambda:({},frame)
    app.deposit=Mock(return_value={"ok":False,"stored":False,"free":54,"reason":"cell_unchanged"})
    monkeypatch.setattr(ui,"detect_ui_headers",lambda _:ui.UiHeaderState({"inventory","stash"}))
    monkeypatch.setattr(c,"read_latest_zone_from_log",lambda _:"모래에 휩쓸린 습지")
    monkeypatch.setattr(c,"find_poe2_log_path",lambda:None)
    monkeypatch.setattr(inventory,"selected_tab",lambda _:("창고",203))
    result=app.storage_action("deposit",frame,(0,0))
    assert result=={"ok":False,"stored":False,"free":54,"reason":"cell_unchanged"}
    assert "창고" in app.full_tabs
    assert app.failures==0


def test_stash_full_hold_recovers_only_after_cell_unchanged_and_matching_gear(tmp_path,monkeypatch):
    import json
    from datetime import datetime,timedelta,timezone
    from play_runtime import inventory
    import ui_header_detector as ui
    kst=timezone(timedelta(hours=9))
    shot={"imageWidth":960,"imageHeight":576,"cropWidth":960,"cropHeight":576}
    before=np.zeros((576,960,3),np.uint8)
    before[321:345,624:646]=120
    gear_changed=before.copy()
    gear_changed[100:140,700:740]=200
    reason="보관함 또는 포털 위치를 확인할 수 없어 임의 입력을 중지했습니다."

    flag=tmp_path/"panel_hold.flag"
    flag.touch()
    stamp=datetime.fromtimestamp(flag.stat().st_mtime,kst).isoformat()
    def write_log(events):
        rows=[{"time":stamp,"pid":12,"event":"start"},*events]
        (tmp_path/"session.jsonl").write_text(
            "\n".join(json.dumps(row,ensure_ascii=False) for row in rows)+"\n",
            encoding="utf-8",
        )

    write_log([
        {"time":stamp,"pid":12,"event":"storage","action":"deposit","cell":[0,0],"ok":False,"stored":False,"free":54,"reason":"cell_unchanged"},
        {"time":stamp,"pid":12,"event":"bag_blocked","reason":reason},
    ])
    app=c.GameComputer(tmp_path,threading.Event())
    app.manual=True
    app.storage=None
    app.cleanup_authorized=False
    app.ready=lambda:True
    app.gear_reference=before.copy()
    app.capture=lambda:(shot,before.copy())
    monkeypatch.setattr(ui,"detect_ui_headers",lambda *a:ui.UiHeaderState({"inventory","stash"}))
    monkeypatch.setattr(c,"stash_title",lambda *a:"stash")
    monkeypatch.setattr(c,"personal_tab_selected",lambda *a:True)
    monkeypatch.setattr(c,"read_latest_zone_from_log",lambda *a:"모래에 휩쓸린 습지")
    monkeypatch.setattr(c,"find_poe2_log_path",lambda:None)
    monkeypatch.setattr(inventory,"selected_tab",lambda *a:("창고",203))
    monkeypatch.setattr(inventory,"tab_rows",lambda *a:[("창고",203),("~price 1",215)])
    monkeypatch.setattr(c.bot,"game_window_matches",lambda *a:True)
    log=Mock()
    monkeypatch.setattr(c,"log_event",log)

    assert app.stash_full_hold() is True
    assert app.recover_stash_full_hold().get("ok") is True
    assert not flag.exists()
    assert app.manual is False
    assert "창고" in app.full_tabs
    assert app.no_stash_space is True
    assert any(call.args[:2]==("session","stash_full_hold_recovered") for call in log.call_args_list)

    flag.touch()
    stamp=datetime.fromtimestamp(flag.stat().st_mtime,kst).isoformat()
    write_log([
        {"time":stamp,"pid":12,"event":"storage","action":"deposit","cell":[0,0],"ok":False,"stored":False,"free":54,"reason":"cell_unchanged"},
        {"time":stamp,"pid":12,"event":"bag_blocked","reason":reason},
    ])
    app.manual=True
    app.storage=None
    app.cleanup_authorized=False
    app.full_tabs.clear()
    app.no_stash_space=False
    app.capture=lambda:(shot,gear_changed.copy())
    assert app.stash_full_hold() is True
    assert app.recover_stash_full_hold()=={"ok":False,"reason":"gear_mismatch"}
    assert flag.exists()

    write_log([
        {"time":stamp,"pid":12,"event":"bag_blocked","reason":reason},
    ])
    assert app.stash_full_hold() is False
    assert flag.exists()


def test_sell_retries_transient_fresh_capture_missing(tmp_path,monkeypatch):
    from play_runtime import inventory
    import ui_header_detector as ui
    app=c.GameComputer(tmp_path,threading.Event())
    app.storage="review"
    app.ready=lambda:True
    app.stop.wait=Mock(return_value=False)
    frame=np.zeros((576,960,3),np.uint8)
    frame[321:345,624:646]=120
    app.gear_reference=frame.copy()
    mace_text=item(slot="한손 철퇴",name="가시 몽둥이")
    app.candidate=((0,0),mace_text)
    shot={"imageWidth":960,"imageHeight":576,"cropWidth":960,"cropHeight":576}
    captures=[(shot,frame.copy()),(None,None),(None,None),(shot,frame.copy())]
    app.capture=Mock(side_effect=captures)
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState({"inventory"}))
    monkeypatch.setattr(inventory,"vendor_open",lambda *a:True)
    monkeypatch.setattr(c.bot,"game_window_matches",lambda s:True)
    monkeypatch.setattr(c.bot,"smooth_move_cursor",lambda fn,x,y,**kw:(x,y))
    sent=[]
    def worker(name,params,**kwargs):
        if name=="inspect_bag":
            return {"ok":True,"item":mace_text}
        sent.append((name,params))
        return {"ok":True}
    monkeypatch.setattr(c.bot,"call_worker",worker)
    log=Mock()
    monkeypatch.setattr(c,"log_event",log)

    assert app.read_cell(frame,(0,0),sell=True)==mace_text
    assert sent==[("stash_deposit",{"col":0,"row":0,"x":636,"y":334})]
    assert app.capture.call_count==4
    assert not any(call.args[:2]==("session","sell_guard_failed") for call in log.call_args_list)


def test_sell_rechecks_unhovered_slot_when_tall_item_tooltip_occludes_cell(tmp_path,monkeypatch):
    from play_runtime import inventory
    import ui_header_detector as ui
    shot={"imageWidth":960,"imageHeight":576,"cropWidth":960,"cropHeight":576}
    before=np.zeros((576,960,3),np.uint8)
    x,y=636+27*2,334
    before[y-12:y+12,x-12:x+12]=120
    occluded=before.copy()
    occluded[y-12:y+12,x-12:x+12]=245
    changed=before.copy()
    changed[y-12:y+12,x-12:x+12]=0

    bow_text=item(slot="활",name="사냥꾼의 활")
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState({"inventory"}))
    monkeypatch.setattr(inventory,"vendor_open",lambda *a:True)
    monkeypatch.setattr(c.bot,"game_window_matches",lambda s:True)

    # 1) 호버 중 툴팁이 셀을 가렸지만, 중립 위치(480, 268) 이동 후 미호버 화면이 일치하면 dest 복귀 후 판매
    app=c.GameComputer(tmp_path/"ok",threading.Event())
    app.storage="review"
    app.ready=lambda:True
    app.stop.wait=Mock(return_value=False)
    app.gear_reference=before.copy()
    app.candidate=((2,0),bow_text)
    app.capture=Mock(side_effect=[(shot,before.copy()),(shot,occluded.copy()),(shot,before.copy())])
    moves=[]
    def move_cursor(fn,mx,my,**kw):
        moves.append((mx,my))
        return (mx,my)
    monkeypatch.setattr(c.bot,"smooth_move_cursor",move_cursor)
    sent=[]
    def worker(name,params,**kwargs):
        if name=="inspect_bag":
            return {"ok":True,"item":bow_text}
        sent.append((name,params))
        return {"ok":True}
    monkeypatch.setattr(c.bot,"call_worker",worker)
    log=Mock()
    monkeypatch.setattr(c,"log_event",log)

    assert app.read_cell(before,(2,0),sell=True)==bow_text
    assert moves==[(x,y),(480,268),(x,y),(480,268)]
    assert sent==[("stash_deposit",{"col":2,"row":0,"x":x,"y":y})]
    assert not any(call.args[:2]==("session","sell_guard_failed") for call in log.call_args_list)

    # 2) 중립 위치 이동 후 미호버 화면마저 다르면 bag_item_changed 로 안전 차단
    app2=c.GameComputer(tmp_path/"changed",threading.Event())
    app2.storage="review"
    app2.ready=lambda:True
    app2.stop.wait=Mock(return_value=False)
    app2.gear_reference=before.copy()
    app2.candidate=((2,0),bow_text)
    app2.capture=Mock(side_effect=[(shot,before.copy()),(shot,occluded.copy()),(shot,changed.copy())])
    moves.clear()
    sent.clear()
    log2=Mock()
    monkeypatch.setattr(c,"log_event",log2)

    assert app2.read_cell(before,(2,0),sell=True) is None
    assert moves==[(x,y),(480,268),(480,268)]
    assert sent==[]
    assert any(
        call.args[:2]==("session","sell_guard_failed") and call.kwargs.get("reason")=="bag_item_changed"
        for call in log2.call_args_list
    )


def test_identify_skip_transitions_to_open_vendor_and_sells_identified_gear(tmp_path,monkeypatch):
    from play_runtime import inventory
    import ui_header_detector as ui
    log=Mock()
    monkeypatch.setattr(c,"log_event",log)
    app=c.GameComputer(tmp_path,threading.Event())
    shot={"imageWidth":960,"imageHeight":576,"cropWidth":960,"cropHeight":576}
    bow_frame=np.zeros((576,960,3),np.uint8)
    # 2x4 bow occupying columns 2..3, rows 0..3
    bow_frame[321:425,678:728]=120
    after_sale=np.zeros((576,960,3),np.uint8)
    sold_flag=[False]

    app.origin="모래에 휩쓸린 습지"
    app.in_camp=True
    app.collect_all=True
    app.cleanup_authorized=True
    app.identify_approached=True
    app.storage="identify"
    app.failures=2
    app.next_service=0
    app.gear_reference=bow_frame.copy()
    app.ready=lambda:True
    app.safe_field=lambda f:True
    app.capture=lambda:(shot,after_sale.copy() if sold_flag[0] else bow_frame.copy())
    app.stop.wait=lambda _:False
    clock=[10.0]
    monkeypatch.setattr(c.time,"monotonic",lambda:clock[0])

    panels_state=[set()]
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState(set(panels_state[0])))
    monkeypatch.setattr(c,"read_latest_zone_from_log",lambda _:app.origin)
    monkeypatch.setattr(c,"find_poe2_log_path",lambda:None)
    monkeypatch.setattr(inventory,"npc_point",lambda f,action,*a:(445,279) if action=="open_vendor" else None)
    monkeypatch.setattr(inventory,"vendor_dialog_trade",lambda *a:None)
    monkeypatch.setattr(inventory,"vendor_exit",lambda *a:None)
    monkeypatch.setattr(inventory,"hood_exit",lambda *a:None)
    monkeypatch.setattr(inventory,"vendor_open",lambda f,p:p=={"inventory"})
    monkeypatch.setattr(c.bot,"game_window_matches",lambda s:True)
    monkeypatch.setattr(c.bot,"smooth_move_cursor",lambda fn,x,y,**kw:(x,y))

    bow_text=item(slot="활",name="사냥꾼의 활")
    def worker(name,params,**kwargs):
        if name=="inspect_bag":
            return {"ok":True,"item":bow_text}
        if name=="stash_deposit":
            sold_flag[0]=True
            return {"ok":True}
        return {"ok":True}
    monkeypatch.setattr(c.bot,"call_worker",worker)
    monkeypatch.setattr(app,"merchant_gold",lambda f:140 if sold_flag[0] else 100)

    # 1) 3rd identify failure skips to open_vendor instead of open_stash
    assert app.service_prompt(bow_frame,clock[0],app.origin) is None
    assert app.storage=="open_vendor" and app.failures==0
    assert any(
        call.args[:2]==("session","merchant_skipped") and call.kwargs.get("reason")=="identify"
        for call in log.call_args_list
    )

    # 2) Next prompt offers open_vendor (Zarka) -> enters review -> sells identified bow
    clock[0]=25.0
    assert app.service_prompt(bow_frame,clock[0],app.origin)
    assert list(app.service_cards.values())==[("open_vendor",(445,279))]
    assert app.continue_cleanup()
    assert app.storage=="review"

    panels_state[0]={"inventory"}
    app.next_service=0
    clock[0]=40.0
    assert app.service_prompt(bow_frame,clock[0],app.origin)
    assert set(app.service_cards.values())=={("sell",(2,0)),("keep",(2,0))}
    sale=app.storage_action("sell",bow_frame,(2,0))
    assert sale.get("sold") and sale["goldGain"]==40

    # 3) If open_vendor itself fails >=4 after vendor_approached, it then falls back to open_stash
    panels_state[0]=set()
    app.storage="open_vendor"
    app.vendor_approached=True
    app.failures=3
    app.next_service=0
    clock[0]=55.0
    monkeypatch.setattr(inventory,"npc_point",lambda *a:None)
    assert app.service_prompt(bow_frame,clock[0],app.origin) is None
    assert app.storage=="open_stash" and app.failures==0
    assert any(
        call.args[:2]==("session","merchant_skipped") and call.kwargs.get("reason")=="open_vendor"
        for call in log.call_args_list
    )


def test_camp_identify_missing_offers_extra_camp_approach_once_then_continues(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from play_runtime import inventory
    import ui_header_detector as ui
    log=Mock()
    monkeypatch.setattr(c,"log_event",log)
    app=c.GameComputer(tmp_path,threading.Event())
    shot={"imageWidth":960,"imageHeight":576,"cropWidth":960,"cropHeight":576}
    frame=np.full((576,960,3),70,np.uint8)
    app.origin="모래에 휩쓸린 습지"
    app.in_camp=True
    app.cleanup_authorized=True
    app.storage="camp_approach"
    app.next_service=0
    app.failures=0
    app.ready=lambda:True
    app.safe_field=lambda f:True
    app.capture=lambda:(shot,frame)
    clock=[10.0]
    monkeypatch.setattr(c.time,"monotonic",lambda:clock[0])

    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState(set()))
    monkeypatch.setattr(c,"read_latest_zone_from_log",lambda _:app.origin)
    monkeypatch.setattr(c,"find_poe2_log_path",lambda:None)
    monkeypatch.setattr(c,"marsh_camp",lambda f,z:False)
    monkeypatch.setattr(inventory,"in_marsh_camp",lambda f:True)
    monkeypatch.setattr(c.bot,"game_window_matches",lambda s:True)
    monkeypatch.setattr(c.bot,"ground_label_at",lambda *a:False)
    monkeypatch.setattr(c.bot,"build_interaction_zones_bgr",lambda f:SimpleNamespace(forbidden=np.zeros((576,960),bool)))
    monkeypatch.setattr(c.bot,"img_to_screen_xy",lambda x,y,s:(x,y))
    monkeypatch.setattr(c.bot,"smooth_click",lambda fn,x,y,**kw:fn("click",{"x":x,"y":y}))
    monkeypatch.setattr(c.bot,"call_worker",Mock(return_value={"ok":True}))

    # Initial camp_approach transitions to identify without setting identify_approached
    assert app.service_prompt(frame,clock[0],app.origin)
    assert list(app.service_cards.values())==[("camp_approach",None)]
    assert app.continue_cleanup()
    assert app.storage=="identify" and not app.identify_approached and app.failures==0

    # Identify misses on first check -> offers one extra camp_approach in camp
    npc_target={"identify":None,"open_vendor":(445,279)}
    monkeypatch.setattr(inventory,"npc_point",lambda f,action,*a:npc_target.get(action))
    app.next_service=0
    clock[0]=20.0
    assert app.service_prompt(frame,clock[0],app.origin)
    assert list(app.service_cards.values())==[("camp_approach",None)]
    assert app.continue_cleanup()
    assert app.storage=="identify" and app.identify_approached and app.failures==0

    # After extra camp_approach, if identify label appears, it proceeds to identify
    npc_target["identify"]=(364,265)
    app.next_service=0
    clock[0]=30.0
    assert app.service_prompt(frame,clock[0],app.origin)
    assert list(app.service_cards.values())==[("identify",(364,265))]

    # If identify label still stays missing, camp_approach is NOT repeated; 3 misses move to open_vendor
    npc_target["identify"]=None
    app.service_cards.clear()
    app.failures=0
    for ts in (40.0,55.0):
        clock[0]=ts
        app.next_service=0
        assert app.service_prompt(frame,clock[0],app.origin) is None
        assert app.storage=="identify"
    clock[0]=70.0
    app.next_service=0
    assert app.service_prompt(frame,clock[0],app.origin) is None
    assert app.storage=="open_vendor" and app.failures==0

    # Next prompt in open_vendor finds Zarka immediately
    clock[0]=85.0
    app.next_service=0
    assert app.service_prompt(frame,clock[0],app.origin)
    assert list(app.service_cards.values())==[("open_vendor",(445,279))]

    # reset() clears identify_approached
    app.reset()
    assert not app.identify_approached


def test_camp_and_town_return_approach_and_fall_back_to_waypoint_without_timeout(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from play_runtime import farm_travel
    import ui_header_detector as ui

    log=Mock()
    monkeypatch.setattr(c,"log_event",log)
    clock=[10.0]
    monkeypatch.setattr(c.time,"monotonic",lambda:clock[0])

    # Case 1: Marsh camp return when portal is not visible and stash anchor is outside (314..435)
    app=c.GameComputer(tmp_path/"camp",threading.Event())
    shot={"imageWidth":960,"imageHeight":576,"cropWidth":960,"cropHeight":576}
    field=np.full((576,960,3),65,np.uint8)
    wp_map=np.zeros((576,960,3),np.uint8)
    cv2.circle(wp_map,(210,180),12,(240,150,70),-1)
    cv2.circle(wp_map,(612,32),6,(40,40,190),-1)

    state={"panels":set(),"frame":field,"zone":"모래에 휩쓸린 습지","in_camp_safe":True}
    app.origin="모래에 휩쓸린 습지"
    app.in_camp=True
    app.cleanup_authorized=True
    app.storage="return"
    app.next_service=0
    app.failures=0
    app.ready=lambda:True
    app.safe_field=lambda f:True
    app.capture=lambda:(shot,state["frame"])
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState(state["panels"]))
    monkeypatch.setattr(c,"camp_safe",lambda f,z:state["in_camp_safe"])
    monkeypatch.setattr(c,"marsh_camp",lambda f,z:state["in_camp_safe"])
    monkeypatch.setattr(c,"read_latest_zone_from_log",lambda p:state["zone"])
    monkeypatch.setattr(c,"find_poe2_log_path",lambda:None)
    monkeypatch.setattr(panels,"service_label",lambda f,act,z:(164,126) if act=="open_stash" else None)
    monkeypatch.setattr(panels,"close_point",lambda f,x,y:(x,y)==(612,32) and state["panels"]=={"waypoint"})
    monkeypatch.setattr(farm_travel,"waypoint_name",lambda f,verified=None:(260,310))
    monkeypatch.setattr(farm_travel,"destination_visible",lambda f,name,pt,trade=False:pt==(210,180) and name=="모래에 휩쓸린 습지")
    monkeypatch.setattr(c.bot,"game_window_matches",lambda s:True)
    monkeypatch.setattr(c.bot,"ground_label_at",lambda *a:False)
    monkeypatch.setattr(c.bot,"build_interaction_zones_bgr",lambda f:SimpleNamespace(forbidden=np.zeros((576,960),bool)))
    monkeypatch.setattr(c.bot,"img_to_screen_xy",lambda x,y,s:(x,y))
    monkeypatch.setattr(c.bot,"smooth_move_cursor",lambda fn,x,y,**kw:(x,y))

    clicks=[]
    def worker(name,params):
        clicks.append((name,params))
        if name=="click" and params["x"]==260 and params["y"]==310:
            state["panels"]={"waypoint"}
            state["frame"]=wp_map
        elif name=="click" and params["x"]==210 and params["y"]==180:
            state["panels"]=set()
            state["frame"]=field
            state["in_camp_safe"]=False
        return {"ok":True}
    monkeypatch.setattr(c.bot,"smooth_click",lambda fn,x,y,**kw:fn("click",{"x":x,"y":y}))
    monkeypatch.setattr(c.bot,"call_worker",worker)

    # Step 1: portal missing -> walks safely via portal_approach first
    assert app.service_prompt(state["frame"],clock[0],state["zone"])
    assert list(app.service_cards.values())[0][0]=="portal_approach"
    assert app.continue_cleanup()
    assert app.portal_approached and app.storage=="return"

    # Step 2: portal still missing -> switches to return_waypoint and opens waypoint
    clock[0]=20.0
    app.next_service=0
    assert app.service_prompt(state["frame"],clock[0],state["zone"])
    assert list(app.service_cards.values())==[("return_waypoint",(260,310))]
    assert app.storage=="return_waypoint"
    assert app.continue_cleanup()
    assert state["panels"]=={"waypoint"}

    # Step 3: waypoint panel open -> auto-hovers blue marker and travels to origin
    clock[0]=30.0
    app.next_service=0
    assert app.service_prompt(state["frame"],clock[0],state["zone"])
    assert list(app.service_cards.values())==[("waypoint_hover",(210,180))]
    assert app.continue_cleanup()

    clock[0]=40.0
    app.next_service=0
    assert app.service_prompt(state["frame"],clock[0],state["zone"])
    assert list(app.service_cards.values())==[("waypoint_travel",(210,180))]
    assert app.continue_cleanup()
    assert app.storage=="returning"

    # Step 4: outside camp in origin -> resumes hunting without bag_check_deferred
    clock[0]=50.0
    app.next_service=0
    assert app.service_prompt(state["frame"],clock[0],state["zone"]) is None
    assert app.storage is None and not app.cleanup_authorized
    assert not any(call.args[:2]==("session","bag_check_deferred") for call in log.call_args_list)

    # Case 2: In Town ("지구라트 야영지"), even if failures >= 5, never aborts with bag_check_deferred;
    # uses portal_approach -> waypoint -> act tab switch -> hover -> travel -> resume.
    town_app=c.GameComputer(tmp_path/"town",threading.Event())
    town_state={"panels":set(),"frame":field,"zone":"지구라트 야영지","act":"act1"}
    town_app.origin="모래에 휩쓸린 습지"
    town_app.in_camp=False
    town_app.cleanup_authorized=True
    town_app.storage="return"
    town_app.failures=5
    town_app.next_service=0
    town_app.ready=lambda:True
    town_app.safe_field=lambda f:True
    town_app.capture=lambda:(shot,town_state["frame"])
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState(town_state["panels"]))
    monkeypatch.setattr(c,"read_latest_zone_from_log",lambda p:town_state["zone"])
    monkeypatch.setattr(panels,"close_point",lambda f,x,y:(x,y)==(612,32) and town_state["panels"]=={"waypoint"})
    monkeypatch.setattr(farm_travel,"destination_visible",lambda f,name,pt,trade=False:town_state["act"]=="act2" and pt==(210,180) and name=="모래에 휩쓸린 습지")
    def town_worker(name,params):
        if name=="click" and params["x"]==260 and params["y"]==310:
            town_state["panels"]={"waypoint"}
            town_state["frame"]=wp_map
        elif name=="click" and (params["x"],params["y"]) in ((438,53),(480,53),(522,53)):
            town_state["act"]="act2" if params["x"]==480 else "other"
        elif name=="click" and params["x"]==210 and params["y"]==180 and town_state["act"]=="act2":
            town_state["panels"]=set()
            town_state["frame"]=field
            town_state["zone"]="모래에 휩쓸린 습지"
        return {"ok":True}
    monkeypatch.setattr(c.bot,"call_worker",town_worker)

    # failures=5 in town must NOT defer to None; transitions smoothly to return_waypoint
    clock[0]=10.0
    assert town_app.service_prompt(town_state["frame"],clock[0],town_state["zone"]) is None
    assert town_app.storage=="return_waypoint"
    clock[0]=15.0
    town_app.next_service=0
    assert town_app.service_prompt(town_state["frame"],clock[0],town_state["zone"])
    assert list(town_app.service_cards.values())==[("return_waypoint",(260,310))]
    assert town_app.continue_cleanup()
    assert town_state["panels"]=={"waypoint"}

    # Walk through hover miss on act1 -> switch act1 -> switch act2 -> hover hit -> travel
    for t in range(20,90,5):
        clock[0]=float(t)
        town_app.next_service=0
        town_app.service_prompt(town_state["frame"],clock[0],town_state["zone"])
        if town_app.service_cards:
            town_app.continue_cleanup()
        if town_app.storage is None:
            break
    assert town_state["zone"]=="모래에 휩쓸린 습지"
    assert town_app.storage is None and not town_app.cleanup_authorized

    # Case 3: live.Live.local_storage allows waypoint/portal_approach return actions
    import queue,time
    from play_runtime import live
    client=live.Live(tmp_path/"live",threading.Event(),queue.Queue())
    for act in ("portal_approach","return_waypoint","waypoint_hover","waypoint_travel","waypoint_tab","waypoint_close"):
        stepped=[]
        dummy=SimpleNamespace(service_cards={"k1":(act,(10,10))},candidate=None,service_image=None,
                              manual=False,ready=lambda:True,next_service=time.monotonic()+60.0,
                              storage_step=lambda k,a=act:stepped.append(a))
        client.local_storage(dummy)
        assert stepped==[act],act



