import json
import numpy as np
from play_runtime import boot_purchase as order


def sample():
    return {"name":"테스트 장화", "exalted":1, "mods":["냉기 저항 +20%","이동 속도 15% 증가"],"requirements":["레벨 33","힘 26"],"evasion":78}


def test_offer_must_match_every_condition():
    old=sample()
    assert order.matches(old,dict(old,mods=old["mods"][::-1]))
    for field,value in [("name","다른 장화"),("exalted",2),("evasion",45),("mods",["냉기 저항 +10%"]),("requirements",["레벨 55"])]:
        assert not order.matches(old,dict(old,**{field:value}))


def test_verified_price_and_stats_required_for_purchase():
    body="테스트 장화 이동 속도 15% 증가 냉기 저항 +20% 회피 78"
    assert order.tooltip_matches(sample(),body+" 가격 1 엑잘티드 오브",True)
    assert not order.tooltip_matches(sample(),body+" 가격 11 엑잘티드 오브",True)
    assert not order.tooltip_matches(sample(),body+" 가격 1 카오스 오브",True)
    assert not order.tooltip_matches(sample(),body.replace("+20%","+120%"),False)


def test_space_must_be_a_contiguous_rectangle():
    mask=np.ones((5,12),bool)
    mask[::2,::2]=False
    assert order.free_slot(mask) is None
    mask[2:4,5:7]=False
    assert order.free_slot(mask)==(5,2)


def test_only_acknowledged_offer_authorizes_order(tmp_path):
    p=order.Purchase(tmp_path)
    assert not p.authorize("다른 장화로 구매해")
    assert not p.authorize("장화 구매 장착 | 테스트 장화 | 1 | 기존 장화")
    folder=tmp_path/"gear"
    folder.mkdir()
    (folder/"abc.json").write_text(json.dumps(dict(id="abc",slot="boots",offer=sample(),current=dict(name="기존 장화"))))
    assert p.authorize("장화 구매 장착 | 테스트 장화 | 1 | 기존 장화")
    assert p.stage=="lookup"
    assert not p.authorize("장화 구매 장착 | 테스트 장화 | 1 | 기존 장화")
    p.mark("buy_sent")
    assert not order.Purchase(tmp_path).authorize("장화 구매 장착 | 테스트 장화 | 1 | 기존 장화")


def test_gemini_purchase_swap_and_verified_storage(tmp_path,monkeypatch):
    from unittest.mock import Mock
    from types import SimpleNamespace
    import time,ui_header_detector as ui
    p=order.Purchase(tmp_path)
    p.item=sample()
    p.previous="기존 장화"
    p.expires=time.time()+60
    p.token="order"
    p.stage="seller"
    before=np.zeros((576,960,3),np.uint8)
    bought=before.copy()
    bought[320:374,622:676]=155
    equipped=bought.copy()
    equipped[197:240,830:870]=190
    app=Mock(manual=False,storage="purchase")
    app.stop.is_set.return_value=app.stop.wait.return_value=False
    app.ready.return_value=True
    app.capture.return_value=({},before)
    monkeypatch.setattr(order,"in_hideout",lambda:True)
    monkeypatch.setattr(order,"detect_ui_headers",lambda f:SimpleNamespace(visible_panels={"inventory"}))
    monkeypatch.setattr(order,"merchant_visible",lambda f:f is before)
    monkeypatch.setattr(order,"stash_title",lambda f:None)
    monkeypatch.setattr(order,"log_event",Mock())
    monkeypatch.setattr(order,"hover_match",Mock(return_value=True))
    monkeypatch.setattr(order,"settle",Mock(side_effect=[bought,equipped]))
    send=Mock(return_value=True)
    monkeypatch.setattr(order,"transfer",send)
    assert not p.step(app,"wrong","buy",200,200)["ok"]
    assert not p.step(app,p.token,"buy",854,220)["ok"]
    send.assert_not_called()
    assert p.step(app,p.token,"buy",200,200)["stage"]=="bought"
    assert not p.step(app,p.token,"buy",200,200)["ok"]
    app.capture.return_value=({},bought)
    assert p.step(app,p.token,"equip")["stage"]=="equipped"
    assert send.call_count==2
    assert order.only_boot_changed(before,equipped)
    equipped[80:125,650:681]=140
    assert not order.only_boot_changed(before,equipped)
    p.mark("storage_pending")
    app.keep_cells={}
    app.stash_opened=False
    app.storage="return"
    assert p.prompt(app,time.monotonic()) is None
    assert order.read(p.order_file)["stage"]=="stored"


def test_missing_listing_ends_without_spending(tmp_path,monkeypatch):
    from unittest.mock import Mock
    import time
    p=order.Purchase(tmp_path)
    p.item=sample()
    p.previous="기존 장화"
    p.token="abc"
    p.stage="lookup"
    p.expires=time.time()+60
    monkeypatch.setattr(order,"lookup",lambda *args:None)
    monkeypatch.setattr(order,"log_event",Mock())
    send=Mock()
    monkeypatch.setattr(order.bot,"call_worker",send)
    assert not p.check(38)["ok"] and p.stage is None
    assert order.read(p.order_file)["stage"]=="unavailable"
    send.assert_not_called()


def test_market_requires_verified_title_and_separate_search_controls(monkeypatch):
    from play_runtime import panels
    from unittest.mock import Mock
    monkeypatch.setattr(panels,"close_point",lambda *args:True)
    frame=np.zeros((576,960,3),np.uint8)
    monkeypatch.setattr(order,"words",lambda _: "시장")
    assert order.market_visible(frame)
    monkeypatch.setattr(order,"words",lambda _: "설정")
    assert not order.market_visible(frame)
    assert order.market_control("type",None)==(178,93)
    assert order.market_control("filter",(826,220)) is None
    assert order.market_control("travel",None) is None


def test_market_row_match_is_unique_and_verifies_price():
    from unittest.mock import Mock
    import numpy as np
    from unittest.mock import patch
    image=np.zeros((576,960,3),dtype=np.uint8)
    item=dict(name="테스트 장화",mods=["화염 저항 +15%","마나 +11"],exalted=1)
    def check(price,title="테스트 장화",second="마나 +11",binary="다른 장화"):
        reader=Mock()
        reader.recognize_bgr.side_effect=[[dict(text=t)] for t in
            (price,title,title,"화염 저항 +15%",second,"엑잘티드 오브",binary,binary)]
        with patch.object(order,"log_event"):
            return order.market_row(reader,image,175,item)
    assert check("1)")
    assert check("1X","오독 장화",binary="테스트 장화")
    assert not check("IX")
    assert not check("11X")
    assert not check("1X","다른 장화")
    assert not check("1X",second="마나 +10")
    assert order.travel_target([175])==(852,175)
    assert order.travel_target([175,360]) is None
    assert order.travel_target([]) is None


def test_danger_does_not_consume_portal_attempts(tmp_path,monkeypatch):
    import time
    from unittest.mock import Mock
    p=order.Purchase(tmp_path)
    p.stage="town"
    p.item=sample()
    p.token="order"
    p.expires=time.time()+60
    monkeypatch.setattr(order,"trade_zone",lambda:False)
    app=Mock(root=tmp_path,manual=False,storage=None,passive_choice=None)
    app.busy.return_value=app.stop.is_set.return_value=False
    app.safe_field.return_value=False
    monkeypatch.setattr(order,"read",lambda path:dict(mode="MOVE",currentZone="field"))
    assert p.prompt(app,10) is None and p.attempts==0
    assert not p.step(app,"order","town")["ok"]
    assert app.storage is None


def test_town_handoff_has_one_owner(tmp_path,monkeypatch):
    import time
    from unittest.mock import Mock
    p=order.Purchase(tmp_path)
    monkeypatch.setattr(order,"log_event",Mock())
    p.item=sample()
    p.previous="기존 장화"
    p.token="test"
    p.stage="town"
    p.expires=time.time()+600
    monkeypatch.setattr(order,"trade_zone",lambda:False)
    app=Mock(root=tmp_path,manual=False,storage=None,passive_choice=None)
    app.stop.is_set.return_value=app.busy.return_value=False
    monkeypatch.setattr(p,"can_depart",lambda a:True)
    monkeypatch.setattr(order,"read",lambda _path:{"currentZone":"field"})
    assert p.step(app,p.token,"town")["ok"]
    assert app.cleanup_authorized and app.storage=="town_portal"
    assert p.step(app,p.token,"market")["state"]=="waiting_for_town"
    assert app.storage=="town_portal"
    p.halt(app,"cancel")
    assert app.storage is None and not app.cleanup_authorized


def test_search_sequence_recovers_from_premature_buy(tmp_path):
    from unittest.mock import Mock
    import time
    p=order.Purchase(tmp_path)
    p.item=sample()
    p.previous="기존 장화"
    p.expires=time.time()+60
    p.token="order"
    p.mark("search")
    app=Mock(manual=False,storage="purchase")
    app.stop.is_set.return_value=False
    for expected in ("type","submit","travel"):
        answer=p.step(app,p.token,"buy")
        assert not answer["ok"] and answer["nextAction"]==expected
        assert p.stage=="search"
        if expected=="type":
            p.typed=True
        else:
            p.submitted=True
    app.capture.assert_not_called()
    assert not p.step(app,"wrong","travel")["ok"]


def test_combined_replacements_account_for_removed_stats_and_two_distinct_rings():
    from play_runtime.gear_advice import evaluate_set
    old={"ring_left":["번개 저항 +20%","민첩 +10"],"ring_right":["화염 저항 +20%"]}
    rows={"ring_left":dict(listing="a",exalted=1,mods=["화염 저항 +20%"]),
          "ring_right":dict(listing="b",exalted=1,mods=["모든 원소 저항 +20%","민첩 +10"])}
    stats=dict(total=[70,35,75],caps=[75]*3,attributes=[27,147,32],required=[26,145,32])
    plan=evaluate_set(stats,old,rows)
    assert plan["order"]==["ring_right","ring_left"]
    assert plan["resistance"]["after"]==[90,55,75]
    assert plan["resistance"]["net"]==25
    assert plan["attributes"]==[27,147,32]
    assert not evaluate_set(stats,old,dict(rows,ring_left=rows["ring_right"]))
    assert not evaluate_set(stats,old,dict(rows,quiver=rows["ring_left"]))
    rows["ring_right"]["mods"]=["모든 원소 저항 +20%"]
    assert not evaluate_set(stats,old,rows)


def test_trade_town_requires_visit_and_excludes_field_camp_and_sellers(tmp_path):
    log=tmp_path/"client.txt"
    log.write_text("[SCENE] Set Source [테스트 야영지]\n[SCENE] Set Source [판매자 은신처]\n[SCENE] Set Source [테스트 필드]\n",encoding="utf8")
    assert order.trade_destination(log)=="테스트 야영지"
    log.write_text("[SCENE] Set Source [테스트 필드]\n",encoding="utf8")
    assert order.trade_destination(log) is None


def test_waypoint_crosschecks_weak_template_against_text_and_blue(monkeypatch):
    from play_runtime import farm_travel as travel
    f=np.zeros((576,960,3),np.uint8)
    f[210:280,320:385]=(220,130,80)
    row=dict(x=340,y=238,w=24,h=12,score=.65,text="거점")
    monkeypatch.setattr(travel,"_match_local_labels",lambda frame:("",[row]))
    monkeypatch.setattr(travel,"passive_text",lambda frame:[dict(text="거점")])
    assert travel.waypoint_name(f)==(352,244)
    assert travel.waypoint_name(f*0) is None
    monkeypatch.setattr(travel,"passive_text",lambda frame:[dict(text="체크포인트")])
    assert travel.waypoint_name(f) is None


def test_order_storage_dependency_has_only_its_own_tools(tmp_path):
    p=order.Purchase(tmp_path)
    p.stage="town"
    assert p.allows("computer_route_items","deposit")
    assert p.allows("computer_balance","deposit")
    assert not p.allows("computer_route_items","purchase")
    assert not p.allows("computer_click","deposit")
    p.stage="search"
    assert not p.allows("computer_storage","purchase")
    p.stage="storage_pending"
    assert p.allows("computer_storage","open_stash")


def test_attributes_shift_only_verified_nodes_and_keep_required_floor():
    from play_runtime.gear_advice import attribute_plan
    assert attribute_plan([12,147,39],[26,130,32],[0,4,1],5)==[3,2,0]
    assert attribute_plan([37,147,39],[26,145,32],[2,4,1],5)==[0,7,0]
    assert attribute_plan([12,147,32],[26,140,32],[0,1,0],5) is None
    assert attribute_plan([12,147,32],[26,140,32],[0,1,0],0) is None


def test_waypoint_recheck_tolerates_alignment_jitter_only(monkeypatch):
    from play_runtime import farm_travel as t
    f=np.zeros((576,960,3),np.uint8)
    f[180:260,240:310]=(220,130,80)
    row=dict(x=264,y=222,w=24,h=12,score=.65,text="거점")
    monkeypatch.setattr(t,"_match_local_labels",lambda frame:("",[row]))
    assert t.same_waypoint(f,(276,227))
    assert not t.same_waypoint(f,(260,226))
    assert not t.same_waypoint(f*0,(276,227))
    row["text"]="체크포인트"
    assert not t.same_waypoint(f,(276,227))


def test_trade_marker_detects_square_only_and_rejects_ambiguity():
    import cv2
    from play_runtime import farm_travel as t
    f=np.zeros((576,960,3),np.uint8)
    cv2.circle(f,(155,220),12,(255,255,255),2)
    assert t.town_marker(f) is None
    cv2.rectangle(f,(370,143),(394,167),(255,255,255),2)
    assert np.linalg.norm(np.array(t.town_marker(f))-(382,155))<3
    cv2.rectangle(f,(470,243),(494,267),(255,255,255),2)
    assert t.town_marker(f) is None


def test_trade_tooltip_normalized_title_never_accepts_different_town(monkeypatch):
    from play_runtime import farm_travel as t
    f=np.zeros((576,960,3),np.uint8)
    monkeypatch.setattr(t,"passive_text",lambda p:[{"text":"테스트 마을"}] if p.mean()>200 else [])
    assert t.destination_visible(f,"테스트 마을",(410,230),trade=True)
    assert not t.destination_visible(f,"다른 마을",(410,230),trade=True)
    assert not t.destination_visible(f,"테스트 마을",(410,230))


def test_seller_open_with_full_bag_enters_cleanup_not_buy(tmp_path,monkeypatch):
    from unittest.mock import Mock
    import time
    f=np.zeros((576,960,3),np.uint8)
    f[320:455,622:946]=130
    p=order.Purchase(tmp_path)
    p.token="order"
    p.previous="기존 장화"
    p.item=sample()
    p.expires=time.time()+30
    app=Mock(manual=False,storage="purchase")
    app.capture.return_value=({},f)
    app.stop.is_set.return_value=False
    monkeypatch.setattr(order,"in_hideout",lambda:True)
    monkeypatch.setattr(order,"merchant_visible",lambda f:True)
    p.resume_seller(f)
    assert p.stage=="make_space"
    assert not p.step(app,p.token,"buy",200,200)["ok"]
    assert p.allows("computer_route_items","deposit")
    f[320:374,622:676]=0
    p.resume_seller(f)
    assert p.stage=="seller"


def test_trade_title_reads_center_without_decoration(monkeypatch):
    f=np.zeros((576,960,3),np.uint8)
    monkeypatch.setattr(order,"merchant_close",lambda frame:(475,94))
    monkeypatch.setattr(order,"words",lambda patch:"상인" if patch.shape[1]==90 else "7 - 상인")
    assert order.merchant_visible(f)
    monkeypatch.setattr(order,"words",lambda patch:"상인 보관함")
    assert not order.merchant_visible(f)


def test_private_stash_excludes_guild_and_needs_exact_second_read(monkeypatch):
    from play_runtime import panels
    f=np.full((576,960,3),90,np.uint8)
    f[160:173,434:470]=5
    monkeypatch.setattr(panels,"passive_text",lambda patch:[dict(text="보관함")])
    assert panels.private_label(f,452,166)==(452,166)
    f[160:173,413:435]=5
    assert panels.private_label(f,452,166) is None
    f[160:173,413:434]=90
    monkeypatch.setattr(panels,"passive_text",lambda patch:[dict(text="길드 보관함")])
    assert panels.private_label(f,452,166) is None


def test_hideout_dialog_exit_requires_leave_text(monkeypatch):
    from play_runtime import inventory
    f=np.zeros((576,960,3),np.uint8)
    monkeypatch.setattr(inventory,"passive_text",lambda patch:[dict(text="떠나기",x=270,y=78,w=24,h=8)])
    assert inventory.vendor_exit(f,"테스트 은신처")
    monkeypatch.setattr(inventory,"passive_text",lambda patch:[dict(text="아이템 구매",x=270,y=78,w=24,h=8)])
    assert not inventory.vendor_exit(f,"테스트 은신처")


def test_stash_recovery_must_match_automatic_hold(tmp_path):
    from datetime import datetime
    from types import SimpleNamespace
    from play_runtime.computer import GameComputer
    flag=tmp_path/"panel_hold.flag"
    flag.touch()
    now=flag.stat().st_mtime
    events=[dict(event="service_wait",phase="open_stash",panels=[]),dict(event="boot_order_step"),
            dict(event="bag_blocked",reason="보관함 또는 포털 위치를 확인할 수 없어 임의 입력을 중지했습니다.")]
    def check(offset):
        records=[json.dumps(dict(e,pid=12,time=datetime.fromtimestamp(now+offset).isoformat())) for e in events]
        (tmp_path/"session.jsonl").write_text("{}\n"+"\n".join(records))
        return GameComputer.automatic_stash_hold(SimpleNamespace(root=tmp_path))
    assert check(0)
    assert not check(1)
    events[0]["phase"]="check_bag"
    assert not check(0)


def test_stash_template_verification_when_full_frame_ocr_fails(monkeypatch):
    from play_runtime import panels,poe2_quest_goal_matcher as m
    import cv2
    f=np.full((576,960,3),90,np.uint8)
    f[180:193,300:336]=5
    t=np.random.default_rng(42).integers(0,200,(12,30),dtype=np.uint8)
    t[6,:]=0
    f[180:192,303:333]=cv2.cvtColor(t,cv2.COLOR_GRAY2BGR)
    monkeypatch.setattr(m,"_label_features",lambda:{"stash":t})
    monkeypatch.setattr(panels,"passive_text",lambda patch:[dict(text="보관함")])
    assert panels.stash_marker(f)==(318,186)
    monkeypatch.setattr(panels,"passive_text",lambda patch:[dict(text="길드 보관함")])
    assert panels.stash_marker(f) is None


def test_guild_suffix_cannot_become_private_when_background_is_bright(monkeypatch):
    from play_runtime import panels,poe2_quest_goal_matcher as m
    import cv2
    f=np.full((576,960,3),90,np.uint8)
    rng=np.random.default_rng(7)
    guild=rng.integers(20,230,(12,48),dtype=np.uint8)
    label=guild[:,-30:].copy()
    monkeypatch.setattr(m,"_label_features",lambda:{"stash":label,"guild":guild})
    monkeypatch.setattr(panels,"private_label",lambda *a:None)
    f[132:144,260:308]=cv2.cvtColor(guild,cv2.COLOR_GRAY2BGR)
    assert panels.stash_marker(f) is None
    f[243:255,349:379]=cv2.cvtColor(label,cv2.COLOR_GRAY2BGR)
    assert panels.stash_marker(f)==(364,249)
    f[298:310,482:512]=cv2.cvtColor(label,cv2.COLOR_GRAY2BGR)
    assert panels.stash_marker(f) is None


def test_search_waits_for_rows_without_repeating_submission(monkeypatch,tmp_path):
    from unittest.mock import Mock
    import time
    app=Mock(manual=False,storage="purchase")
    app.stop.is_set.return_value=False
    app.ready.return_value=True
    frame=np.zeros((576,960,3),np.uint8)
    app.capture.return_value=({},frame)
    p=order.Purchase(tmp_path)
    p.token="token"
    p.item=sample()
    p.previous="old"
    p.expires=time.time()+600
    p.typed=p.submitted=True
    p.results_deadline=time.monotonic()+30
    p.mark("results")
    monkeypatch.setattr(order,"market_visible",lambda f:True)
    monkeypatch.setattr(order,"travel_buttons",Mock(side_effect=[[],[156]]))
    assert p.prompt(app,time.monotonic())==[]
    assert p.stage=="results"
    assert p.step(app,p.token,"travel")["state"]=="waiting"
    assert p.prompt(app,time.monotonic()+1)
    assert p.stage=="search" and p.search_action()=="travel"


def test_highlighted_seller_boot_needs_unique_outline():
    import cv2
    f=np.zeros((576,960,3),np.uint8)
    assert order.highlighted_boot(f) is None
    for x,y in [(282,212),(363,321)]:
        cv2.rectangle(f,(x,y),(x+53,y+53),(60,5,5),-1)
        cv2.rectangle(f,(x+1,y+1),(x+52,y+52),(120,120,120),2)
        if x==282:
            assert np.linalg.norm(np.array(order.highlighted_boot(f))-(309,239))<3
    assert order.highlighted_boot(f) is None


def test_seller_squares_exclude_larger_equipment():
    f=np.zeros((576,960,3),np.uint8)
    f[130:184,199:253,0]=65
    f[211:292,307:361,0]=65
    points=order.seller_squares(f)
    assert len(points)==1 and np.linalg.norm(np.array(points[0])-(226,157))<2


def test_no_coordinates_can_only_resolve_via_unique_verified_tooltip(monkeypatch):
    from unittest.mock import Mock
    app=Mock(manual=False)
    app.stop.is_set.return_value=False
    app.ready.return_value=True
    check=Mock(side_effect=[False,True,True,True,False,False])
    monkeypatch.setattr(order,"hover_match",check)
    points=[(10,20),(30,40)]
    assert order.resolve_tooltip(app,{},points,sample())==points[1]
    assert order.resolve_tooltip(app,{},points,sample()) is None
    assert order.resolve_tooltip(app,{},points,sample()) is None


def test_price_requires_explicit_digits_and_currency():
    assert order.tooltip_price("1)( 엑잘티드 오브")==1
    assert order.tooltip_price("11× 엑잘티드 오브")==11
    assert order.tooltip_price("lx 엑잘티드 오브") is None
    assert order.tooltip_price("1× 신성한 오브") is None
    assert order.tooltip_price("0.1 엑잘티드 오브") is None
    assert order.tooltip_price("1× 엑잘티드 오브 2× 엑잘티드 오브") is None


def test_listing_bound_display_value_keeps_original_offer_and_requires_same_listing(tmp_path,monkeypatch):
    monkeypatch.setattr(order,"receipt",lambda *args:sample())
    p=order.Purchase(tmp_path)
    message="장화 구매 장착 | 테스트 장화 | 1 | 기존 장화 | "+("a"*64)+" | 65"
    assert p.authorize(message)
    assert p.item["evasion"]==78
    monkeypatch.setattr(order,"lookup",lambda item,level:dict(listing="b"*64,base="장화"))
    assert not p.check(38)["ok"]
    assert p.stage is None
    assert p.authorize(message)
    monkeypatch.setattr(order,"lookup",lambda item,level:dict(listing="a"*64,base="장화"))
    assert p.check(38)["ok"]
    assert p.item["evasion"]==65
    assert not order.Purchase(tmp_path).authorize(message.replace("a"*64,"bad"))


def test_recover_only_paid_item_never_rebuys(tmp_path,monkeypatch):
    from unittest.mock import Mock
    from datetime import datetime
    p=order.Purchase(tmp_path)
    app=Mock(storage=None,manual=True)
    app.stop.is_set.return_value=False
    app.ready.return_value=True
    flag=tmp_path/"panel_hold.flag"
    flag.touch()
    stamp=flag.stat().st_mtime
    record=dict(id="receipt",stage="buy_sent",time=stamp-3,item=sample(),previous="old")
    order.save(p.order_file,record)
    log=dict(time=datetime.fromtimestamp(stamp).isoformat(),event="bag_blocked",reason="장화 거래 확인 필요 · 구매한 물품 확인 실패")
    (tmp_path/"session.jsonl").write_text(json.dumps(log))
    f=np.zeros((576,960,3),np.uint8)
    f[320:374,622:676]=155
    app.capture.return_value=({},f)
    monkeypatch.setattr(order,"settle",lambda app,shot:f)
    monkeypatch.setattr(order,"in_hideout",lambda:True)
    monkeypatch.setattr(order,"hover_match",lambda *args,**kwargs:True)
    monkeypatch.setattr(order,"log_event",Mock())
    from types import SimpleNamespace
    monkeypatch.setattr(order,"detect_ui_headers",lambda f:SimpleNamespace(visible_panels={"inventory"}))
    assert not p.resume_paid(app,"wrong")
    assert p.resume_paid(app,"receipt")
    assert p.stage=="bought" and p.cell==(0,0)
    assert not p.step(app,p.token,"buy",200,140)["ok"]
    assert not p.resume_paid(app,"receipt")
    assert not flag.exists()


def test_paid_hold_tracks_original_failure_and_auto_bag_check_only(tmp_path):
    from datetime import datetime
    p=order.Purchase(tmp_path)
    def line(t,event,**args):
        return json.dumps(dict(time=datetime.fromtimestamp(1700000000+t).isoformat(),pid=100,event=event,**args))
    original=line(103,"bag_blocked",reason="장화 거래 확인 필요 · 구매한 물품 확인 실패")
    waiting=line(200,"service_wait",phase="check_bag",panels=["inventory"])
    auto=line(202,"bag_blocked",reason="보관함 또는 포털 위치를 확인할 수 없어 임의 입력을 중지했습니다.")
    log=tmp_path/"session.jsonl"
    log.write_text("\n".join([original,waiting,auto]))
    assert p.paid_hold(1700000100,1700000202)
    assert not p.paid_hold(1700000100,1700000212)
    log.write_text("\n".join([waiting,auto]))
    assert not p.paid_hold(1700000100,1700000202)
