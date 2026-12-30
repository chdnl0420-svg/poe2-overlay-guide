import pytest

from play_runtime.vision_waystone_supply import WaystoneSupply, parse_gold_price


ZONE = "HideoutShrine:1"
POINT = (212, 188)


def prepare(supply):
    for t in (1., 2.):
        supply.observe("atlas", ZONE, t, slot_empty=True)
    for t in (3., 4.):
        supply.observe("stash", ZONE, t, stash_t1=0, bag_t1=0, map_tab_active=True)


def quote(supply, at, **overrides):
    fields = dict(bag_t1=0, bag_free=1, gold=15000, tier=1, level=65, price_gold=5000,
                  item_point=POINT, merchant_confirmed=True, purchase_tab=True, quantity=1)
    fields.update(overrides)
    return supply.observe("vendor", ZONE, at, **fields)


def test_one_purchase_requires_stable_quote_and_survives_restart(tmp_path):
    supply = WaystoneSupply(tmp_path)
    prepare(supply)
    assert not quote(supply, 5.) and not quote(supply, 5.)
    assert [t.name for t in quote(supply, 6.)] == ["buy_t1"]
    assert not supply.begin_purchase(ZONE, 6.1, (213,188))
    assert supply.begin_purchase(ZONE, 6.1, POINT)
    restarted = WaystoneSupply(tmp_path)
    prepare(restarted)
    assert not quote(restarted, 7.)
    assert not restarted.begin_purchase(ZONE, 7.1, POINT)
    for t in (8., 9.):
        assert not quote(restarted, t, bag_t1=1, gold=11500)
    assert restarted.pending
    for t in (10., 11.):
        assert not quote(restarted, t, bag_t1=1, gold=10000)
    assert not restarted.pending


@pytest.mark.parametrize("invalid", [dict(tier=2), dict(price_gold=None), dict(bag_free=0), dict(gold=4999),
                                    dict(merchant_confirmed=False), dict(other_cost=True), dict(quantity=2),
                                    dict(level=66), dict(purchase_tab=False), dict(bag_t1=None)])
def test_unverified_item_or_spend_cannot_be_armed(tmp_path, invalid):
    supply = WaystoneSupply(tmp_path)
    prepare(supply)
    for t in (5., 6.):
        assert not quote(supply, t, **invalid)
    assert not supply.begin_purchase(ZONE, 6.1, POINT)


def test_requires_stash_tier_tab_and_empty_device(tmp_path):
    supply = WaystoneSupply(tmp_path)
    for t in (1., 2.):
        supply.observe("stash", ZONE, t, stash_t1=0, bag_t1=0, map_tab_active=True)
    assert not quote(supply, 3.) and not quote(supply, 4.)
    prepare(supply := WaystoneSupply(tmp_path))
    supply.observe("atlas", ZONE, 4.5, slot_empty=False)
    assert not quote(supply, 5.) and not quote(supply, 6.)


def test_explicit_single_gold_cost_only():
    assert parse_gold_price(["비용: 5,000 골드"]) == 5000
    for rows in (["5,000"], ["비용: 5,000 골드", "1 엑잘티드 오브"], ["비용: 0 골드"],
                 ["비용: 5,000 골드", "비용: 50 골드"]):
        assert parse_gold_price(rows) is None


def test_unreadable_purchase_journal_stays_blocked(tmp_path):
    path = tmp_path / "waystone_supply_v1.json"
    path.write_bytes(b'{"zone":')
    supply = WaystoneSupply(tmp_path)
    prepare(supply)
    assert not quote(supply, 5.) and not quote(supply, 6.)
    assert supply.pending and not supply.begin_purchase(ZONE,6.1,POINT)
    assert path.read_bytes() == b'{"zone":'


def test_stale_quote_and_zone_change_do_not_authorize_spending(tmp_path):
    supply = WaystoneSupply(tmp_path)
    prepare(supply)
    assert not quote(supply, 5.) and quote(supply, 6.)
    assert not supply.begin_purchase(ZONE,7.,POINT)
    assert not quote(supply, 20.)
    supply.observe("field", "MapTrial:5", 21.)
    assert not quote(supply, 22.) and not quote(supply, 23.)


def test_vendor_target_requires_unambiguous_name_and_dialog_identity(tmp_path):
    supply = WaystoneSupply(tmp_path)
    prepare(supply)
    npc = dict(text="도리아니", x=640,y=65,w=29,h=9)
    npc_targets = supply.observe("hideout", ZONE, 5., rows=[npc])
    assert [t.name for t in npc_targets] == ["supply_vendor"]
    assert not supply.observe("hideout",ZONE,6.,rows=[npc,dict(npc,x=220)])
    assert not supply.observe("hideout",ZONE,7.,rows=[dict(npc,text="도리아니의 꿈")])
    shop = dict(text="아이템 구매 및 판매",x=310,y=235,w=120,h=10)
    assert not supply.observe("vendor_dialog",ZONE,8.,rows=[shop])
    assert [t.name for t in supply.observe("vendor_dialog",ZONE,9.,rows=[shop],merchant_confirmed=True)] == ["supply_shop"]


def test_verified_shortage_keeps_other_observed_interactions_in_private_hub(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from play_runtime import vision_waystone_supply as mod
    from play_runtime.vision_score_scene import Scene, Target
    f = np.zeros((576,960,3), np.uint8)
    reader = SimpleNamespace(frame=f, original=f, region=lambda *a: [])
    supply = WaystoneSupply(tmp_path)
    monkeypatch.setattr(mod,"stash_t1_count",lambda _:0)
    monkeypatch.setattr(mod,"_bag_stock",lambda *a:(0,42,()))
    monkeypatch.setattr(mod,"doryani_target",lambda *a:(681,71))
    stash = Scene("stash",(Target("close",(299,42)),),signals=("personal","bag_unmarked"))
    floor = Scene("hideout",(Target("device",(410,315)),Target("stash",(308,278))),inventory_closed=True)
    def inspect(scene,t,private=True):
        return mod.observe_supply_scene(supply,reader,f,scene,None,"",private,ZONE,t)
    first_stash = inspect(stash,1.)
    assert first_stash.targets == stash.targets and "supply_empty_t1" in first_stash.signals
    assert "supply_empty_t1" in inspect(stash,2.).signals
    assert inspect(floor,3.).targets == floor.targets
    assert "supply_check_device" in inspect(floor,3.5).signals
    atlas = Scene("atlas",(Target("close",(600,20)),Target("node",(376,192))),signals=("selected","bag_unmarked"))
    inspect(atlas,4.)
    assert inspect(atlas,4.2).targets == atlas.targets
    assert inspect(floor,5.).targets == floor.targets + (Target("supply_vendor",(681,71)),)
    assert inspect(floor,6.,False) == floor
    assert not supply.begin_purchase(ZONE,4.,(681,71))


def test_chat_veto_is_only_resolved_by_an_identified_personal_map_tab_and_stash_border(tmp_path,monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import vision_waystone_supply as mod
    from play_runtime.vision_score_scene import Scene,Target
    f=np.full((576,960,3),42,np.uint8)
    f[402:404,7:306]=95
    reader=SimpleNamespace(frame=f,original=f)
    s=WaystoneSupply(tmp_path)
    close=Target("close",(294,35))
    stash=Scene("stash",(close,Target("tab",(342,68))),signals=("personal","bag_unmarked"))
    monkeypatch.setattr(mod,"stash_tier_slot",lambda *a:((41,97),0,None))
    monkeypatch.setattr(mod,"_bag_stock",lambda *a:(0,41,()))
    def see(t,obs=stash):
        return mod.observe_supply_scene(s,reader,f,obs,None,"채팅 입력창",True,ZONE,t)
    verified=see(1.)
    assert "supply_empty_tier" in verified.signals and verified.targets==(close,)
    second=see(2.)
    assert "supply_empty_tier" in second.signals and second.targets==(close,)
    assert see(3.,Scene("hideout",inventory_closed=True)) is None
    assert see(4.,Scene("vendor")) is None
    f[420:422,10:346]=157
    assert see(5.) is None
    covered=Scene("stash",(Target("unread",(155,467)),),signals=("covered",))
    assert see(5.5,covered) is None


def test_chat_during_area_change_invalidates_stock_before_any_stash_target(tmp_path):
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import vision_waystone_supply as mod
    from play_runtime.vision_score_scene import Scene,Target
    f=np.full((576,960,3),42,np.uint8)
    f[402:404,7:306]=95
    reader=SimpleNamespace(frame=f,original=f)
    s=WaystoneSupply(tmp_path)
    prepare(s)
    scene=Scene("stash",(Target("close",(294,35)),),signals=("personal",))
    assert mod.observe_supply_scene(s,reader,f.copy(),scene,None,"채팅 입력창",True,ZONE,5.) is None
    assert mod.observe_supply_scene(s,reader,f,scene,None,"채팅 입력창",False,"MapB:12",6.) is None
    assert not s.zone and s.stash_at<0 and s.device_at<0


def test_vendor_navigation_uses_map_name_for_movement_but_never_for_clicks(tmp_path,monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import vision_waystone_supply as mod,vision_score_scene as source
    f=np.zeros((576,960,3),np.uint8)
    reader=SimpleNamespace(frame=f,original=f)
    supply=WaystoneSupply(tmp_path)
    prepare(supply)
    floor=source.Scene("hideout",inventory_closed=True,offset=(50,-110))
    monkeypatch.setattr(mod,"doryani_target",lambda *a:None)
    monkeypatch.setattr(source,"landmark_offset",lambda raw,label:(-6,120) if label=="doryani" else None)
    view=mod.observe_supply_scene(supply,reader,f,floor,None,"",True,ZONE,5.)
    assert view.offset==(-6,120) and not view.targets
    assert all(a.kind in ("play","wait") for a in source.options(view,("move_up","move_down")))
    monkeypatch.setattr(mod,"doryani_target",lambda *a:(300,240))
    view=mod.observe_supply_scene(supply,reader,f,floor,None,"",True,ZONE,6.)
    assert view.offset==(-6,120) and view.targets==(source.Target("supply_vendor",(300,240)),)


def test_moving_merchant_nameplate_dispatches_without_double_ocr():
    from types import SimpleNamespace
    from play_runtime.vision_session import _score_ui
    from play_runtime.vision_score_scene import Scene,Option
    a=Option("click",label="supply_vendor",point=(330,155))
    offer=SimpleNamespace(action=a,screen="hideout")
    calls=[]
    def record(cmd,params):
        calls.append((cmd,params["x"],params["y"]))
        return {"ok":True}
    assert _score_ui(offer,{"client":(0,0,960,576)},lambda:Scene("hideout"),record)
    assert calls==[("mouse_curve",330,155),("click",330,155)]


def test_real_korean_vendor_menu_takes_priority_over_normal_hud_and_never_selects_other_services(tmp_path,monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import vision_waystone_supply as mod,vision_score_scene as source
    frame=np.zeros((576,960,3),np.uint8)
    reader=SimpleNamespace(frame=frame,original=frame)
    s=WaystoneSupply(tmp_path)
    prepare(s)
    floor=source.Scene("hideout",inventory_closed=True)
    rows=[dict(text="도리아니",x=417,y=388,w=33,h=12),dict(text="아이템 구입 및 판매",x=495,y=500,w=64,h=9),
          dict(text="패시브 스킬 반환",x=504,y=460,w=55,h=9),dict(text="떠나기",x=538,y=526,w=21,h=9)]
    monkeypatch.setattr(mod,"_dialog_rows",lambda *a:rows)
    monkeypatch.setattr(mod,"doryani_target",lambda *a:(432,176))
    def observe(t):
        return mod.observe_supply_scene(s,reader,frame,floor,None,"",True,ZONE,t)
    scene=observe(5.)
    assert scene.screen=="vendor_dialog"
    assert scene.targets==(source.Target("supply_shop",(527,504)),)
    assert {c.label for c in source.options(scene,("move_up",)) if c.kind!="wait"}=={"supply_shop"}
    rows.pop(1)
    assert not observe(6.).targets
    monkeypatch.setattr(mod,"_dialog_rows",lambda *a:None)
    assert observe(7.).screen=="vendor_dialog" and not observe(8.).targets


def test_overhead_title_without_dialog_edges_does_not_mask_hideout(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import inventory,vision_waystone_supply as mod
    from play_runtime.vision_score_scene import _glyph
    frame=np.full((576,960,3),20,np.uint8)
    name=_glyph(38,"0 0 0 7e7911008 400929008 400905008 407905808 7e4105008 4121008 7d391c8 ff0101008 101008 0 0")
    frame[215:229,505:543]=name[:,:,None]
    monkeypatch.setattr(inventory,"_dialog_exit_point",lambda f:None)
    def read(f,box,scale):
        if box[0]<505:
            return [dict(text="도리아니",x=11,y=8,w=33,h=12)]
        return [dict(text="아이템 구입 및 판매",x=25,y=33,w=64,h=9),dict(text="떠나기",x=68,y=58,w=21,h=9)]
    reader=SimpleNamespace(region=read)
    assert mod._dialog_rows(reader,frame)==()
    frame[239,386:650]=5
    assert mod._dialog_rows(reader,frame)==()
    frame[371,386:650]=40
    assert len(mod._dialog_rows(reader,frame))==3
    assert mod._dialog_rows(SimpleNamespace(region=lambda *a:[]),frame) is None


def test_combined_doryani_store_replaces_inventory_close_with_verified_hover_only(tmp_path,monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import inventory,vision_waystone_supply as mod,vision_score_scene as scene
    frame=np.zeros((576,960,3),np.uint8)
    reader=SimpleNamespace(frame=frame,original=frame)
    s=WaystoneSupply(tmp_path)
    prepare(s)
    s.shop_at=5.
    item=(188,161)
    inventory_only=scene.Scene("stash",(scene.Target("close",(944,35)),),signals=("inventory_only",))
    monkeypatch.setattr(inventory,"vendor_open",lambda *a:False)
    monkeypatch.setattr(mod,"_combined_shop",lambda *a:True)
    monkeypatch.setattr(mod,"_vendor_stock",lambda *a,**kw:(item,))
    monkeypatch.setattr(mod,"_bag_gold",lambda *a:188178)
    monkeypatch.setattr(mod,"_bag_stock",lambda *a:(0,41,()))
    monkeypatch.setattr(mod,"_vendor_quote",lambda *a:{})
    for t in (5.1,5.4):
        observed=mod.observe_supply_scene(s,reader,frame,inventory_only,item,"메뉴 또는 패널",True,ZONE,t)
        assert observed.screen=="vendor" and observed.targets==(scene.Target("unread",item),)
        assert {c.kind for c in scene.options(observed,())}=={"wait","hover"}
        assert not s.begin_purchase(ZONE,t+.01,item)


def test_covered_portrait_needs_a_recent_clear_shelf_then_two_matching_prices(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from play_runtime import inventory,vision_waystone_supply as mod
    s=WaystoneSupply(tmp_path)
    prepare(s)
    s.shop_at=5.
    point=(188,161)
    open_frame=np.zeros((576,960,3),np.uint8)
    hover=open_frame.copy()
    reader=SimpleNamespace(original=open_frame,frame=open_frame,item_tier=lambda *a:1)
    monkeypatch.setattr(inventory,"vendor_open",lambda *a:False)
    monkeypatch.setattr(mod,"_combined_shop",lambda r,f,covered=False:f is open_frame or covered)
    monkeypatch.setattr(mod,"_vendor_stock",lambda *a,**kw:(point,))
    monkeypatch.setattr(mod,"_bag_gold",lambda *a:188178)
    monkeypatch.setattr(mod,"_bag_stock",lambda *a:(0,41,()))
    monkeypatch.setattr(mod,"_single_t1_offer",lambda *a:dict(tier=1,level=65,quantity=1,price_gold=5000,item_point=point))
    def see(t,visible=False):
        reader.frame=reader.original=open_frame if visible else hover
        sc=mod.observe_supply_scene(s,reader,reader.frame,None,(658,482) if visible else point,"메뉴 또는 패널",True,ZONE,t)
        return [] if sc is None else [a.name for a in sc.targets]
    assert "buy_t1" not in see(5.1)
    assert see(5.2,True)==["unread"]
    assert "buy_t1" not in see(5.4)
    assert see(5.6)==["buy_t1"]
    assert not s.begin_purchase(ZONE,5.7,(188,189))
    assert "buy_t1" not in see(10.)


def test_purchase_with_cursor_already_on_a_fresh_verified_item_skips_duplicate_aim(monkeypatch):
    from types import SimpleNamespace
    from play_runtime import vision_session as session
    from play_runtime.vision_score_scene import Scene,Target,Option
    point=(188,161)
    shot=dict(client=(0,0,960,576),cursorX=188,cursorY=161)
    offer=SimpleNamespace(screen="vendor",action=Option("transfer",point=point,label="buy_t1"))
    view=Scene("vendor",(Target("buy_t1",point),))
    sent=[]
    def dry(command,params):
        sent.append((command,params.get("ctrl")))
        return {"ok":True}
    monkeypatch.setattr(session,"_cursor_position",lambda:point)
    assert session._score_ui(offer,shot,lambda:view,dry)
    assert sent==[("click",True)]
    sent.clear()
    assert not session._score_ui(offer,shot,lambda:Scene("vendor"),dry)
    assert not sent
    monkeypatch.setattr(session,"_cursor_position",lambda:(198,161))
    assert not session._score_ui(offer,shot,lambda:view,dry) and not sent


def test_combined_shop_needs_current_portrait_both_close_buttons_and_two_titles(monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from play_runtime import vision_waystone_supply as mod,panels,skill_bar
    f=np.zeros((576,960,3),np.uint8)
    shown={3.:"구매 또는 판매",4.:"구매 또는 판매"}
    reader=SimpleNamespace(frame=f,region=lambda frame,box,scale:[dict(text=shown[scale])])
    closes={(475,105),(944,36)}
    face=mod._DORYANI_PORTRAIT.copy()
    monkeypatch.setattr(panels,"close_point",lambda _,x,y:(x,y) in closes)
    monkeypatch.setattr(skill_bar,"fingerprints",lambda tiles:[face])
    assert mod._combined_shop(reader,f)
    assert not mod._combined_shop(reader,f.copy())
    shown[3.]="판매"
    assert not mod._combined_shop(reader,f)
    shown[3.]=shown[4.]
    closes.remove((475,105))
    assert not mod._combined_shop(reader,f)
    closes.add((475,105))
    face[:3]^=255
    assert not mod._combined_shop(reader,f)


def test_merchant_face_uses_opaque_pixels_as_the_background_changes(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import panels,skill_bar,vision_waystone_supply as mod
    f=np.zeros((576,960,3),np.uint8)
    f[41:61,197:217]=113
    reader=SimpleNamespace(frame=f,original=f,region=lambda *a:[dict(text="구매 또는 판매")])
    monkeypatch.setattr(panels,"close_point",lambda *a:True)
    def face(samples):
        if np.all(samples[0]==113):
            return [mod._DORYANI_PORTRAIT]
        return [np.zeros_like(mod._DORYANI_PORTRAIT)]
    monkeypatch.setattr(skill_bar,"fingerprints",face)
    assert mod._combined_shop(reader,f)
    f[:41,197:217]=199
    assert mod._combined_shop(reader,f)
    f[44:,197:217]=0
    assert not mod._combined_shop(reader,f)


def test_single_tier_one_gold_offer_requires_a_highlight_coin_exact_amount_and_no_other_cost():
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import vision_waystone_supply as mod
    from play_runtime.vision_score_scene import _glyph
    frame=np.zeros((576,960,3),np.uint8)
    frame[149:173,177:199]=(1,28,1)
    frame[39,88:288]=97
    icon=_glyph(17,"0 0 0 f0 f0 f0 7f0 7f0 37c fc 7c 0 0 0 0")
    frame[126:141,168:185][icon>0]=(50,120,158)
    digits=_glyph(26,"0 0 0 0 e294a0 824200 c06310 206310 204210 2a94a0 490840 0 0 0 0")
    frame[126:141,188:214][digits>0]=140
    price={3.:"5,000",4.:"5,000"}
    details=[dict(text="부활 횟수: 5",x=82,y=1,w=40,h=9),
             dict(text="지도 장치에서 사용하면 지도 안으로 이동할 수 있습니다.",x=8,y=19,w=186,h=9),
             dict(text="경로석은 한 번만 사용할 수 있습니다.",x=41,y=32,w=122,h=9)]
    def read(f,box,scale):
        if box[1]==75:
            return details
        return [dict(text=s) for s in (["경로석 (1등급)","몬스터 레벨: 65"] if box[1]<80 else [price[scale]])]
    reader=SimpleNamespace(region=read)
    def quote():
        return mod._single_t1_offer(reader,frame,(188,161))
    assert quote()==dict(tier=1,level=65,quantity=1,price_gold=5000,item_point=(188,161))
    for text in ("수량: 2","Quantity: 2","추가 재료","부활 횟수: 5"):
        details.append(dict(text=text,x=15,y=14,w=60,h=10))
        assert not quote()
        details.pop()
    original=details[1]["text"]
    for text in ("지도 장치에서 수량 2", "지도 장치 Quantity: 2", "지도 장치에서 추가 비용", "다른 상품"):
        details[1]["text"]=text
        assert not quote()
    details[1]["text"]=original
    reader.frame=reader.original=frame
    cache=SimpleNamespace(verified_body=None)
    frame[83:85,173:203]=145
    reads=[]
    def counted(f,box,scale):
        reads.append((box[1],scale))
        return read(f,box,scale)
    reader.region=counted
    assert mod._single_t1_offer(reader,frame,(188,161),cache)
    reads.clear()
    assert mod._single_t1_offer(reader,frame,(188,161),cache)
    assert sorted(y for y,_ in reads)==[37,37,123,123]
    frame[93:99,166:191]=180
    details.append(dict(text="Quantity: 2",x=12,y=16,w=50,h=9))
    assert not mod._single_t1_offer(reader,frame,(188,161),cache)
    details.pop()
    for value in ("500","5,000 1","5,00","50,000"):
        price[3.]=value
        assert not quote()
    price[3.]="5,000"
    frame[130:133,245:252]=200
    assert not quote()
    frame[130:133,245:252]=0
    frame[126:141,168:185]=0
    assert not quote()


def test_native_offer_does_not_fall_back_to_a_normalized_quote_for_unrelated_text_or_moved_item():
    import numpy as np
    from types import SimpleNamespace
    from play_runtime.vision_waystone_supply import _native_t1_offer
    raw=np.zeros((1351,2560,3),np.uint8)
    reader=SimpleNamespace(original=raw,read_text=lambda *a:[])
    raw[89,238:764]=150
    assert not _native_t1_offer(reader,(188,161))
    raw[180:200,280:320]=190
    assert not _native_t1_offer(reader,(188,161))
    assert not _native_t1_offer(reader,(188,189))


def test_native_offer_requires_the_original_and_selected_view_to_match(monkeypatch):
    import cv2
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import vision_waystone_supply as mod
    raw=np.zeros((1351,2560,3),np.uint8)
    raw[344:412,467:536]=(1,28,1)
    view=cv2.resize(raw,(960,576))
    reader=SimpleNamespace(frame=view,original=raw)
    monkeypatch.setattr(mod,"_native_t1_offer",lambda r,p:dict(price_gold=5000))
    assert mod._single_t1_offer(reader,view,(188,161))
    view[130,194]=255
    assert not mod._single_t1_offer(reader,view,(188,161))


@pytest.mark.parametrize("x",[8,375])
def test_tier_one_title_rejects_an_extra_quantity_on_either_side(x):
    import numpy as np
    import cv2
    from play_runtime.vision_waystone_supply import _single_item_title
    chip=np.full((252,526,3),24,np.uint8)
    chip[11:36,195:335]=200
    assert _single_item_title(chip)
    cv2.putText(chip,"Quantity: 2",(x,29),cv2.FONT_HERSHEY_SIMPLEX,.72,(210,210,210),2,cv2.LINE_AA)
    assert not _single_item_title(chip)


def test_available_activated_portal_invalidates_purchase_before_dispatch(tmp_path):
    supply = WaystoneSupply(tmp_path)
    prepare(supply)
    assert not quote(supply,5.) and quote(supply,6.)
    supply.portal_available = True
    assert not supply.begin_purchase(ZONE,6.1,POINT) and not quote(supply,6.2)
    supply.portal_available = False
    assert not supply.begin_purchase(ZONE,6.3,POINT)


def test_observer_requires_acknowledged_doryani_dialog_and_purchase_tab(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from play_runtime import inventory, vision_waystone_supply as mod
    import numpy as np
    f = np.zeros((576,960,3),np.uint8)
    header = []
    reader = SimpleNamespace(frame=f,original=f,region=lambda *args:header)
    supply = WaystoneSupply(tmp_path)
    prepare(supply)
    rows = [dict(text="도리아니",x=340,y=130,w=30,h=10),
            dict(text="아이템 구매 및 판매",x=315,y=190,w=90,h=12)]
    monkeypatch.setattr(mod,"_dialog_rows",lambda *a:rows)
    monkeypatch.setattr(inventory,"vendor_open",lambda *a:True)
    def inspect(t):
        return mod.observe_supply_scene(supply,reader,f,None,POINT,"메뉴 또는 패널",True,ZONE,t)
    assert [t.name for t in inspect(5.).targets] == ["supply_shop"]
    assert inspect(5.1).screen == "vendor_dialog"
    supply.shop_opened(ZONE,5.2)
    monkeypatch.setattr(mod,"_vendor_stock",lambda *a:(POINT,))
    monkeypatch.setattr(mod,"_bag_stock",lambda *a:(0,5,()))
    monkeypatch.setattr(mod,"_bag_gold",lambda *a:15000)
    monkeypatch.setattr(mod,"_vendor_quote",lambda *a:dict(tier=1,level=65,price_gold=5000,quantity=1,item_point=POINT))
    header.append(dict(text="판매"))
    assert inspect(5.3).targets == ()
    assert inspect(5.31).screen=="vendor_dialog"
    supply.shop_opened(ZONE,5.32)
    header[:] = [dict(text="도리아니"),dict(text="아이템 구매")]
    assert [t.name for t in inspect(5.4).targets] == ["unread"]
    assert [t.name for t in inspect(5.5).targets] == ["buy_t1"]
    assert inspect(5.5) is None
    assert supply.begin_purchase(ZONE,5.6,POINT)
    assert inspect(5.7).targets == ()


@pytest.mark.parametrize("quantity", [[], ["수량: 2"], ["수량: 1", "묶음"], ["수량: 1"]])
def test_vendor_quote_requires_one_attached_item_and_explicit_single_price(quantity):
    from types import SimpleNamespace
    from play_runtime.vision_waystone_supply import _vendor_quote
    lines = ["경로석 (1등급)", "몬스터 레벨: 65", "가격: 5,000 골드", *quantity]
    rows = [dict(text=line,x=20,y=5+index*12,w=90,h=10) for index,line in enumerate(lines)]
    reader = SimpleNamespace(item_tier=lambda *a:1,region=lambda *a:rows)
    result = _vendor_quote(reader,None,POINT)
    assert bool(result) == (quantity == ["수량: 1"])


def test_target_tier_change_invalidates_quote_and_receipt_keeps_bought_tier(tmp_path):
    import json
    supply = WaystoneSupply(tmp_path)
    prepare(supply)
    quote(supply,5.)
    quote(supply,6.)
    supply.tier = 2
    assert not supply.begin_purchase(ZONE,6.1,POINT)
    for t in (7.,8.):
        supply.observe("atlas",ZONE,t,slot_empty=True)
    for t in (9.,10.):
        supply.observe("stash",ZONE,t,bag_target_count=0,stash_target_count=0,map_tab_active=True)
    for t in (11.,12.):
        assert not quote(supply,t,tier=3,level=67,bag_target_count=0)
    assert not quote(supply,13.,tier=2,level=65,bag_target_count=0)
    assert not quote(supply,14.,tier=2,level=66,bag_target_count=0)
    assert quote(supply,15.,tier=2,level=66,bag_target_count=0)
    assert supply.begin_purchase(ZONE,15.1,POINT)
    assert json.loads(supply.path.read_text())["tier"] == 2
    fresh=WaystoneSupply(tmp_path)
    for t in (16.,17.):
        quote(fresh,t,bag_t1=1,gold=10000)
    assert fresh.pending


def test_strict_level_rejects_conflicting_titles_or_levels():
    from play_runtime.vision_waystone_supply import strict_waystone_level
    good = ["경로석 (2등급)", "몬스터 레벨: 66"]
    assert strict_waystone_level(good,2) == 66
    assert strict_waystone_level(good,1) is None
    for extra in ("몬스터 레벨: 65", "경로석 (3등급)"):
        assert strict_waystone_level(good+[extra],2) is None


def test_lower_tier_requires_complete_current_shop_stock(tmp_path):
    import numpy as np
    from play_runtime.vision_waystone_supply import _lower_stock
    supply = WaystoneSupply(tmp_path)
    supply.tier = 4
    frame = np.zeros((576,960,3),np.uint8)
    slots=((115,150),(155,150))
    assert _lower_stock(supply,slots,slots[0],2,2,frame) is None
    assert _lower_stock(supply,slots,slots[1],3,2,frame) == 3
    frame[144:157,109:122] = 255
    assert _lower_stock(supply,slots,None,None,2,frame) is None
    assert _lower_stock(supply,slots,slots[0],4,2,frame) is None
    assert _lower_stock(supply,slots,slots[0],2,None,frame) is None


def test_high_level_bag_count_is_not_inferred_from_legacy_tier_one(tmp_path):
    supply=WaystoneSupply(tmp_path)
    supply.tier=6
    prepare(supply)
    assert not quote(supply,5.,tier=6,level=70)
    assert not quote(supply,6.,tier=6,level=70)


def test_stash_tier_tab_ack_does_not_substitute_for_observed_item(tmp_path,monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import vision_waystone_supply as mod
    from play_runtime.vision_score_scene import Scene
    f = np.zeros((576,960,3),np.uint8)
    level = [1]
    reader = SimpleNamespace(frame=f,original=f,item_tier=lambda *a:level[0])
    monkeypatch.setattr(mod,"stash_tier_slot",lambda *a:((74,97),1,None))
    monkeypatch.setattr(mod,"_bag_stock",lambda *a:(0,12,()))
    monkeypatch.setattr(mod,"_stash_contents",lambda *a:((34,220),))
    supply = WaystoneSupply(tmp_path)
    supply.tier = 2
    def inspect(t,cursor=None):
        return mod.observe_supply_scene(supply,reader,f,Scene("stash",signals=("personal","bag_unmarked")),
                                        cursor,"",True,ZONE,t)
    assert inspect(1.).targets[0].name == "tab"
    supply.tier_tab_opened(ZONE,1.2,(41,97))
    assert inspect(2.).targets[0].name == "tab"
    supply.tier_tab_opened(ZONE,2.2,(74,97))
    assert inspect(3.,(34,220)).targets[0].name == "unread"
    level[0] = 2
    assert inspect(4.,(34,220)).targets[0].name == "stone"


def test_only_owner_can_cancel_proven_unsent_purchase_before_observation(tmp_path):
    supply=WaystoneSupply(tmp_path)
    prepare(supply)
    quote(supply,5.)
    quote(supply,6.)
    assert supply.begin_purchase(ZONE,6.2,POINT)
    assert not WaystoneSupply(tmp_path).cancel_unsent()
    assert supply.cancel_unsent() and not supply.path.exists() and not supply.pending
    assert not supply.cancel_unsent() and not supply.begin_purchase(ZONE,6.3,POINT)
    assert not quote(supply,7.) and quote(supply,8.)
    assert supply.begin_purchase(ZONE,8.1,POINT)
    quote(supply,8.4,bag_t1=None)
    assert not supply.cancel_unsent() and supply.path.exists()


def test_mismatch_or_independent_empty_slot_allows_device_verification(monkeypatch,tmp_path):
    import numpy as np
    from types import SimpleNamespace
    from play_runtime.vision_score_scene import Scene
    from play_runtime.vision_waystone_supply import observe_supply_scene
    frame=np.zeros((576,960,3),np.uint8)
    reader=SimpleNamespace(frame=frame,original=frame)
    for extra in ("bag_tier_mismatch","slot_empty"):
        s=WaystoneSupply(tmp_path)
        for t in (1.,2.):
            observe_supply_scene(s,reader,frame,Scene("atlas",signals=("selected",extra)),None,"",True,ZONE,t)
        assert s.device_at == 2.
        observe_supply_scene(s,reader,frame,Scene("atlas",signals=("selected",extra,"occupied")),None,"",True,ZONE,3.)
        assert s.device_at < 0


@pytest.mark.parametrize("kind",["Gloves","Boots","Rings","Body Armours","Two Hand Swords"])
def test_verified_ordinary_english_bag_items_do_not_hold_high_tier_scan(kind):
    from types import SimpleNamespace
    from play_runtime.vision_waystone_supply import _inspected_item
    reader=SimpleNamespace(item_tier=lambda *a:0,region=lambda *a:[dict(text=f"Item Class: {kind}")])
    assert _inspected_item(reader,None,(700,360)) == 0
    reader.region = lambda *a:[dict(text=f"Item Class: {kind}"),dict(text="Waystone (Tier 2)")]
    assert _inspected_item(reader,None,(700,360)) is None


def test_multiple_tier_marks_in_t1_bag_are_audited_once_per_unchanged_item(monkeypatch,tmp_path):
    from types import SimpleNamespace
    import numpy as np
    from play_runtime import vision_waystone_supply as mod, vision_score_scene as scene
    frame=np.zeros((576,960,3),np.uint8)
    xs=np.arange(650,910,20)
    ys=np.arange(320,440,20)
    points=((660,330),(680,330))
    frame[324:335,654:665]=150
    frame[324:335,674:685]=160
    reader=SimpleNamespace(original=frame,item_tier=lambda _,pt:1 if pt==points[1] else 2)
    supply=WaystoneSupply(tmp_path)
    monkeypatch.setattr(scene,"_grid_axis",lambda a,b,c,n:xs if n==12 else ys)
    monkeypatch.setattr(scene,"_tier_marks",lambda *unused:points)
    assert mod._bag_stock(reader,frame,None,1,supply)[0] is None
    assert mod._bag_stock(reader,frame,points[0],1,supply)[2] == (points[1],)
    assert mod._bag_stock(reader,frame,points[1],1,supply)[0] == 1
    frame[324:335,654:665]=30
    assert mod._bag_stock(reader,frame,None,1,supply)[0] == 1


def test_doryani_target_detects_narrow_and_edge_nameplates_and_exposes_closed_hub_click(tmp_path):
    from types import SimpleNamespace
    import numpy as np
    from play_runtime.vision_waystone_supply import WaystoneSupply, doryani_target
    from play_runtime.vision_score_scene import Scene, Target, options

    def make_plate(points):
        frame = np.full((576, 960, 3), 78, np.uint8)
        borders = set()
        for cx, cy, width in points:
            frame[cy - 6:cy + 7, cx - 19:cx + 20] = 18
            left = cx - width // 2
            frame[cy - 4:cy + 4, left:left + width] = 225
            border_x = cx + width // 2 + 10
            if border_x + 2 <= 960:
                frame[cy - 4:cy + 4, border_x:border_x + 2] = 210
                borders.add((cx, cy, border_x))

        def region(_img, box, _scale):
            bx0, by0, bx1, by1 = box
            hits = []
            for cx, cy, _w in points:
                if bx0 <= cx <= bx1 and by0 <= cy <= by1:
                    noisy = any(px == cx and py == cy and bx1 > border_x for px, py, border_x in borders)
                    hits.append(dict(text="도리아니1" if noisy else "도리아니", x=4, y=2, w=max(8, bx1 - bx0 - 8), h=10))
            return hits

        return frame, SimpleNamespace(frame=frame, original=frame, region=region)

    for expected, blob_w in (((748, 174), 21), ((774, 411), 24), ((847, 312), 20), ((85, 210), 21)):
        frame, reader = make_plate([(expected[0], expected[1], blob_w)])
        cache = WaystoneSupply(tmp_path)
        detected = doryani_target(frame, reader, cache=cache, captured=10.)
        assert detected == expected
        reader_cached = SimpleNamespace(
            frame=frame,
            original=frame,
            region=lambda *_a: (_ for _ in ()).throw(AssertionError("cache miss")),
        )
        assert doryani_target(frame, reader_cached, cache=cache, captured=10.5) == expected
        closed_hub = Scene("hideout", (Target("supply_vendor", detected),), inventory_closed=True,
                           signals=("supply_seek_vendor",))
        assert any(opt.kind == "click" and opt.label == "supply_vendor" and opt.point == detected
                   for opt in options(closed_hub, ()))

    open_inv = Scene("hideout", (Target("supply_vendor", (748, 174)),), inventory_closed=False,
                     signals=("supply_seek_vendor",))
    assert not any(opt.label == "supply_vendor" for opt in options(open_inv, ()))

    ambiguous_frame, ambiguous_reader = make_plate([(748, 174, 21), (847, 312, 20)])
    assert doryani_target(ambiguous_frame, ambiguous_reader) is None


def test_single_t1_bag_waystone_caches_tile_stamp_and_preserves_stash_close_on_chat_move(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from play_runtime import vision_waystone_supply as mod, vision_score_scene as sc, vision_session as sess

    frame = np.full((576, 960, 3), 42, np.uint8)
    frame[402:404, 7:306] = 95
    frame[320:440, 650:910] = 0
    xs = np.arange(650, 910, 20)
    ys = np.arange(320, 440, 20)
    point = (660, 330)
    frame[324:335, 654:665] = 150
    monkeypatch.setattr(sc, "_grid_axis", lambda a, b, c, n: xs if n == 12 else ys)
    monkeypatch.setattr(sc, "_tier_marks", lambda *unused: (point,))
    monkeypatch.setattr(mod, "stash_tier_slot", lambda *a: ((41, 97), 0, None))
    monkeypatch.setattr(mod, "_stash_contents", lambda *a: ((34, 220),))

    reader = SimpleNamespace(
        frame=frame,
        original=frame,
        item_tier=lambda _, pt: 1 if max(abs(pt[0] - point[0]), abs(pt[1] - point[1])) <= 6 else 0,
        region=lambda *a: [],
    )
    supply = WaystoneSupply(tmp_path)
    assert mod._bag_stock(reader, frame, point, 1, supply)[:2] == (1, 59)
    assert mod._bag_stock(reader, frame, (294, 35), 1, supply) == (1, 59, ())

    close = sc.Target("close", (294, 35))
    stash = sc.Scene("stash", (close,), signals=("personal", "bag_marked"))
    seen_hover = mod.observe_supply_scene(supply, reader, frame, stash, point, "채팅 입력창", True, ZONE, 1.)
    assert seen_hover.targets == (close,)
    seen_close = mod.observe_supply_scene(supply, reader, frame, stash, (294, 35), "채팅 입력창", True, ZONE, 2.)
    assert seen_close.targets == (close,)

    views = iter((seen_hover, seen_close))
    sent = []
    offer = SimpleNamespace(screen="stash", action=sc.Option("click", point=(294, 35), label="close"))
    assert sess._score_ui(
        offer,
        {"client": (0, 0, 960, 576)},
        lambda: next(views),
        lambda cmd, params: sent.append((cmd, params["x"], params["y"])) or {"ok": True},
    )
    assert sent == [("mouse_curve", 294, 35), ("click", 294, 35)]

    atlas_scene = sc.Scene("atlas", (sc.Target("stone", point), sc.Target("close", (600, 20))), signals=("selected", "slot_empty"))
    assert mod.observe_supply_scene(supply, reader, frame, atlas_scene, point, "", True, ZONE, 3.) == atlas_scene
    assert mod._bag_stock(reader, frame, (294, 35), 1, supply) == (1, 59, ())

    frame[324:335, 654:665] = 180
    assert mod._bag_stock(reader, frame, (294, 35), 1, supply) == (None, 59, (point,))
    miss_empty = mod.observe_supply_scene(supply, reader, frame, stash, (294, 35), "채팅 입력창", True, ZONE, 4.)
    assert close in miss_empty.targets and sc.Target("unread", point) in miss_empty.targets

    monkeypatch.setattr(mod, "stash_tier_slot", lambda *a: ((41, 97), 1, True))
    miss_stocked = mod.observe_supply_scene(supply, reader, frame, stash, (294, 35), "채팅 입력창", True, ZONE, 5.)
    assert close in miss_stocked.targets and sc.Target("unread", point) in miss_stocked.targets

    assert mod._bag_stock(reader, frame, point, 1, supply)[:2] == (1, 59)
    supply.tier = 2
    assert not supply.bag_readings


def test_single_frame_empty_device_and_stash_immediately_switch_to_vendor_supply(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from play_runtime import vision_waystone_supply as mod, vision_score_scene as sc
    from play_runtime.vision_score_scene import Scene, Target

    f = np.zeros((576, 960, 3), np.uint8)
    reader = SimpleNamespace(frame=f, original=f, region=lambda *a: [])
    supply = WaystoneSupply(tmp_path)
    monkeypatch.setattr(mod, "stash_t1_count", lambda _: 0)
    monkeypatch.setattr(mod, "_bag_stock", lambda *a: (0, 42, ()))
    monkeypatch.setattr(mod, "doryani_target", lambda *a: (681, 71))
    monkeypatch.setattr(sc, "landmark_offset", lambda *a: (120, -40))

    atlas = Scene("atlas", (Target("close", (600, 20)), Target("node", (376, 192))), signals=("selected", "slot_empty", "bag_unmarked"))
    stash = Scene("stash", (Target("close", (294, 35)),), signals=("personal", "bag_unmarked"))
    floor = Scene("hideout", (Target("device", (410, 315)), Target("stash", (308, 278))), inventory_closed=True)

    mod.observe_supply_scene(supply, reader, f, atlas, None, "", True, ZONE, 1.0)
    assert supply.device_at == 1.0

    stash_obs = mod.observe_supply_scene(supply, reader, f, stash, (294, 35), "", True, ZONE, 2.0)
    assert supply.stash_at == 2.0
    assert "supply_empty_t1" in stash_obs.signals

    hideout_obs = mod.observe_supply_scene(supply, reader, f, floor, None, "", True, ZONE, 2.5)
    assert "supply_seek_vendor" in hideout_obs.signals
    assert Target("supply_vendor", (681, 71)) in hideout_obs.targets


def test_tier2_ordinary_empty_stash_and_combined_doryani_downgrade_to_t1(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from play_runtime import vision_waystone_supply as mod
    from play_runtime.vision_score_scene import Scene, Target

    f = np.zeros((576, 960, 3), np.uint8)
    f[99:112, 469:482] = (35, 35, 180)
    reader = SimpleNamespace(frame=f, original=f, item_tier=lambda *a: 1, region=lambda *a: [])
    supply = WaystoneSupply(tmp_path)
    supply.tier = 2

    monkeypatch.setattr(mod, "stash_tier_slot", lambda *a: None)
    monkeypatch.setattr(mod, "_stash_contents", lambda *a: ())
    monkeypatch.setattr(mod, "_bag_stock", lambda *a: (0, 40, ()))
    monkeypatch.setattr(mod, "_combined_shop", lambda *a: True)
    monkeypatch.setattr(mod, "_vendor_stock", lambda *a, **kw: (POINT,))
    monkeypatch.setattr(mod, "_vendor_quote", lambda *a: {})
    monkeypatch.setattr(mod, "_single_t1_offer", lambda *a: dict(tier=1, level=65, quantity=1, price_gold=5000, item_point=POINT))
    monkeypatch.setattr(mod, "_bag_gold", lambda *a: 15000)

    guild = Scene("stash", (Target("close", (294, 35)),), signals=("non_personal_stash",))
    mod.observe_supply_scene(supply, reader, f, guild, None, "", True, ZONE, 1.0)
    assert supply.stash_at < 0

    atlas = Scene("atlas", (Target("close", (600, 20)), Target("node", (376, 192))), signals=("selected", "slot_empty", "bag_unmarked"))
    mod.observe_supply_scene(supply, reader, f, atlas, None, "", True, ZONE, 2.0)
    assert supply.device_at == 2.0

    stash = Scene("stash", (Target("close", (294, 35)),), signals=("personal", "bag_unmarked"))
    stash_obs = mod.observe_supply_scene(supply, reader, f, stash, (294, 35), "", True, ZONE, 3.0)
    assert supply.stash_at == 3.0
    assert "supply_empty_tier" in stash_obs.signals

    supply.shop_at = 4.0
    first_shop = mod.observe_supply_scene(supply, reader, f, Scene("vendor"), None, "", True, ZONE, 4.1)
    assert Target("unread", POINT) in first_shop.targets
    hovered_shop = mod.observe_supply_scene(supply, reader, f, Scene("vendor"), POINT, "", True, ZONE, 4.3)
    assert "supply_lower_tier_1" in hovered_shop.signals


def test_restarted_expedition_selected_without_supply_skips_device_recheck_for_vendor(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from play_runtime import vision_waystone_supply as mod
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import Scene, Target

    class _NoopEncoder:
        def encode(self, _frame):
            return [0.] * 96

    run = ScoreRun(tmp_path, _NoopEncoder(), "restart-vendor")
    run.book.private_hub = run.book.zone = ZONE
    run.book.kind = "hideout"
    run.book.supplied = False
    run.book.stages.update(("atlas", "selected"))
    run.book.atlas_reset_for_supply = True
    assert run.supply_device_confirmed()
    run.book.slot_tier = 1
    assert not run.supply_device_confirmed()
    run.book.slot_tier = None
    run.book.stages.add("inserted")
    assert not run.supply_device_confirmed()
    run.book.stages.discard("inserted")
    assert run.supply_device_confirmed()
    assert run.supply.device_at < 0

    f = np.zeros((576, 960, 3), np.uint8)
    reader = SimpleNamespace(frame=f, original=f, region=lambda *a: [])
    monkeypatch.setattr(mod, "stash_t1_count", lambda *_: 0)
    monkeypatch.setattr(mod, "_bag_stock", lambda *a: (0, 42, ()))
    monkeypatch.setattr(mod, "doryani_target", lambda *a: (681, 71))
    from play_runtime import vision_score_scene as vss
    monkeypatch.setattr(vss, "landmark_offset", lambda *a: (110, 45))

    stash = Scene("stash", (Target("close", (294, 35)),), signals=("personal", "bag_unmarked"))
    floor = Scene("hideout", (Target("waypoint", (700, 200)), Target("stash", (308, 278))), inventory_closed=True)

    stash_obs = mod.observe_supply_scene(
        run.supply, reader, f, stash, None, "", True, ZONE, 1.0,
        device_confirmed=run.supply_device_confirmed(),
    )
    assert "supply_empty_t1" in stash_obs.signals

    floor_obs = mod.observe_supply_scene(
        run.supply, reader, f, floor, None, "", True, ZONE, 2.0,
        device_confirmed=run.supply_device_confirmed(),
    )
    assert "supply_check_device" not in floor_obs.signals
    assert "supply_seek_vendor" in floor_obs.signals
    assert Target("supply_vendor", (681, 71)) in floor_obs.targets
    assert floor_obs.offset == (110, 45)
    run.close()


def test_translucent_native_t1_offer_and_period_gold_parsing(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import cv2
    import numpy as np
    from play_runtime import vision_waystone_supply as mod, vision_score_scene as sc
    from play_runtime.vision_score_scene import _glyph

    assert sc._tooltip_level("꼰스터 레벨: 65") == 65
    assert sc._tooltip_level("곤스터 레벨: 65") == 65
    assert sc._tooltip_level("요구 레벨: 65") is None

    f = np.zeros((576, 960, 3), np.uint8)
    coin = _glyph(17, "0 0 1c0 1e0 1c0 be0 fe0 6f8 1f8 f8 0 0 0 0")
    f[463:477, 654:671][coin > 0] = (45, 130, 175)
    reader_g = SimpleNamespace(region=lambda *a: [dict(text="159.637", x=6, y=10, w=26, h=7)])
    assert mod._bag_gold(reader_g, f) == 159637

    raw = np.zeros((1351, 2560, 3), np.uint8)
    pt = (188, 189)
    cx, cy = round(pt[0] * 2560 / 960), round(pt[1] * 1351 / 576)
    raw[cy - 280, cx - 260:cx + 260] = 120
    chip_top = cy - 280
    raw[chip_top + 100:chip_top + 140, cx - 120:cx + 120] = 135
    hsv_coin = np.zeros((46, 34, 3), np.uint8)
    hsv_coin[10:28, 8:26] = (20, 180, 180)
    raw[chip_top + 199:chip_top + 245, cx - 263 + 219:cx - 263 + 253] = cv2.cvtColor(hsv_coin, cv2.COLOR_HSV2BGR)

    def fake_read(crop, scale):
        h_c, w_c = crop.shape[:2]
        if w_c == 212:
            return [dict(text="경로석 (1등급)")]
        if w_c == 172:
            return [dict(text="꼰스터 레벨: 65")]
        if w_c == 92:
            return [dict(text="5.000")] if scale == 2. else [dict(text="石.000")]
        return []

    reader = SimpleNamespace(original=raw, read_text=fake_read)
    offer = mod._native_t1_offer(reader, pt)
    assert offer == dict(tier=1, level=65, quantity=1, price_gold=5000, item_point=pt)

    assert mod.parse_gold_price(["가격: 1,234.567 골드"]) is None
    assert mod._parse_shop_amount("1,234.567") is None
    reader_mix = SimpleNamespace(region=lambda *a: [dict(text="1,234.567", x=6, y=10, w=26, h=7)])
    assert mod._bag_gold(reader_mix, f) is None

    bad_margin = raw.copy()
    bad_margin[chip_top + 210:chip_top + 220, cx - 263 + 380:cx - 263 + 390] = 120
    assert mod._native_t1_offer(SimpleNamespace(original=bad_margin, read_text=fake_read), pt) == {}

    def multi_amt_read(crop, scale):
        if crop.shape[1] == 92 and scale == 3.:
            return [dict(text="5.000"), dict(text="1")]
        return fake_read(crop, scale)

    assert mod._native_t1_offer(SimpleNamespace(original=raw, read_text=multi_amt_read), pt) == {}

    def low_price_read(crop, scale):
        if crop.shape[1] == 92:
            return [dict(text="500")]
        return fake_read(crop, scale)

    assert mod._native_t1_offer(SimpleNamespace(original=raw, read_text=low_price_read), pt) == {}


def test_combined_shop_hover_beyond_3s_refreshes_inspected_and_exposes_close(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from play_runtime import inventory, vision_waystone_supply as mod
    from play_runtime.vision_score_scene import Scene, Target

    f = np.zeros((576, 960, 3), np.uint8)
    f[99:112, 469:482] = (35, 35, 180)
    reader = SimpleNamespace(frame=f, original=f, item_tier=lambda *a: 1, region=lambda *a: [])
    supply = WaystoneSupply(tmp_path)
    supply.zone = ZONE
    supply.device_at = 1.0
    supply.stash_at = 1.0

    seen_covered = []
    def fake_combined(_r, _f, cov=False):
        seen_covered.append(cov)
        return cov or supply.shelf is None
    real_combined = mod._combined_shop
    monkeypatch.setattr(mod, "_combined_shop", fake_combined)
    monkeypatch.setattr(mod, "_vendor_stock", lambda *a, **kw: (POINT,))
    monkeypatch.setattr(mod, "_bag_stock", lambda *a: (0, 42, ()))
    monkeypatch.setattr(mod, "_bag_gold", lambda *a: 159637)
    monkeypatch.setattr(mod, "_single_t1_offer", lambda *a: dict(tier=1, level=65, quantity=1, price_gold=5000, item_point=POINT))

    supply.shop_at = 2.0
    s0 = mod.observe_supply_scene(supply, reader, f, Scene("vendor"), None, "", True, ZONE, 2.1)
    assert Target("unread", POINT) in s0.targets
    assert all(t.name != "close" for t in s0.targets)

    s1 = mod.observe_supply_scene(supply, reader, f, Scene("vendor"), POINT, "", True, ZONE, 6.0)
    assert Target("unread", POINT) in s1.targets
    assert all(t.name != "close" for t in s1.targets)
    s2 = mod.observe_supply_scene(supply, reader, f, Scene("vendor"), POINT, "", True, ZONE, 6.5)
    assert Target("buy_t1", POINT) in s2.targets
    assert all(t.name != "close" for t in s2.targets)

    s2_keep = mod.observe_supply_scene(supply, reader, f, Scene("vendor"), POINT, "", True, ZONE, 10.5)
    assert all(t.name != "close" for t in s2_keep.targets)
    assert supply.shelf[2] == 10.5

    s3 = mod.observe_supply_scene(supply, reader, f, Scene("vendor"), POINT, "", True, ZONE, 14.5)
    assert seen_covered[-1] is True
    assert supply.shelf[2] == 10.5
    assert s3.screen == "vendor" and Target("close", (475, 105)) in s3.targets

    supply.shop_at = 30.0
    s4 = mod.observe_supply_scene(supply, reader, f, Scene("hideout", inventory_closed=True), POINT, "", True, ZONE, 32.5)
    assert seen_covered[-1] is False
    assert s4.screen == "hideout"

    closed_f = np.zeros((576, 960, 3), np.uint8)
    assert real_combined(SimpleNamespace(frame=closed_f), closed_f, covered=True) is False

    supply.pending = True
    seen_covered.clear()
    supply.shop_at = 32.5
    supply.shelf = (ZONE, 1, 32.0, (POINT,))
    mod.observe_supply_scene(supply, reader, f, Scene("vendor"), POINT, "", True, ZONE, 32.8)
    assert seen_covered[-1] is False

    supply_empty = WaystoneSupply(tmp_path / "empty")
    supply_empty.zone = ZONE
    supply_empty.device_at = 1.0
    supply_empty.stash_at = 1.0
    supply_empty.shop_at = 2.0
    monkeypatch.setattr(mod, "_combined_shop", lambda *a, **kw: True)
    monkeypatch.setattr(mod, "_vendor_stock", lambda *a, **kw: ())
    se = mod.observe_supply_scene(supply_empty, reader, f, Scene("vendor"), None, "", True, ZONE, 2.1)
    assert Target("close", (475, 105)) in se.targets

    monkeypatch.setattr(mod, "_combined_shop", lambda *a, **kw: False)
    monkeypatch.setattr(inventory, "vendor_open", lambda *a: True)
    monkeypatch.setattr(inventory, "vendor_close", lambda *a: None)
    supply_noncomb = WaystoneSupply(tmp_path / "noncomb")
    supply_noncomb.zone = ZONE
    supply_noncomb.device_at = 1.0
    supply_noncomb.stash_at = 1.0
    supply_noncomb.shop_at = 2.0
    reader_nc = SimpleNamespace(
        frame=f, original=f, item_tier=lambda *a: 1,
        region=lambda *a: [dict(text="도리아니"), dict(text="아이템 구매")],
    )
    sn = mod.observe_supply_scene(supply_noncomb, reader_nc, f, Scene("vendor"), None, "", True, ZONE, 2.1)
    assert sn.screen == "vendor" and sn.targets == ()


def test_expired_device_at_refreshes_after_180s_when_device_confirmed_and_stash_checked(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from play_runtime import vision_waystone_supply as mod
    from play_runtime.vision_score_scene import Scene, Target

    f = np.zeros((576, 960, 3), np.uint8)
    reader = SimpleNamespace(frame=f, original=f, region=lambda *a: [])
    supply = WaystoneSupply(tmp_path)
    supply.zone = ZONE
    supply.device_at = 10.0
    monkeypatch.setattr(mod, "stash_t1_count", lambda *_: 0)
    monkeypatch.setattr(mod, "_bag_stock", lambda *a: (0, 42, ()))
    monkeypatch.setattr(mod, "doryani_target", lambda *a: (681, 71))

    stash = Scene("stash", (Target("close", (294, 35)),), signals=("personal", "bag_unmarked"))
    floor = Scene("hideout", (Target("device", (410, 315)), Target("stash", (308, 278))), inventory_closed=True)

    obs_stash = mod.observe_supply_scene(supply, reader, f, stash, None, "", True, ZONE, 200.0, device_confirmed=True)
    assert supply.device_at == 200.0
    assert "supply_empty_t1" in obs_stash.signals

    obs_floor = mod.observe_supply_scene(supply, reader, f, floor, None, "", True, ZONE, 201.0, device_confirmed=True)
    assert "supply_check_device" not in obs_floor.signals
    assert "supply_seek_vendor" in obs_floor.signals

    supply2 = WaystoneSupply(tmp_path / "hideout_refresh")
    supply2.zone = ZONE
    supply2.device_at = 10.0
    mod.observe_supply_scene(supply2, reader, f, stash, None, "", True, ZONE, 200.0, device_confirmed=False)
    assert supply2.device_at == 10.0
    obs_floor2 = mod.observe_supply_scene(supply2, reader, f, floor, None, "", True, ZONE, 201.0, device_confirmed=True)
    assert supply2.device_at == 201.0
    assert "supply_seek_vendor" in obs_floor2.signals


def test_sold_out_vendor_remembers_shop_empty_and_dialog_exposes_leave_close(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from play_runtime import vision_waystone_supply as mod
    from play_runtime.vision_score_scene import Scene, Target

    f = np.zeros((576, 960, 3), np.uint8)
    f[99:112, 469:482] = (35, 35, 180)
    reader = SimpleNamespace(frame=f, original=f, item_tier=lambda *a: 1, region=lambda *a: [])
    supply = WaystoneSupply(tmp_path)
    supply.zone = ZONE
    supply.device_at = 0.5
    supply.stash_at = 1.0

    dialog_rows = [
        dict(text="도리아니", x=417, y=388, w=33, h=12),
        dict(text="아이템 구입 및 판매", x=495, y=500, w=64, h=9),
        dict(text="떠나기", x=538, y=526, w=21, h=9),
    ]
    shop_open = [False]
    dialog_open = [True]
    monkeypatch.setattr(mod, "_dialog_rows", lambda *a: dialog_rows if dialog_open[0] else ())
    monkeypatch.setattr(mod, "_combined_shop", lambda *a, **kw: shop_open[0])
    monkeypatch.setattr(mod, "_vendor_stock", lambda *a, **kw: ())
    monkeypatch.setattr(mod, "_bag_stock", lambda *a: (0, 42, ()))
    monkeypatch.setattr(mod, "_bag_gold", lambda *a: 159637)
    monkeypatch.setattr(mod, "doryani_target", lambda *a: (681, 71))

    pre_buy_dialog = mod.observe_supply_scene(supply, reader, f, Scene("hideout", inventory_closed=True), None, "", True, ZONE, 1.5)
    assert pre_buy_dialog.screen == "vendor_dialog"
    assert pre_buy_dialog.targets == (Target("supply_shop", (527, 504)),)

    shop_open[0] = True
    supply.shop_opened(ZONE, 2.0)
    fade_shop = mod.observe_supply_scene(supply, reader, f, Scene("vendor"), None, "", True, ZONE, 2.2)
    assert supply.shop_empty_at < 0
    assert Target("close", (475, 105)) in fade_shop.targets
    sold_out_shop = mod.observe_supply_scene(supply, reader, f, Scene("vendor"), None, "", True, ZONE, 2.9)
    assert Target("close", (475, 105)) in sold_out_shop.targets
    assert supply.shop_empty_at == 2.9 and supply.shop_empty_tier == 1

    shop_open[0] = False
    after_empty_dialog = mod.observe_supply_scene(supply, reader, f, Scene("hideout", inventory_closed=True), None, "", True, ZONE, 3.0)
    assert after_empty_dialog.screen == "vendor_dialog"
    assert after_empty_dialog.targets == (Target("close", (548, 530)),)

    dialog_open[0] = False
    floor = Scene("hideout", (Target("device", (410, 315)), Target("stash", (308, 278))), inventory_closed=True)
    floor_empty = mod.observe_supply_scene(supply, reader, f, floor, None, "", True, ZONE, 4.0)
    assert "supply_seek_vendor" not in floor_empty.signals
    assert all(t.name != "supply_vendor" for t in floor_empty.targets)

    supply.tier = 2
    assert supply.shop_empty_at < 0 and supply.shop_empty_tier is None
    supply.tier = 1
    supply.shop_empty_at = 2.9
    supply.shop_empty_tier = 1
    supply.stash_at = 5.0
    supply.device_at = 5.0
    after_expiry = mod.observe_supply_scene(supply, reader, f, floor, None, "", True, ZONE, 183.0)
    assert "supply_seek_vendor" in after_expiry.signals

    dialog_open[0] = True
    supply.stash_at = 184.0
    supply.portal_available = True
    portal_dialog = mod.observe_supply_scene(supply, reader, f, floor, None, "", True, ZONE, 186.0)
    assert portal_dialog.screen == "vendor_dialog"
    assert portal_dialog.targets == (Target("close", (548, 530)),)

    supply.portal_available = False
    supply.shop_empty_at = float("-inf")
    supply.shop_empty_tier = None
    supply.closing_shop = True
    after_buy_dialog = mod.observe_supply_scene(supply, reader, f, floor, None, "", True, ZONE, 187.0, need_supply=False)
    assert after_buy_dialog.screen == "vendor_dialog"
    assert after_buy_dialog.targets == (Target("close", (548, 530)),)

    low_leave_rows = [dict(text="도리아니", x=417, y=420, w=33, h=12), dict(text="떠나기", x=538, y=558, w=21, h=9)]
    supply_low = WaystoneSupply(tmp_path / "low_y")
    supply_low.zone = ZONE
    assert supply_low.observe("vendor_dialog", ZONE, 10.0, rows=low_leave_rows, merchant_confirmed=True) == (Target("close", (548, 562)),)

    supply_stall = WaystoneSupply(tmp_path / "stall")
    supply_stall.zone = ZONE
    supply_stall.device_at = 0.0
    supply_stall.stash_at = 0.0
    s_first = mod.observe_supply_scene(supply_stall, reader, f, floor, None, "", True, ZONE, 5.0)
    assert s_first.targets == (Target("supply_shop", (527, 504)),)
    s_stalled = mod.observe_supply_scene(supply_stall, reader, f, floor, None, "", True, ZONE, 14.0)
    assert Target("close", (548, 530)) in s_stalled.targets


def test_real_v477_r2_dialog_exposes_leave_close_and_live_policy_selects_close_without_hurting_buy(tmp_path):
    from pathlib import Path
    import cv2
    import numpy as np
    import pytest
    from play_runtime import vision_waystone_supply as mod
    from play_runtime.vision_score_policy import ScorePolicy
    from play_runtime.vision_score_scene import ACTION_DIM, Reader, STATE_DIM, Scene, TARGET_SLICE, Target, action_groups, features, options

    r2_path = Path(r"C:\Users\NX3GAMES\AppData\Local\Temp\poe2-v477-rec\v477_r2.jpg")
    policy_root = Path(r"C:\Users\NX3GAMES\AppData\Local\Temp\poe2_backup_v11477")
    if not r2_path.is_file() or not (policy_root / "score_policy_v1.npz").is_file():
        pytest.skip("live verification fixture missing")

    raw = cv2.imread(str(r2_path))
    frame = cv2.resize(raw, (960, 576), interpolation=cv2.INTER_AREA)
    reader = Reader()
    reader.bind(frame, raw, 100.0)
    base_scene = reader.read(frame, "hideout", "", (480, 288), False, False, private_hub=True)

    supply = WaystoneSupply(tmp_path)
    supply.zone = ZONE
    supply.stash_at = 90.0
    supply.device_at = 90.0
    supply.shop_empty_at = 95.0
    supply.shop_empty_tier = 1

    scene = mod.observe_supply_scene(supply, reader, frame, base_scene, (480, 288), "", True, ZONE, 100.0)
    assert scene is not None and scene.screen == "vendor_dialog"
    close_targets = [t for t in scene.targets if t.name == "close"]
    assert len(close_targets) == 1
    assert abs(close_targets[0].point[0] - 702) <= 5 and abs(close_targets[0].point[1] - 474) <= 5

    pol = ScorePolicy(policy_root, STATE_DIM, ACTION_DIM, group_by=action_groups, targets=TARGET_SLICE)
    buy_scene = Scene("vendor_dialog", (Target("supply_shop", (667, 366)),))
    buy_opts = options(buy_scene, ())
    buy_st, buy_mat = features(frame, buy_scene, buy_opts, [0.05] * 96, None)
    buy_probs = pol.probabilities(buy_st, buy_mat)
    assert float(sum(p for o, p in zip(buy_opts, buy_probs) if o.label == "supply_shop")) > 0.90

    close_opts = options(scene, ())
    close_st, close_mat = features(frame, scene, close_opts, [0.05] * 96, None)
    close_probs = pol.probabilities(close_st, close_mat)
    assert float(sum(p for o, p in zip(close_opts, close_probs) if o.label == "close")) > 0.30

    fresh_r2 = WaystoneSupply(tmp_path / "fresh_r2")
    for ts in (100.0, 101.0):
        reader.bind(frame, raw, ts)
        b = reader.read(frame, "hideout", "", (480, 288), False, False, private_hub=True)
        out = mod.observe_supply_scene(fresh_r2, reader, frame, b, (480, 288), "", True, ZONE, ts)
        assert out is not None and out.screen == "vendor_dialog"
        assert len([t for t in out.targets if t.name == "close"]) == 1

    r1_path = Path(r"C:\Users\NX3GAMES\AppData\Local\Temp\poe2-v477-rec\v477_r1.jpg")
    r0_path = Path(r"C:\Users\NX3GAMES\AppData\Local\Temp\poe2-v477-rec\v477_r0.jpg")
    if r1_path.is_file() and r0_path.is_file():
        raw_r1 = cv2.imread(str(r1_path))
        fr_r1 = cv2.resize(raw_r1, (960, 576), interpolation=cv2.INTER_AREA)
        fresh_r1 = WaystoneSupply(tmp_path / "fresh_r1")
        fresh_r1.portal_available = True
        reader.bind(fr_r1, raw_r1, 102.0)
        b1 = reader.read(fr_r1, "hideout", "", (480, 288), False, False, private_hub=True)
        out1 = mod.observe_supply_scene(fresh_r1, reader, fr_r1, b1, (480, 288), "", True, ZONE, 102.0)
        assert out1 is not None and out1.screen == "vendor_dialog"
        r1_close = [t for t in out1.targets if t.name == "close"]
        assert len(r1_close) == 1
        assert abs(r1_close[0].point[0] - 700) <= 6 and abs(r1_close[0].point[1] - 409) <= 6

        raw_r0 = cv2.imread(str(r0_path))
        fr_r0 = cv2.resize(raw_r0, (960, 576), interpolation=cv2.INTER_AREA)
        reader.bind(fr_r0, raw_r0, 103.0)
        assert mod._dialog_rows(reader, fr_r0) == ()


def test_v11482_preserves_empty_stash_memory_across_stale_portal_return_and_resets_when_supplied_or_hub_changed(tmp_path):
    from types import SimpleNamespace
    import numpy as np
    from play_runtime import vision_waystone_supply as mod
    from play_runtime.vision_score_scene import Scene

    frame = np.zeros((576, 960, 3), np.uint8)
    reader = SimpleNamespace(frame=frame, original=frame, region=lambda *a: [])
    supply = WaystoneSupply(tmp_path)
    supply.tier = 1
    floor = Scene("hideout", (), inventory_closed=True)

    supply.observe("stash", ZONE, 10.0, bag_t1=0, stash_t1=0, map_tab_active=True)
    supply.observe("atlas", ZONE, 12.0, slot_empty=True)
    assert supply.stash_at == 10.0 and supply.device_at == 12.0

    mod.observe_supply_scene(supply, reader, frame, Scene("field", ()), None, "", False, "MapWaywardIsle:999", 20.0, need_supply=True)
    assert supply.stash_at < 0 and supply.device_at < 0 and supply.zone == ""

    mod.observe_supply_scene(supply, reader, frame, floor, None, "", True, ZONE, 40.0, need_supply=True)
    back = mod.observe_supply_scene(supply, reader, frame, floor, None, "", True, ZONE, 41.0, need_supply=True)
    assert supply.stash_at == 10.0 and supply.device_at == 12.0 and "supply_seek_vendor" in back.signals

    mod.observe_supply_scene(supply, reader, frame, Scene("field", ()), None, "", False, "MapCliffside:111", 50.0, need_supply=False)
    assert supply.stash_at < 0 and supply.device_at < 0 and supply.hub_zone == ""
    mod.observe_supply_scene(supply, reader, frame, floor, None, "", True, ZONE, 55.0, need_supply=True)
    back_after_supplied = mod.observe_supply_scene(supply, reader, frame, floor, None, "", True, ZONE, 56.0, need_supply=True)
    assert supply.stash_at < 0 and "supply_seek_vendor" not in back_after_supplied.signals

    supply.observe("stash", ZONE, 60.0, bag_t1=0, stash_t1=0, map_tab_active=True)
    mod.observe_supply_scene(supply, reader, frame, floor, None, "", True, "HideoutAlpine:2", 70.0, need_supply=True)
    assert supply.stash_at < 0 and supply.hub_zone != ZONE

    e2e = WaystoneSupply(tmp_path / "e2e_score_observe")
    e2e.tier = 1
    e2e.observe("stash", ZONE, 100.0, bag_t1=0, stash_t1=0, map_tab_active=True)
    e2e.observe("atlas", ZONE, 102.0, slot_empty=True)
    e2e.observe("", "MapWaywardIsle:888", 110.0)
    assert e2e.stash_at < 0 and e2e.device_at < 0
    e2e.observe("", ZONE, 120.0)
    resumed = mod.observe_supply_scene(e2e, reader, frame, floor, None, "", True, ZONE, 121.0, need_supply=True)
    assert e2e.stash_at == 100.0 and e2e.device_at == 102.0 and "supply_seek_vendor" in resumed.signals
    mod.observe_supply_scene(e2e, reader, frame, floor, None, "로딩 중", True, ZONE, 125.0, need_supply=True)
    assert e2e._hub_memory is not None and e2e._hub_memory[0] == ZONE and e2e._hub_memory[1] == 1
    e2e.tier = 2
    assert e2e._hub_memory is None


def test_v11484_stash_reads_t2_stock_and_completes_t2_fallback_through_atlas_activation(tmp_path, monkeypatch):
    from pathlib import Path
    import cv2
    from types import SimpleNamespace
    import numpy as np
    from play_runtime import vision_waystone_supply as mod
    from play_runtime import vision_score_scene as sc
    from play_runtime.vision_atlas_mapping import AtlasObservation
    from play_runtime.vision_score_run import ScoreRun
    from tests.test_vision_score_run import FakeEncoder

    live_stash = Path(r"C:\Users\NX3GAMES\AppData\Local\Temp\poe2-v483-watch\u101154_stash.jpg")
    if live_stash.is_file():
        shot = cv2.imread(str(live_stash))
        raw = np.zeros((1351, 2560, 3), np.uint8)
        raw[:1075, :2048] = cv2.resize(shot[4:], (2048, 1075), interpolation=cv2.INTER_CUBIC)
    else:
        raw = np.full((1351, 2560, 3), 18, np.uint8)
        for idx, x0 in enumerate((75, 168, 254), 1):
            for k in range(idx):
                raw[218:232, x0 + 24 + 6 * k:x0 + 26 + 6 * k] = (210, 210, 210)
        for tier_idx in range(1, 17):
            row, col = divmod(tier_idx - 1, 8)
            tx, ty = 48 + round(87.8 * col), 172 + 81 * row
            glyph = mod._ONE_GLYPH if tier_idx == 2 else mod._ZERO_GLYPH
            for gy in range(glyph.shape[0]):
                for gx in range(glyph.shape[1]):
                    if glyph[gy, gx]:
                        raw[ty + 18 + gy, tx + 27 + gx] = (210, 210, 210)

    counts = mod.stash_tier_counts(raw)
    assert counts is not None and counts[1] == 0 and counts[2] == 1 and all(counts[t] == 0 for t in range(3, 17))
    s1 = mod.stash_tier_slot(raw, 1)
    s2 = mod.stash_tier_slot(raw, 2)
    assert s1 is not None and s1[1] == 0
    assert s2 is not None and s2[1] == 1

    frame = cv2.resize(raw, (960, 576), interpolation=cv2.INTER_AREA)
    stash_cell = (54, 221)
    bag_cell = (700, 340)
    raw_bx = round(bag_cell[0] * 2560 / 960)
    raw_by = round(bag_cell[1] * 1351 / 576)

    state = {"stash_has_t2": True, "bag_has_t2": False, "slot_inserted": False, "cur_tier": 2}
    run = ScoreRun(tmp_path, FakeEncoder(), "t2_e2e")
    run.book.zone = run.book.private_hub = ZONE
    run.book.kind = "hideout"
    run.book.desired_tier = 1
    run.book.supplied = False
    run.reader.desired_tier = run.supply.tier = 1
    run.supply.zone = ZONE
    run.supply.shop_empty_at = 95.0
    run.supply.shop_empty_tier = 1

    def make_raw():
        buf = raw.copy()
        if not state["stash_has_t2"]:
            buf[172:215, 136:187] = (18, 18, 18)
            for gy in range(mod._ZERO_GLYPH.shape[0]):
                for gx in range(mod._ZERO_GLYPH.shape[1]):
                    if mod._ZERO_GLYPH[gy, gx]:
                        buf[172 + 18 + gy, 136 + 27 + gx] = (210, 210, 210)
        if state["bag_has_t2"]:
            buf[raw_by - 12:raw_by + 12, raw_bx - 12:raw_bx + 12] = (170, 175, 140)
        return buf

    monkeypatch.setattr(mod, "_stash_contents", lambda r: (stash_cell,) if state["stash_has_t2"] else ())
    monkeypatch.setattr(mod, "_bag_stock", lambda r, f, cur, des, sup=None: (int(state["bag_has_t2"]) if des == 2 else 0, 50, (bag_cell,) if state["bag_has_t2"] else ()))
    monkeypatch.setattr(sc, "_bag_occupied_cells", lambda r: (bag_cell,) if state["bag_has_t2"] else ())
    monkeypatch.setattr(sc, "activation_point", lambda f, slot: (425, 390))

    run.reader.item_tier = lambda f, pt: (
        state["cur_tier"]
        if (max(abs(pt[0] - stash_cell[0]), abs(pt[1] - stash_cell[1])) <= 6 and state["stash_has_t2"])
        or (max(abs(pt[0] - bag_cell[0]), abs(pt[1] - bag_cell[1])) <= 6 and state["bag_has_t2"])
        or (max(abs(pt[0] - 415), abs(pt[1] - 315)) <= 8 and state["slot_inserted"])
        else 0
    )
    run.reader.region = lambda f, box, scale=4.: []

    cur_raw = make_raw()
    cur_f = cv2.resize(cur_raw, (960, 576), interpolation=cv2.INTER_AREA)
    run.reader.bind(cur_f, cur_raw, 100.0)
    stash_base = sc.Scene("stash", (sc.Target("close", (294, 35)),), signals=("personal", "bag_unmarked"))
    s_obs = mod.observe_supply_scene(run.supply, run.reader, cur_f, stash_base, None, "", True, ZONE, 100.0)
    assert "supply_available_tier_2" in s_obs.signals

    run.offer(cur_f, scene=s_obs, captured=100.0, zone=ZONE, kind="hideout", atlas=False, deaths=0, bound=())
    assert run.book.desired_tier == 2 and run.book.shortage_from == 1
    assert run.supply.tier == 2 and run.reader.desired_tier == 2

    run.reader.bind(cur_f, cur_raw, 101.0)
    s_t2 = mod.observe_supply_scene(run.supply, run.reader, cur_f, stash_base, None, "", True, ZONE, 101.0)
    assert any(t.name == "tab" and max(abs(t.point[0] - s2[0][0]), abs(t.point[1] - s2[0][1])) <= 2 for t in s_t2.targets)

    run.supply.stash_tab_offer = (ZONE, 2, s2[0], 101.0)
    run.supply.tier_tab_opened(ZONE, 101.5, s2[0])
    run.reader.bind(cur_f, cur_raw, 102.0)
    s_hover = mod.observe_supply_scene(run.supply, run.reader, cur_f, stash_base, stash_cell, "", True, ZONE, 102.0)
    assert any(t.name == "stone" and t.point == stash_cell for t in s_hover.targets)

    opts_tr = sc.options(s_hover, ())
    tr_idx = next(i for i, o in enumerate(opts_tr) if o.kind == "transfer" and o.label == "stone")
    monkeypatch.setattr(run.policy, "choose", lambda *a, i=tr_idx: i)
    off_tr = run.offer(cur_f, scene=s_hover, captured=102.0, zone=ZONE, kind="hideout", atlas=False, deaths=0, bound=())
    run.ack(off_tr, True, 102.1)

    state["stash_has_t2"] = False
    state["bag_has_t2"] = True
    cur_raw = make_raw()
    cur_f = cv2.resize(cur_raw, (960, 576), interpolation=cv2.INTER_AREA)
    cur_f[9:22, 594:607] = (18, 33, 199)
    for dt_s in (103.0, 104.0):
        run.reader.bind(cur_f, cur_raw, dt_s)
        s_bag = mod.observe_supply_scene(run.supply, run.reader, cur_f, stash_base, bag_cell, "", True, ZONE, dt_s)
        assert "bag_marked" in s_bag.signals and "bag_unmarked" not in s_bag.signals
        off_w = run.offer(cur_f, scene=s_bag, captured=dt_s, zone=ZONE, kind="hideout", atlas=False, deaths=0, bound=())
        if off_w is not None:
            run.ack(off_w, True, dt_s + 0.02)
    assert run.book.supplied is True

    run.reader.bind(cur_f, cur_raw, 104.5)
    a_node = run.verify_insertion(sc.Scene("atlas", (sc.Target("node", (200, 200)), sc.Target("close", (600, 16))), signals=("atlas",)), ZONE, 104.5)
    opts_node = sc.options(a_node, ())
    node_idx = next(i for i, o in enumerate(opts_node) if o.label == "node")
    monkeypatch.setattr(run.policy, "choose", lambda *a, i=node_idx: i)
    off_node = run.offer(cur_f, scene=a_node, captured=104.5, zone=ZONE, kind="hideout", atlas=False, deaths=0, bound=())
    run.ack(off_node, True, 104.55)

    obs_empty_slot = AtlasObservation(
        zone_kind="hideout", atlas_ui_open=True, atlas_node_selected=True,
        waystone_inserted=False, waystone_slot_point=(415 / 960, 315 / 576),
        inventory_open=True, unidentified_slots=(),
    )
    run.reader.bind(cur_f, cur_raw, 105.0)
    a_unread = run.verify_insertion(run.reader.atlas(cur_f, obs_empty_slot, None), ZONE, 105.0)
    assert any(t.name == "unread" and t.point == bag_cell for t in a_unread.targets)
    a_stone = run.verify_insertion(run.reader.atlas(cur_f, obs_empty_slot, bag_cell), ZONE, 105.2)
    assert any(t.name == "stone" and t.point == bag_cell for t in a_stone.targets)

    opts_ins = sc.options(a_stone, ())
    ins_idx = next(i for i, o in enumerate(opts_ins) if o.kind == "transfer" and o.label == "stone")
    monkeypatch.setattr(run.policy, "choose", lambda *a, i=ins_idx: i)
    off_ins = run.offer(cur_f, scene=a_stone, captured=105.2, zone=ZONE, kind="hideout", atlas=False, deaths=0, bound=())
    assert off_ins is not None
    run.ack(off_ins, True, 105.3)

    state["bag_has_t2"] = False
    state["slot_inserted"] = True
    obs_inserted = AtlasObservation(
        zone_kind="hideout", atlas_ui_open=True, atlas_node_selected=True,
        waystone_inserted=True, waystone_slot_point=(415 / 960, 315 / 576),
        inventory_open=True,
    )
    monkeypatch.setattr(run.policy, "choose", lambda *a: 0)
    run.reader.bind(cur_f, cur_raw, 106.0)
    a_act0 = run.verify_insertion(run.reader.atlas(cur_f, obs_inserted, (415, 315)), ZONE, 106.0)
    off_w = run.offer(cur_f, scene=a_act0, captured=106.0, zone=ZONE, kind="hideout", atlas=False, deaths=0, bound=())
    if off_w is not None:
        run.ack(off_w, True, 106.05)
    run.reader.bind(cur_f, cur_raw, 106.7)
    a_act = run.verify_insertion(run.reader.atlas(cur_f, obs_inserted, (415, 315)), ZONE, 106.7)
    assert "inserted" in a_act.signals and "slot_tier_2" in a_act.signals and any(t.name == "activate" for t in a_act.targets)
    opts_act = sc.options(a_act, ())
    act_idx = next(i for i, o in enumerate(opts_act) if o.label == "activate")
    monkeypatch.setattr(run.policy, "choose", lambda *a, i=act_idx: i)
    off_act = run.offer(cur_f, scene=a_act, captured=106.7, zone=ZONE, kind="hideout", atlas=False, deaths=0, bound=())
    assert off_act is not None
    run.ack(off_act, True, 106.75)
    assert "inserted" in run.book.stages and run.book.slot_tier == 2

    ring_sc = sc.Scene("hideout", (sc.Target("ring", (380, 260)),), inventory_closed=True)
    for t_r in (107.7, 108.2):
        run.offer(cur_f, scene=ring_sc, captured=t_r, zone=ZONE, kind="hideout", atlas=False, deaths=0, bound=())
    assert "activated" in run.book.stages

    run.book.observe("MapT2Test:1", "combat", True, 0, {"portal_entry", "activation_entry"})
    assert run.book.active_tier == 2
    run.book.streak = 2
    run.book.observe("MapT2Test:1", "combat", True, 0, {"complete"})
    run.book.observe(ZONE, "hideout", False, 0, {"voluntary_return"})
    assert run.book.desired_tier == 1 and run.book.shortage_from is None
    run.close()


def test_v11484_review_fixes_strip_false_bag_marked_guard_fallback_cache_and_restore_shortage_on_death(tmp_path, monkeypatch):
    import numpy as np
    from play_runtime import vision_waystone_supply as mod
    from play_runtime import vision_score_scene as sc
    from play_runtime.vision_expedition import Expedition
    from play_runtime.vision_score_run import ScoreRun
    from tests.test_vision_score_run import FakeEncoder

    assert mod._best_fallback_tier(1, stash_counts={1: 1, 2: 4}) is None
    assert mod._best_fallback_tier(2, stash_counts={1: 1, 3: 1}) == 1
    assert mod._best_fallback_tier(1, stash_counts={1: 0, 2: 1}) == 2

    supply = mod.WaystoneSupply(tmp_path)
    supply.zone = ZONE
    supply.tier = 2
    supply.shop_empty_at = 95.0
    supply.shop_empty_tier = 2
    reader = sc.Reader()
    f = np.zeros((576, 960, 3), np.uint8)
    raw = np.zeros((1351, 2560, 3), np.uint8)
    reader.bind(f, raw, 100.0)

    monkeypatch.setattr(mod, "stash_tier_counts", lambda *a: (_ for _ in ()).throw(AssertionError("should not scan all 16 tiers when sc is None on hideout")))
    hide_sc = mod.observe_supply_scene(supply, reader, f, sc.Scene("hideout", (), inventory_closed=True), None, "", True, ZONE, 100.0)
    assert not any(s.startswith("supply_available_tier_") for s in hide_sc.signals)

    scan_calls = []
    monkeypatch.setattr(mod, "stash_tier_slot", lambda *a: ((54, 221), 1, True))
    monkeypatch.setattr(mod, "stash_tier_counts", lambda *a: scan_calls.append(1) or {1: 0, 2: 1})
    monkeypatch.setattr(mod, "_stash_contents", lambda r: ((54, 221),))
    monkeypatch.setattr(mod, "_bag_stock", lambda *a: (0, 50, ()))
    stash_false = sc.Scene("stash", (sc.Target("close", (294, 35)),), signals=("personal", "bag_marked"))
    out_zero = mod.observe_supply_scene(supply, reader, f, stash_false, (54, 221), "", True, ZONE, 101.0)
    assert "bag_marked" not in out_zero.signals and "bag_unmarked" in out_zero.signals
    assert scan_calls == []

    monkeypatch.setattr(mod, "_bag_stock", lambda *a: (None, 50, ((700, 340),)))
    out_none = mod.observe_supply_scene(supply, reader, f, stash_false, None, "", True, ZONE, 102.0)
    assert "bag_marked" not in out_none.signals

    run = ScoreRun(tmp_path, FakeEncoder(), "rev-guard")
    run.book.zone = run.book.private_hub = ZONE
    run.book.kind = "hideout"
    run.book.desired_tier = 2
    run.book.supplied = False
    run.reader.desired_tier = run.supply.tier = 2
    run.supply.bag_count = (2, 0)
    run.offer(f, scene=stash_false, captured=103.0, zone=ZONE, kind="hideout", atlas=False, deaths=0, bound=())
    assert run.book.supplied is False

    run.supply.stash_counts = (ZONE, 101.0, {1: 0, 2: 1})
    run.supply.stash_tab_offer = (ZONE, 2, (54, 221), 103.5)
    run.supply.tier_tab_opened(ZONE, 104.0, (54, 221))
    assert run.supply.stash_counts is None

    run.supply.stash_counts = (ZONE, 104.0, {1: 0, 2: 1})
    run.supply.tier = 1
    assert run.supply.stash_counts is None
    run.close()

    book = Expedition(tmp_path / "exp2")
    book.zone = book.private_hub = ZONE
    book.kind = "hideout"
    book.desired_tier = 1
    book.observe(ZONE, "hideout", False, 0, {"supply_available_tier_2", "slot_empty"})
    assert book.desired_tier == 2 and book.shortage_from == 1
    book.stages.update(("atlas", "selected", "inserted", "activated"))
    book.slot_tier = 2
    book.observe("MapT2Death:1", "combat", True, 0, {"portal_entry", "activation_entry"})
    book.observe("MapT2Death:1", "combat", True, 1, set())
    book.streak = 2
    book.observe("MapT2Death:1", "combat", True, 0, {"complete"})
    book.observe(ZONE, "hideout", False, 0, {"voluntary_return"})
    assert book.desired_tier == 1 and book.shortage_from is None


def test_v11497_t2_tooltip_level_ocr_stash_occlusion_and_vendor_signals(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import numpy as np
    from play_runtime import vision_score_scene as sc
    from play_runtime import vision_waystone_supply as mod
    from tests.test_vision_score_stash import stash_frame

    assert sc._tooltip_level(": -몬스터 레별:66") == 66
    assert sc._tooltip_level("_몬스터 레별:66") == 66
    assert sc._tooltip_level("아이템 레벨: 66") is None

    f = stash_frame()
    f[66, 12:265] = 108
    f[72:82, 98:155:2] = 157
    r = sc.Reader()
    r.desired_tier = 2
    r.bind(f, np.zeros((1351, 2560, 3), np.uint8))

    def fake_region(_frame, box, scale):
        if scale == 4.0:
            return [
                {"text": "경로석 (2등급) - 회피", "x": 80, "y": 6, "w": 102, "h": 14},
                {"text": ": -몬스터 레별:66", "x": 78, "y": 33, "w": 86, "h": 11},
            ]
        if box[3] - box[1] < 25:
            return [{"text": ": -몬스터 레별:66", "x": 78, "y": 3, "w": 86, "h": 11}]
        return [
            {"text": "경로석 (2등급) - 회피", "x": 80, "y": 7, "w": 101, "h": 14},
            {"text": "_몬스터 레별구6", "x": 86, "y": 33, "w": 78, "h": 11},
        ]

    monkeypatch.setattr(r, "region", fake_region)
    assert r.item_tier(f, (31, 247)) == 2

    supply = WaystoneSupply(tmp_path)
    supply.zone = ZONE
    supply.tier = 2
    occluded = [False]
    monkeypatch.setattr(mod, "stash_tier_slot", lambda *a: None if occluded[0] else ((74, 97), 1, True))
    monkeypatch.setattr(mod, "stash_tier_counts", lambda *a: None if occluded[0] else {1: 0, 2: 1})
    monkeypatch.setattr(mod, "_stash_anchors", lambda *a: not occluded[0])
    monkeypatch.setattr(mod, "_stash_contents", lambda *a: ((31, 195),))
    monkeypatch.setattr(mod, "_bag_stock", lambda *a: (0, 50, ()))
    stash_reader = SimpleNamespace(
        frame=f,
        original=f,
        item_tier=lambda _f, pt: 2 if max(abs(pt[0] - 31), abs(pt[1] - 195)) <= 7 else 0,
        region=lambda *a: [],
    )
    base_stash = sc.Scene("stash", (sc.Target("close", (294, 35)), sc.Target("unread", (31, 195))), signals=("personal", "bag_unmarked", "stock"))
    first = mod.observe_supply_scene(supply, stash_reader, f, base_stash, None, "", True, ZONE, 10.0)
    assert "supply_stock_available" in first.signals
    occluded[0] = True
    second = mod.observe_supply_scene(supply, stash_reader, f, base_stash, (36, 196), "", True, ZONE, 11.2)
    assert sc.Target("stone", (31, 195)) in second.targets
    assert "supply_selected_tier_2" in second.signals

    vf = np.zeros((576, 960, 3), np.uint8)
    vf[99:112, 469:482] = (35, 35, 180)
    v_reader = SimpleNamespace(frame=vf, original=vf, item_tier=lambda *a: 1, region=lambda *a: [])
    v_supply = WaystoneSupply(tmp_path / "vendor")
    v_supply.zone = ZONE
    v_supply.device_at = 0.5
    v_supply.stash_at = 1.0
    v_supply.dialog_at = 1.8
    v_supply.last_frame = 1.8
    v_supply.shop_opened(ZONE, 2.0)
    monkeypatch.setattr(mod, "_combined_shop", lambda *a, **kw: True)
    monkeypatch.setattr(mod, "_vendor_stock", lambda *a, **kw: ())
    monkeypatch.setattr(mod, "_bag_gold", lambda *a: 10000)
    fade = mod.observe_supply_scene(v_supply, v_reader, vf, sc.Scene("vendor"), None, "", True, ZONE, 2.2)
    assert "supply_shop_pending" in fade.signals and sc.Target("close", (475, 105)) in fade.targets
    sold = mod.observe_supply_scene(v_supply, v_reader, vf, sc.Scene("vendor"), None, "", True, ZONE, 2.9)
    assert "supply_empty_tier" in sold.signals and "supply_empty_t1" in sold.signals


def test_v11498_occluded_stash_close_dropdown_and_bleedthrough_level(tmp_path, monkeypatch):
    import numpy as np
    from play_runtime import panels as pl
    from play_runtime import vision_score_scene as sc
    from play_runtime import vision_session as vs
    from tests.test_vision_score_stash import stash_frame

    assert sc._tooltip_level("1 -몬스터 레벨: 66") == 66
    assert sc._tooltip_level("0 몬스터 레벨: 66") == 66
    assert sc._tooltip_level("II -몬스터 레별: 66") == 66
    assert sc._tooltip_level("요구 레벨: 65") is None
    assert sc._tooltip_level("아이템 레벨: 66") is None

    f = stash_frame()
    f[66, 12:265] = 108
    f[72:82, 98:155:2] = 157
    r = sc.Reader()
    r.desired_tier = 2
    r.bind(f, np.zeros((1351, 2560, 3), np.uint8))
    monkeypatch.setattr(
        r,
        "region",
        lambda _f, _b, _s: [
            {"text": "경로석 (2등급) - 회피", "x": 64, "y": 6, "w": 81, "h": 11},
            {"text": "1 -몬스터 레벨: 66", "x": 62, "y": 27, "w": 69, "h": 9},
        ],
    )
    assert r.item_tier(f, (31, 195)) == 2

    def fallback_region(_frame, box, scale):
        if scale == 4.0:
            return [
                {"text": "경로석 (2등급) - 회피", "x": 64, "y": 6, "w": 81, "h": 11},
                {"text": ": -몬스터 레별:66", "x": 62, "y": 27, "w": 69, "h": 9},
            ]
        return [
            {"text": "경로석 (2등급) - 회피", "x": 64, "y": 6, "w": 81, "h": 11},
            {"text": "_몬스터 레별구6", "x": 62, "y": 27, "w": 69, "h": 9},
        ]

    monkeypatch.setattr(r, "region", fallback_region)
    monkeypatch.setattr(r, "read_text", lambda _crop, _scale: [{"text": ": -몬스터 레별:66"}])
    assert r.item_tier(f, (31, 195)) == 2
    assert r.item_tier(f.copy(), (31, 195)) == 0

    sf = np.zeros((576, 960, 3), np.uint8)
    sf[29:42, 937:950] = (14, 26, 175)
    sf[26:44, 739:864] = (30, 95, 115)
    sf[26:44, 739:864:2] = (60, 145, 165)
    sf[285:472, 16:348] = 42
    sf[406:408, 16:306] = 95
    sf[50:465, 318:435] = (16, 66, 61)
    sf[406:408, 318:348] = 92
    assert sc._stash_close(sf) is None

    monkeypatch.setattr(vs.demo, "_pause_menu_info", lambda *a, **kw: (False, None))
    monkeypatch.setattr(vs.demo, "_chat", lambda *a: True)
    monkeypatch.setattr(vs.demo, "_stash_grid_chat_override", lambda *a: False)
    monkeypatch.setattr(pl, "passive_text", lambda *a, **kw: [])
    assert vs._score_frame_safety(sf) == "채팅 입력창"
    monkeypatch.setattr(pl, "passive_text", lambda *a, **kw: [{"text": "길드 보관함"}])
    assert vs._score_frame_safety(sf) == "채팅 입력창"
    monkeypatch.setattr(pl, "passive_text", lambda *a, **kw: [{"text": "보관함"}])
    assert vs._score_frame_safety(sf) == ""

    raw_sf = np.zeros((1351, 2560, 3), np.uint8)
    r2 = sc.Reader()
    r2.desired_tier = 2
    r2.bind(sf, raw_sf, 10.0)
    monkeypatch.setattr(sc, "has_map_stash_anchors", lambda *a: True)
    monkeypatch.setattr(sc, "stock_cells", lambda *a: ((31, 195),))
    monkeypatch.setattr(r2, "region", lambda _f, box, _s: [{"text": "보관함"}] if box[0] < 250 else [{"text": "소지품창"}] if box[0] > 690 else [])
    seen = r2.read(sf, "hideout", "", (304, 51), False, False, private_hub=True)
    assert seen is not None and seen.screen == "stash"
    assert "personal" in seen.signals and "inventory_only" not in seen.signals
    assert sc.Target("unread", (31, 195)) in seen.targets




