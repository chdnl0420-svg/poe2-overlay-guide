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


def test_frame_observer_routes_only_verified_shortage_in_private_hub(tmp_path, monkeypatch):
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
    floor = Scene("hideout",(Target("device",(410,315)),),inventory_closed=True)
    def inspect(scene,t,private=True):
        return mod.observe_supply_scene(supply,reader,f,scene,None,"",private,ZONE,t)
    assert not inspect(stash,1.).targets
    assert "supply_empty_t1" in inspect(stash,2.).signals
    assert inspect(floor,3.).targets == (Target("device",(410,315)),)
    assert "supply_check_device" in inspect(floor,3.5).signals
    atlas = Scene("atlas",(Target("close",(600,20)),),signals=("selected","bag_unmarked"))
    inspect(atlas,4.)
    inspect(atlas,4.2)
    assert inspect(floor,5.).targets == (Target("supply_vendor",(681,71)),)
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
    assert not see(1.).targets
    verified=see(2.)
    assert "supply_empty_tier" in verified.signals and verified.targets==(close,)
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
    assert mod._bag_stock(reader,frame,None,1,supply)[0] is None
