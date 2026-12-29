import cv2
import numpy as np
import pytest

from play_runtime.vision_score_scene import Reader, Scene, Target, options


def stash_frame():
    frame = np.zeros((576,960,3),np.uint8)
    for x in (325,943):
        frame[29:42,x-6:x+7] = (14,26,175)
    return frame


def test_identify_map_tab_but_do_not_transfer_before_tier_verification(monkeypatch):
    reader = Reader()
    def region(frame, box, scale):
        if box[0] < 200:
            return [{"text":"보관함"}]
        if box[0] > 690:
            return [{"text":"소지품창"}]
        return [{"text":"지도", "x":12, "y":14,"w":16,"h":8},
                {"text":"잡지도", "x":12,"y":24,"w":22,"h":8}]
    monkeypatch.setattr(reader,"region",region)
    observed = reader.stash(stash_frame(), None)
    assert observed.screen == "stash"
    assert len([t for t in observed.targets if t.name == "tab"]) == 1
    assert any(t.name=="close" for t in observed.targets)
    assert not any(option.kind=="transfer" for option in options(observed,()))


@pytest.mark.parametrize("title",["길드 보관함","길드보관함","판매","보관한",""])
def test_stash_title_must_be_unambiguous(monkeypatch,title):
    reader=Reader()
    monkeypatch.setattr(reader,"region",lambda frame,box,scale:[{"text":title}])
    st = reader.stash(stash_frame(), None)
    assert st is not None and st.screen == "stash" and "non_personal_stash" in st.signals
    assert st.targets == (Target("close",(325,35)),)
    assert not any(o.kind == "transfer" for o in options(st, ()))
    scene = reader.read(stash_frame(),"hideout","메뉴 또는 패널",None,False,False,
                        private_hub=False)
    assert scene is None or scene.screen != "stash" or (
        scene.targets == (Target("close",(943,35)),)
        and not any(o.kind == "transfer" for o in options(scene, ()))
    )


def test_atlas_can_be_closed_even_if_no_identified_stones(monkeypatch):
    from play_runtime.vision_atlas_mapping import AtlasObservation
    reader = Reader()
    frame = np.zeros((576,960,3),np.uint8)
    frame[9:22,594:607] = (18,33,199)
    obs = AtlasObservation(zone_kind="hideout", atlas_ui_open=True, atlas_node_selected=True)
    choices = options(reader.atlas(frame,obs,None),())
    assert {c.label for c in choices} == {"","close"}
    assert all(c.kind != "transfer" for c in choices)


def test_covered_world_title_only_offers_hover_to_reveal_the_map(monkeypatch):
    reader = Reader()
    frame = np.zeros((576,960,3),np.uint8)
    frame[9:22,594:607] = (18,33,199)
    def read():
        return reader.read(frame, "hideout", "", (403,75), False, False, private_hub=True)
    monkeypatch.setattr(reader, "region", lambda *args: [{"text":"엔드 게임"}])
    scene = read()
    assert scene.screen == "atlas" and scene.targets == (Target("unread",(600,15)),)
    assert scene.signals == ("covered_title",)
    assert {o.kind for o in options(scene, ("move_up",))} == {"hover","wait"}
    chat_covered = reader.read(frame,"hideout","채팅 입력창",None,False,False,private_hub=True)
    assert chat_covered is not None and chat_covered.screen == "atlas" and "chat_open" in chat_covered.signals
    for kind in ("hideout","town"):
        other = reader.read(frame,kind,"",(403,75),False,False,private_hub=False)
        assert other is None or other.screen != "atlas"
    monkeypatch.setattr(reader, "region", lambda *args: [{"text":"다른 메뉴"}])
    assert read().screen != "atlas"
    frame.fill(0)
    monkeypatch.setattr(reader, "region", lambda *args: [{"text":"엔드게임"}])
    assert read().screen == "hideout"
    reader.close()


def test_inventory_left_open_after_atlas_has_only_a_verified_close_button(monkeypatch):
    frame = stash_frame()
    frame[:, :480] = 0
    reader = Reader()
    monkeypatch.setattr(reader,"region",lambda *a: [{"text":"소지품창"}])
    scene = reader.stash(frame, None)
    assert scene and scene.targets == (Target("close",(943,35)),)
    assert {o.kind for o in options(scene,())} == {"wait","click"}
    assert all(not o.point or o.point[1] < 60 for o in options(scene,()))
    monkeypatch.setattr(reader,"region",lambda *a: [{"text":"설정"}])
    inv_only = reader.stash(frame,None)
    assert inv_only and inv_only.targets == (Target("close",(943,35)),)
    assert {o.kind for o in options(inv_only,())} == {"wait","click"}


def test_typo_with_verified_inventory_header_can_only_close_and_never_transfer(monkeypatch):
    from play_runtime import vision_atlas_mapping as atlas
    reader=Reader()
    frame=stash_frame()
    monkeypatch.setattr(reader,"region",lambda *a: [{"text":"소지품상"}])
    s1 = reader.stash(frame,None)
    assert s1 and s1.targets == (Target("close",(325,35)),)
    assert not any(o.kind == "transfer" for o in options(s1,()))
    monkeypatch.setattr(atlas,"_detect_inventory_panel_header",lambda *a, **kw: True)
    s2 = reader.stash(frame,None)
    assert s2 and s2.targets == (Target("close",(325,35)),)
    assert not any(o.kind == "transfer" for o in options(s2,()))
    frame[:,:480]=0
    assert reader.stash(frame,None).targets == (Target("close",(943,35)),)


def test_edge_tooltip_must_include_whole_prefixed_name_and_matching_monster_level(monkeypatch):
    from play_runtime.vision_score_scene import waystone_tier
    f=stash_frame()
    f[96,15:312]=(113,97,96)
    f[100:110,108:223:2]=(158,144,115)
    reader=Reader()
    def read(frame,box,scale):
        if box[0]>105 or box[2]<225:
            return [{"text":"동상 걸린 경로석"}]
        return [{"text":"동상 걸린 경로석 (1등급) - 완충"},{"text":"몬스터 레벨: 65"}]
    monkeypatch.setattr(reader,"region",read)
    assert reader.item_tier(f,(31,247))==1
    assert reader.item_tier(f,(54,247))==1
    assert not waystone_tier(["동상 걸린 경로석 (1등급) - 완충"])
    assert not waystone_tier(["동상 걸린 경로석 (1등급) - 완충","몬스터 레벨: 66"])
    assert not waystone_tier(["동상 걸린 경로석 (1등급) - 완충","몬스터 레벨: 65","경로석 (2등급)"])


def test_tier_reader_ranks_title_before_tab_lines_and_does_not_run_ocr_per_row(monkeypatch):
    reader=Reader()
    f=stash_frame()
    f[65:70,12:262]=105
    f[75:80,126:154]=145
    f[151:165,12:262]=50
    f[168:175,118:139]=143
    f[203:205,12:252]=82
    f[208:216,86:154:2]=178
    seen=[]
    def scan(frame,box,scale):
        seen.append(box)
        return [{"text":"경로석 (1등급)"},{"text":"몬스터 레벨: 65"}] if box[1]>195 else []
    monkeypatch.setattr(reader,"region",scan)
    assert reader.item_tier(f,(31,299))==1
    assert len(seen)==1


def test_waystone_secondary_text_is_read_from_title_and_rejects_ambiguous_tiers(monkeypatch):
    reader=Reader()
    frame=stash_frame()
    frame[66,12:265]=108
    frame[72:82,98:155:2]=157
    raw=np.zeros((1351,2560,3),np.uint8)
    raw[254:268,287:368:2]=130
    raw[268:277,280:378]=(40,38,185)
    reader.bind(frame,raw)
    title={"text":"강인한 경로석 (1등급) - 사술 결계","x":59,"y":24,"w":129,"h":11}
    monkeypatch.setattr(reader,"region",lambda *a:[title,dict(text="VII")])
    def mono(image, scale):
        assert np.array_equal(np.unique(image),[0,255])
        assert 40<=image.shape[0]<=60
        return [{"text":"몬스터 레벨: 65"}]
    monkeypatch.setattr(reader,"read_text",mono)
    assert reader.item_tier(frame,(54,247))==1
    monkeypatch.setattr(reader,"read_text",lambda *a:[{"text":"몬스터 레벨: 75"}])
    assert reader.item_tier(frame,(54,247))==0
    monkeypatch.setattr(reader,"region",lambda *a:[title,dict(title,text="경로석 (2등급)")])
    monkeypatch.setattr(reader,"read_text",mono)
    assert reader.item_tier(frame,(54,247))==0


def test_unread_tier_one_title_requires_native_title_and_level_corroboration(monkeypatch):
    reader = Reader()
    frame = stash_frame()
    frame[66, 12:265] = 108
    frame[72:82, 98:155:2] = 157
    reader.bind(frame, np.zeros((1351, 2560, 3), np.uint8))
    title = {"text": "경로석(1등급Y", "x": 59, "y": 24, "w": 129, "h": 11}
    level = {"text": "몬스터 레벨: 65"}
    native = [dict(title, text="경로석 (1등급)"), level]
    def scan(pixels, box, scale):
        return [title, level] if scale == 4. else native
    monkeypatch.setattr(reader, "region", scan)
    monkeypatch.setattr(reader, "read_text", lambda *args: [])
    assert reader.item_tier(frame, (31, 325)) == 1
    native[1] = {"text": "몬스터 레벨: 66"}
    assert reader.item_tier(frame, (31, 325)) == 0
    native[1] = level
    native[0] = dict(title, text="경로석 (11등급)")
    assert reader.item_tier(frame, (31, 325)) == 0
    native[0] = dict(title, text="경로석 (1등급)")
    native.append(dict(title, text="경로석 (1등급)"))
    assert reader.item_tier(frame, (31, 325)) == 0
    native.pop()
    title["text"] = "경로석(11등급Y"
    assert reader.item_tier(frame, (31, 325)) == 0


def test_missing_title_punctuation_only_retries_the_same_row_with_corroborated_level(monkeypatch):
    reader = Reader()
    frame = stash_frame()
    frame[66, 585:755] = 108
    frame[72:82, 630:688:2] = 157
    reader.bind(frame, np.zeros((1351, 2560, 3), np.uint8))
    coarse = {"text": "경로석 1등급)", "x": 109, "y": 19, "w": 56, "h": 11}
    level = {"text": "몬스터 레벨: 65"}
    precise = {"text": "경로석 (1등급)"}
    def scan(_, box, scale):
        return [precise] if box[3] - box[1] < 25 else [coarse, level]
    monkeypatch.setattr(reader, "region", scan)
    monkeypatch.setattr(reader, "read_text", lambda *args: [])
    assert reader.item_tier(frame, (668, 357)) == 1
    precise["text"] = "경로석 (1등급) - 화염"
    assert reader.item_tier(frame, (668, 357)) == 1
    coarse["text"] = "Waystone Tier 1)"
    precise["text"] = "Waystone (Tier 1)"
    level["text"] = "Monster Level: 65"
    assert reader.item_tier(frame, (668, 357)) == 1
    coarse["text"] = "Waystone Tier 11)"
    assert reader.item_tier(frame, (668, 357)) == 0


def test_slot_ocr_can_retry_a_damaged_category_but_never_authorizes_it(monkeypatch):
    from play_runtime.vision_score_scene import waystone_tier
    reader = Reader()
    frame = stash_frame()
    frame[66, 321:475] = 108
    frame[72:82, 362:430:2] = 157
    reader.bind(frame, np.zeros((1351, 2560, 3), np.uint8))
    bad = {"text":"경로쒸1등급)", "x":110, "y":18, "w":57, "h":12}
    original = dict(bad, text="경로석 (1등급)")
    level = {"text": "'몬스터 레벨: 65"}
    def scan(_, box, scale):
        if scale == 4.:
            return [bad, {"text": ",몬스터 레벨: 65"}]
        return [original] if box[3] - box[1] < 25 else [original, level]
    monkeypatch.setattr(reader, "region", scan)
    monkeypatch.setattr(reader, "read_text", lambda *args: [])
    assert reader.item_tier(frame, (398, 278)) == 1
    original["text"] = "다른 물건 (1등급)"
    assert reader.item_tier(frame, (398, 278)) == 0
    original["text"] = "경로석 (1등급)"
    level["text"] = "•몬스터 레벨: 66"
    assert reader.item_tier(frame, (398, 278)) == 0
    assert not waystone_tier(["경로석 (1등급)", "•몬스터 레벨: 66"])


def test_only_the_current_tooltip_header_identifies_a_waystone(monkeypatch):
    r = Reader()
    f = np.zeros((576,960,3),np.uint8)
    def local(crop, scale):
        assert crop.shape[0] < 75 and crop.shape[1] <= 280
        return [{"text":"경로석 (1등급)"}]
    monkeypatch.setattr(r,"read_text",local)
    assert r.item_tier(f,(669,390)) == 0
    f[162:164,560:779] = (63,116,133)
    f[174:183,630:715:2] = (177,193,225)
    assert r.item_tier(f,(669,390)) == 1
    monkeypatch.setattr(r,"read_text",lambda *a:[{"text":"엑잘티드 오브"}])
    assert r.item_tier(f,(669,390)) == 0


def test_inventory_grid_and_tier_stamp_only_offer_hover_not_transfer():
    from play_runtime.vision_score_scene import stamped_cells
    raw = np.zeros((1351,2560,3),np.uint8)
    assert not stamped_cells(raw)
    for i in range(6):
        raw[738+i*66,1748:2541] = 95
    for i in range(13):
        raw[738:1069,1748+i*66] = 118
    raw[914:927,1806:1808] = 207
    raw[914:927,1806+11*66:1808+11*66] = 207
    points = stamped_cells(raw)
    assert len(points) == 1
    x,y = points[0]
    assert abs(x-668)<2 and abs(y-385)<2
    raw[913:929,1790:1812] = 192
    assert not stamped_cells(raw)


def test_empty_bag_is_confirmed_by_visible_grid_not_by_closing_inventory(monkeypatch):
    import play_runtime.vision_score_scene as mod
    from types import SimpleNamespace
    reader=Reader()
    frame=stash_frame()
    reader.bind(frame,frame)
    atlas=SimpleNamespace(atlas_node_selected=True,waystone_inserted=False,inventory_open=True,
                          unidentified_slots=())
    monkeypatch.setattr(mod,"stamped_cells",lambda raw: None)
    reader.atlas(frame,atlas,None)
    assert not reader.missing_mark
    monkeypatch.setattr(mod,"stamped_cells",lambda raw: ())
    reader.atlas(frame,atlas,None)
    assert not reader.missing_mark
    reader.atlas(frame.copy(),atlas,None)
    assert not reader.missing_mark
    next_frame=frame.copy()
    reader.bind(next_frame,next_frame)
    reader.atlas(next_frame,atlas,None)
    assert reader.missing_mark
    monkeypatch.setattr(mod,"stamped_cells",lambda raw: ((668,385),))
    reader.atlas(next_frame,atlas,None)
    assert not reader.missing_mark


def test_supply_coordinates_require_two_calibrated_landmarks_and_current_agreement(monkeypatch):
    from play_runtime import vision_score_scene as s
    r=s.Reader()
    im=np.zeros((576,960,3),np.uint8)
    observed={"stash":(22,31),"waypoint":(45,99)}
    monkeypatch.setattr(s,"landmark_offset",lambda raw,kind:observed[kind])
    assert r.supply_position(im,(47,-74))==(22,31)
    observed["stash"]=None
    assert r.supply_position(im,(47,-74)) is None
    observed.update(stash=(3,17),waypoint=(26,85))
    assert r.supply_position(im,(28,-88))==(3,17)
    observed.update(stash=None,waypoint=(9,87))
    assert r.supply_position(im,(11,-86))==(-14,19)
    assert r.supply_position(im,(55,-86)) is None
    observed["waypoint"]=None
    assert r.supply_position(im,(11,-86)) is None
    assert r.supply_position(im,None) is None


def test_tab_stash_observation_requires_marker_and_never_becomes_a_click():
    from play_runtime.vision_score_scene import _TEXT,landmark_offset,Scene
    a=np.zeros((1351,2560,3),np.uint8)
    x,y=1280,round(.485*1351)
    a[y-2:y+3,x-3:x+3]=(0,130,213)
    icon=_TEXT["stash"]
    a[y+110:y+110+len(icon),x:x+icon.shape[1]]=icon[:,:,None]
    assert landmark_offset(a,"stash") is None
    a[y+123:y+129,x+8:x+19]=(77,99,137)
    point=landmark_offset(a,"stash")
    assert point and abs(point[0]-15)<2 and abs(point[1]-115)<2
    assert not any(choice.label=="stash" for choice in options(Scene("hideout",offset=point),()))


def test_covered_stash_title_only_exposes_hover_after_inventory_search_and_border_agree(monkeypatch):
    from play_runtime import vision_atlas_mapping as atlas
    monkeypatch.setattr(atlas,"_detect_inventory_panel_header",lambda *a,**kw: True)
    f=stash_frame()
    f[:,:480]=0
    f[120:403,304:306]=115
    f[403:405,7:306]=95
    reader=Reader()
    text="아이템 강조하기 키워드를 입력하십시오."
    def region(frame,box,scale):
        if box[0]>690:
            return [{"text":"소지품창"}]
        if box[1]>400:
            return [dict(text=text,x=107,y=38,w=136,h=9)]
        return [{"text":"보관右"}]
    monkeypatch.setattr(reader,"region",region)
    def read(private=True):
        return reader.read(f,"hideout","채팅 입력창",None,False,False,private_hub=private)
    non_priv = read(False)
    assert non_priv is None or (non_priv.targets == (Target("close",(943,35)),) and {o.kind for o in options(non_priv,("move_up","mouse_right"))} == {"click","wait"})
    scene=read()
    assert scene is not None and scene.screen=="stash" and "personal" not in scene.signals
    assert {o.kind for o in options(scene,("move_up","mouse_right"))}=={"hover","wait"}
    assert scene.targets[0].point[1]>435
    f[420:422,10:346]=155
    s_border = read()
    assert s_border is None or (s_border.targets == (Target("close",(943,35)),) and not any(o.kind in ("hover","transfer") for o in options(s_border,())))
    f[420:422]=0
    text="채팅 입력창"
    s_chat = read()
    assert s_chat is None or (s_chat.targets == (Target("close",(943,35)),) and not any(o.kind in ("hover","transfer") for o in options(s_chat,())))


def test_stash_bevel_with_separate_dim_sidebar_does_not_match_a_chat_box():
    from play_runtime.vision_score_scene import stash_border_only
    f=stash_frame()
    f[285:472,16:348]=42
    f[393,16:306]=94
    f[394:396,16:306]=67
    f[394:396,310:344]=34
    assert stash_border_only(f,(294,35))
    f[394:416,16:348]=34
    assert not stash_border_only(f,(294,35))


def test_disjoint_tab_highlight_is_not_a_continuous_chat_border():
    from play_runtime.vision_score_scene import stash_border_only
    f=stash_frame()
    for y in range(286,365,26):
        f[y,16:304]=49
    f[339:355,322:348]=27
    assert stash_border_only(f,(294,35))
    f[339:355,322:348]=0
    f[338,322:348]=30
    assert stash_border_only(f,(294,35))
    f[338,304:322]=30
    assert not stash_border_only(f,(294,35))
    f[338,304:322]=0
    f[420:435,16:348]=15
    assert not stash_border_only(f,(294,35))


def test_chat_veto_kept_if_a_real_second_border_extends_past_stash():
    from play_runtime.vision_score_scene import stash_border_only
    frame = stash_frame()
    frame[402:404,12:305] = 99
    assert stash_border_only(frame, (295,35))
    frame[418:420,15:347] = 126
    assert not stash_border_only(frame,(295,35))
    frame[418:420] = 0
    frame[402:404,305:348] = 99
    assert not stash_border_only(frame,(295,35))
    assert not stash_border_only(np.zeros_like(frame),(295,35))


def test_map_and_currency_tab_interior_borders_are_not_the_outer_chat_box():
    from play_runtime.vision_score_scene import stash_border_only
    f=stash_frame()
    f[392:394,12:299] = (0,92,89)
    f[402:404,12:305] = 90
    assert stash_border_only(f,(295,35))
    f[418:438,16:345] = 13
    assert not stash_border_only(f,(295,35))


def test_map_stash_stock_not_offered_if_bag_already_has_one(monkeypatch):
    from play_runtime import vision_score_scene as mod
    reader = Reader()
    frame = stash_frame()
    reader.bind(frame, frame)
    def region(frame,box,scale):
        if box[0] < 200:
            return [{"text":"보관함"}]
        if box[0] > 690:
            return [{"text":"소지품창"}]
        return [{"text":"지도","x":12,"y":14,"w":16,"h":8}]
    monkeypatch.setattr(reader,"region",region)
    monkeypatch.setattr(mod,"stamped_cells",lambda raw: ((668,385),))
    monkeypatch.setattr(mod,"stock_cells",lambda raw: ((32,260),(53,212)))
    s=reader.stash(frame,(32,260))
    assert [t.name for t in s.targets] == ["close"]
    monkeypatch.setattr(mod,"stamped_cells",lambda raw: ())
    monkeypatch.setattr(reader,"item_tier",lambda f,p: 1)
    assert Target("stone",(32,260)) in reader.stash(frame,(32,260)).targets
    assert Target("stone",(32,260)) not in reader.stash(frame,None).targets
    monkeypatch.setattr(reader,"item_tier",lambda f,p: 2)
    assert Target("stone",(32,260)) not in reader.stash(frame,(32,260)).targets


@pytest.mark.parametrize("stash_title", ["길드 보관함", "기드보관함", "유물 보관함"])
def test_non_personal_stash_exposes_only_close_target_and_blocks_supply_side_effects(monkeypatch, tmp_path, stash_title):
    from play_runtime import vision_atlas_mapping as mapping
    from play_runtime.vision_waystone_supply import WaystoneSupply, observe_supply_scene

    reader = Reader()
    frame = stash_frame()
    frame[29:42, 288:301] = (14, 26, 175)
    frame[29:42, 319:332] = 0
    reader.bind(frame, frame, 1.)
    monkeypatch.setattr(mapping, "_detect_atlas_top_chrome", lambda *a, **k: False)
    monkeypatch.setattr(mapping, "_detect_inventory_panel_header", lambda *a, **k: True)

    def region(_f, box, _s):
        if box[0] < 250:
            return [{"text": stash_title}]
        if box[0] > 690:
            return [{"text": "'수지품상"}]
        return [{"text": "지도", "x": 12, "y": 14, "w": 16, "h": 8}]

    monkeypatch.setattr(reader, "region", region)
    observed = reader.read(frame, "hideout", "", None, False, False, private_hub=True)
    assert observed is not None
    assert observed.screen == "stash"
    assert [t.name for t in observed.targets] == ["close"]
    assert observed.targets[0].point[0] < 400
    assert "personal" not in observed.signals
    assert "non_personal_stash" in observed.signals
    assert {(c.kind, c.label) for c in options(observed, ())} == {("wait", ""), ("click", "close")}
    assert reader.static_hub_screen(frame, "hideout", private_hub=True, raw=frame) == "stash"

    supply = WaystoneSupply(tmp_path / "supply.json")
    supply.tier = 1
    supplied_scene = observe_supply_scene(supply, reader, frame, observed, None, "", True, "HideoutShrine:1", 10.)
    assert supplied_scene is observed
    assert [t.name for t in supplied_scene.targets] == ["close"]
    assert supply.stash_seen == 0
    assert supply.stash_at < 0.
    reader.close()


def test_non_personal_stash_structural_garbled_ocr_multi_token_and_chat_override(monkeypatch, tmp_path):
    from play_runtime import vision_atlas_mapping as mapping, vision_score_scene as mod, vision_session
    from play_runtime.vision_waystone_supply import WaystoneSupply, observe_supply_scene

    reader = Reader()
    frame = stash_frame()
    frame[29:42, 288:301] = (14, 26, 175)
    frame[29:42, 319:332] = 0
    reader.bind(frame, frame, 1.)
    monkeypatch.setattr(mapping, "_detect_atlas_top_chrome", lambda *a, **k: False)
    monkeypatch.setattr(mapping, "_detect_inventory_panel_header", lambda *a, **k: True)
    monkeypatch.setattr(mod, "stash_border_only", lambda _f, close: close == (294, 35))

    def garbled_region(_f, box, _s):
        if box[0] < 250:
            return [{"text": "골드 보관합"}]
        if box[0] > 690:
            return [{"text": "소지국챃"}]
        return []

    monkeypatch.setattr(reader, "region", garbled_region)
    sc = reader.read(frame, "hideout", "", None, False, False, private_hub=True)
    assert sc is not None and sc.screen == "stash"
    assert sc.targets == (Target("close", (294, 35)),)
    assert "non_personal_stash" in sc.signals and "personal" not in sc.signals

    def split_personal_region(_f, box, _s):
        if box[0] < 250:
            return [{"text": "보관함"}, {"text": "길드"}]
        if box[0] > 690:
            return [{"text": "소지품창"}]
        return []

    monkeypatch.setattr(reader, "region", split_personal_region)
    multi = reader.stash(frame, None)
    assert multi is not None and multi.targets == (Target("close", (294, 35)),)
    assert "non_personal_stash" in multi.signals and "personal" not in multi.signals

    def garbled_inv_personal_region(_f, box, _s):
        if box[0] < 250:
            return [{"text": "보관함"}]
        if box[0] > 690:
            return [{"text": "소지국챃"}]
        return [{"text": "지도", "x": 12, "y": 14, "w": 16, "h": 8}]

    monkeypatch.setattr(reader, "region", garbled_inv_personal_region)
    personal = reader.stash(frame, None)
    assert personal is not None and personal.screen == "stash" and "non_personal_stash" not in personal.signals

    supply = WaystoneSupply(tmp_path / "supply.json")
    supply.tier = 1
    kept = observe_supply_scene(supply, reader, frame, sc, None, "채팅 입력창", True, "HideoutShrine:1", 10.)
    assert kept is sc and kept.targets == (Target("close", (294, 35)),)
    assert supply.stash_seen == 0 and supply.stash_at < 0.

    monkeypatch.setattr(vision_session.demo, "_pause_menu", lambda *_: False)
    monkeypatch.setattr(vision_session.demo, "_chat", lambda *_: True)
    monkeypatch.setattr(vision_session.demo, "_stash_grid_chat_override", lambda *_: False)
    assert vision_session._score_frame_safety(frame) == ""

    monkeypatch.setattr(mod, "stash_border_only", lambda *_: False)
    assert vision_session._score_frame_safety(frame) == "채팅 입력창"
    reader.close()


def test_v11485_currency_stash_with_green_dropdown_and_map_1_tab_are_recognized(monkeypatch):
    from pathlib import Path
    from play_runtime import vision_session
    from play_runtime.vision_score_scene import stash_border_only

    f = stash_frame()
    f[29:42, 319:332] = 0
    f[29:42, 288:301] = (14, 26, 175)
    f[285:472, 16:348] = 42
    f[406:408, 16:306] = 95
    f[50:465, 318:435] = (16, 66, 61)
    f[406:408, 318:348] = 92
    assert stash_border_only(f, (294, 35))

    reader = Reader()
    reader.bind(f, f, 1.0)
    def region(_f, box, _s):
        if box == (98, 18, 248, 53):
            return [{"text": "보관함"}]
        if box[0] > 690:
            return [{"text": "소지품창"}]
        if box == (318, 50, 435, 220):
            return [{"text": "지도", "x": 17, "y": 15, "w": 14, "h": 9}]
        return [{"text": "지도 1", "x": 15, "y": 10, "w": 23, "h": 9}]
    monkeypatch.setattr(reader, "region", region)
    out = reader.stash(f, None)
    assert out is not None and out.screen == "stash"
    assert Target("tab", (342, 70)) in out.targets

    f[50:465, 318:435] = 0
    out_bar = reader.stash(f, None)
    assert out_bar is not None and any(t.name == "tab" for t in out_bar.targets)

    shot_path = Path(r"C:\Users\NX3GAMES\AppData\Local\Temp\poe2_latest_shot.jpg")
    ev_path = Path(r"C:\Users\NX3GAMES\AppData\Local\Poe2Guide\training\score_rl\evidence\stash.jpg")
    if shot_path.is_file() and ev_path.is_file():
        shot = cv2.imread(str(shot_path))
        ev = cv2.imread(str(ev_path))
        raw = np.resize(ev, (1351, 2560, 3))
        raw[:1080, :2048] = cv2.resize(shot, (2048, 1080), interpolation=cv2.INTER_CUBIC)
        raw[:, 1866:] = cv2.resize(ev, (2560, 1351), interpolation=cv2.INTER_CUBIC)[:, 1866:]
        raw[1080:, :1866] = 28
        fc = cv2.resize(raw, (960, 576), interpolation=cv2.INTER_AREA)
        assert vision_session._score_frame_safety(fc) == ""
        rd2 = Reader()
        rd2.bind(fc, raw, 2.0)
        sc2 = rd2.read(fc, "hideout", "", None, False, False, private_hub=True)
        assert sc2 is not None and sc2.screen == "stash"
        assert any(t.name == "tab" for t in sc2.targets)
        rd2.close()
    reader.close()
