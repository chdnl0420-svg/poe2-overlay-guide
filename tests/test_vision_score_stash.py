import cv2
import numpy as np
import pytest

from play_runtime.vision_score_scene import Reader, Target, options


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
    assert reader.stash(stash_frame(), None) is None
    assert reader.read(stash_frame(),"hideout","메뉴 또는 패널",None,False,False,
                       private_hub=False) is None


def test_atlas_can_be_closed_even_if_no_identified_stones(monkeypatch):
    from play_runtime.vision_atlas_mapping import AtlasObservation
    reader = Reader()
    frame = np.zeros((576,960,3),np.uint8)
    frame[9:22,594:607] = (18,33,199)
    obs = AtlasObservation(zone_kind="hideout", atlas_ui_open=True, atlas_node_selected=True)
    choices = options(reader.atlas(frame,obs,None),())
    assert {c.label for c in choices} == {"","close"}
    assert all(c.kind != "transfer" for c in choices)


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
    assert reader.stash(frame,None) is None


def test_typo_with_verified_inventory_header_can_only_close_and_never_transfer(monkeypatch):
    from play_runtime import vision_atlas_mapping as atlas
    reader=Reader()
    frame=stash_frame()
    monkeypatch.setattr(reader,"region",lambda *a: [{"text":"소지품상"}])
    assert reader.stash(frame,None) is None
    monkeypatch.setattr(atlas,"_detect_inventory_panel_header",lambda *a, **kw: True)
    assert reader.stash(frame,None) is None
    frame[:,:480]=0
    assert reader.stash(frame,None).targets == (Target("close",(943,35)),)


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
