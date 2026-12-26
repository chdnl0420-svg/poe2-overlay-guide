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
