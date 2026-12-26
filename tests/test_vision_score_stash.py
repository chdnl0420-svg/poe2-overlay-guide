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
