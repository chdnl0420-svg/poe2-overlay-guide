import cv2
import numpy as np
import pytest

from play_runtime import vision_score_scene


def overlay(groups=(), count=6):
    raw = np.zeros((1351, 1800, 3), np.uint8)
    x, y = raw.shape[1]//2, round(.485*raw.shape[0])
    raw[y-2:y+2, x-3:x+3] = (30, 112, 226)
    offsets = ((-22, 1), (-10, 19), (10, 17), (22, -2), (10, -19), (-11, -17))
    for u, v in groups:
        for dx, dy in offsets[:count]:
            point = (x+u+dx, y+v+dy)
            cv2.ellipse(raw, point, (6, 7), 23, 0, 360, (245, 215, 170), -1)
            cv2.ellipse(raw, point, (5, 6), 23, 0, 360, (241, 163, 54), -1)
            cv2.ellipse(raw, point, (2, 3), 23, 0, 360, (90, 47, 25), -1)
    return raw


@pytest.mark.parametrize("offset,count", [((117, -75), 6), ((-97, 61), 4)])
def test_portal_group_follows_map_relative_position(offset, count):
    point = vision_score_scene.portal_group_offset(overlay([offset], count))
    assert point is not None and np.linalg.norm(np.subtract(point, offset)) <= 4


def test_portal_group_rejects_waypoint_world_portal_and_ambiguous_or_missing_map():
    raw = overlay([(60, 115)], count=1)
    cv2.ellipse(raw, (1020, 550), (43, 67), 14, 0, 360, (240, 158, 40), 5)
    assert vision_score_scene.portal_group_offset(raw) is None
    assert vision_score_scene.portal_group_offset(overlay([(-130, 30), (95, -60)])) is None
    raw = overlay([(118, 55)])
    raw[651:660, 895:906] = 0
    assert vision_score_scene.portal_group_offset(raw) is None


def test_three_marks_do_not_confirm_a_group_even_with_a_labeled_device():
    offset = (70, 85)
    raw = overlay([offset], 3)
    assert vision_score_scene.portal_group_offset(raw) is None
    x, y = raw.shape[1]//2 + offset[0], round(.485*raw.shape[0]) + offset[1]
    cv2.ellipse(raw, (x,y), (8,6), 0, 0, 360, (29,142,225), -1)
    glyph = vision_score_scene._TEXT["device"]
    assert vision_score_scene.portal_group_offset(raw) is None
    raw[y-20:y-20+glyph.shape[0], x-23:x-23+glyph.shape[1]][glyph>0] = 240
    assert vision_score_scene.portal_group_offset(raw) is None


@pytest.mark.parametrize("case",["open","town","partial","ambiguous","no_map","no_text","no_portal","covered","stacked"])
def test_grouped_portal_titles_are_observations_only_with_visual_support(monkeypatch,case):
    from play_runtime.vision_score_scene import Reader
    reader=Reader()
    raw=overlay([(0,0)],3 if case=="no_map" else 6)
    frame=np.full((576,960,3),40,np.uint8)
    pts=[(385,138),(436,210),(524,210),(578,138)]
    if case=="partial":
        pts=pts[:2]
    if case=="stacked":
        pts=[pts[0]]*4
    captions=[]
    for i,(x,y) in enumerate(pts):
        if case!="no_text":
            frame[y-3:y+3,x-12:x+12:2]=174
        if case!="no_portal":
            frame[y+16:y+66,x+4:x+10]=(226,115,31)
        captions.append((x,y,"폐허 해안" if case!="ambiguous" or i<2 else "오래된 섬"))
    def region(f,box,scale):
        return [dict(text=name,x=x-14-box[0],y=y-5-box[1],w=28,h=10) for x,y,name in captions]
    monkeypatch.setattr(reader,"region",region)
    reader.bind(frame,raw,1.)
    reader.return_label="직전 지도"
    scene=reader.read(frame,"town" if case=="town" else "hideout","메뉴 또는 패널" if case=="covered" else "",
                      None,False,True,private_hub=True)
    seen={t.point for t in scene.targets if t.name=="ring"} if scene else set()
    assert seen==(set(pts) if case in ("open", "covered") else set())
