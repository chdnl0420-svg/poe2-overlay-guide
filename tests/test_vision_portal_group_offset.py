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
