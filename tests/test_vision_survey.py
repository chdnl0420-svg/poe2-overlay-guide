import cv2
import numpy as np

from play_runtime.vision_survey import Survey, registration


def walls():
    image=np.zeros((284,640),np.uint8)
    rng=np.random.default_rng(33)
    for x,y in rng.integers([130,70],[410,185],(22,2)):
        cv2.line(image,(x,y),(x+35,y+8),1,1)
    return image


def test_two_independent_measurements_needed_and_wrong_world_or_ambiguous_match_is_rejected(tmp_path):
    a=walls()
    b=np.roll(a,-20,axis=1)
    current=np.roll(a,60,axis=1)
    assert registration(a,b)==(-80,0)
    assert registration(a,np.zeros_like(a)) is None
    assert registration(a,np.maximum(a,b)) is None
    m=Survey(tmp_path)
    m.observe("MapA:7",a,(640,90))
    m.observe("MapA:7",a,(640,90))
    assert m.observe("MapA:7",current,None) is None
    m.observe("MapA:7",b,(170,-21))
    assert m.observe("MapA:7",current,None) is None
    m.observe("MapA:7",a,(640,90))
    m.observe("MapA:7",b,(560,90))
    assert m.observe("MapA:7",current,None)==(880,90)
    restored=Survey(tmp_path)
    assert restored.observe("MapA:7",current,None)==(880,90)
    assert restored.observe("MapA:7",b,None) is None
    assert restored.observe("MapA:7",np.zeros_like(a),None) is None
    assert restored.observe("MapA:8",current,None) is None


def test_connected_distance_rewards_a_detour_without_filling_an_unknown_gap():
    from play_runtime.vision_survey import reach_distance
    def take(down):
        edge=np.zeros((1304,1520),np.uint8)
        shape=np.array([(720,605),(800,605),(800,802),(912,802),
                        (912,605),(991,605),(991,880),(720,880)],np.int32)
        cv2.polylines(edge,[shape-np.array([0,down],dtype=np.int32)],True,255,3)
        return reach_distance(edge,(204,-down))
    assert take(0)>425 and take(0)-take(76)>56
    assert reach_distance(np.zeros((1304,1520),np.uint8),(204,0)) is None


def test_same_observed_edge_is_retained_if_a_different_gate_is_slightly_nearer(tmp_path):
    a=walls()
    b=np.roll(a,-20,axis=1)
    m=Survey(tmp_path)
    m.observe("MapA:5",a,(640,90))
    assert m.observe("MapA:5",b,(545,-55),((545,-55),(560,90)))==(560,90)
    assert m.observe("MapA:5",np.roll(a,60,axis=1),None)==(880,90)


def test_visible_frontier_beats_old_projection_and_unrelated_frames_do_not_create_a_goal(tmp_path):
    a=walls()
    b=np.roll(a,-20,axis=1)
    current=np.roll(a,60,axis=1)
    m=Survey(tmp_path)
    m.observe("MapA:5",a,(640,90))
    m.observe("MapA:5",b,(560,90))
    assert m.observe("MapA:5",current,(42,30))==(42,30)
    assert m.observe("MapA:5",np.fliplr(current).copy(),None) is None
    assert m.observe("",current,None) is None
