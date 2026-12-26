import cv2
import numpy as np

from play_runtime.vision_score_scene import frontier_offsets, Scene, options


def sample():
    raw=np.zeros((1351,2560,3),np.uint8)
    cx,cy=1280,round(.485*1351)
    raw[cy-2:cy+3,cx-3:cx+3] = (0,130,213)
    return raw,(cx,cy)


def test_only_measured_map_edges_can_supply_direction_not_input():
    raw,(x,y)=sample()
    cv2.ellipse(raw,(x,y+14),(84,75),0,45,135,(180,139,68),3)
    assert not frontier_offsets(raw)
    for dx in (-59,59):
        cv2.line(raw,(x+dx,y+67),(x+dx,y+30),(158,131,131),2)
    offsets=frontier_offsets(raw)
    assert len(offsets)==1
    ax,ay=offsets[0]
    assert abs(ax)<6 and 66<ay<95
    choices=options(Scene("field",offset=offsets[0]),("move_up","move_down"))
    assert {c.keys for c in choices} == {(),("move_up",),("move_down",)}
    raw[y-6:y+6,x-6:x+6]=0
    assert not frontier_offsets(raw)


def test_reject_spell_glow_within_player_map():
    raw,(x,y)=sample()
    cv2.circle(raw,(x,y+25),52,(180,139,68),19)
    assert not frontier_offsets(raw)


def test_sustained_frontier_is_an_observation_and_not_a_force_command():
    from play_runtime.vision_score_scene import Reader
    reader=Reader()
    assert reader.track_frontier(((30,70),(-120,30))) == (30,70)
    assert reader.track_frontier(((-32,-11),(40,63))) == (40,63)
    assert reader.track_frontier(()) is None
    assert reader.track_frontier(((-32,-11),(30,48))) == (30,48)
    assert reader.track_frontier(((-168,-80),)) is None
    assert reader.track_frontier(((-170,-81),)) == (-170,-81)
