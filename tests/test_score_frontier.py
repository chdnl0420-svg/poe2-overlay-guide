import cv2
import numpy as np

from play_runtime.vision_score_scene import frontier_offsets, Scene, options


def sample():
    raw=np.zeros((1351,2560,3),np.uint8)
    cx,cy=1280,round(.485*1351)
    raw[cy-2:cy+3,cx-3:cx+3] = (0,130,213)
    return raw,(cx,cy)


def test_narrow_turn_with_one_flared_wall_needs_independent_support_on_both_sides():
    from play_runtime.vision_score_scene import _narrow_corridor
    edges=np.zeros((100,100),np.uint8)
    ends=[np.array([61.,56.]),np.array([56.,38.])]
    cv2.line(edges,(56,38),(28,46),255,2)
    cv2.line(edges,(61,56),(44,80),255,2)
    assert _narrow_corridor(edges,ends)
    empty=np.zeros_like(edges)
    cv2.line(empty,(56,38),(28,46),255,2)
    assert not _narrow_corridor(empty,ends)
    cv2.line(empty,(61,56),(79,76),255,2)
    assert not _narrow_corridor(empty,ends)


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


def test_fog_colored_arc_in_globe_never_becomes_a_map_goal():
    raw,(x,y)=sample()
    for dx,dy in ((1124,462),(118,-149)):
        cv2.line(raw,(x+dx-47,y+dy),(x+dx+47,y+dy),(180,139,68),3)
        for end in (-47,47):
            cv2.line(raw,(x+dx+end,y+dy),(x+dx+end,y+dy-32),(158,131,131),2)
    found=frontier_offsets(raw)
    assert len(found)==1 and abs(found[0][0]-118)<3


def test_transition_from_offscreen_memory_to_visible_edge_has_no_horizontal_blind_band():
    raw,(x,y)=sample()
    cv2.line(raw,(x+805,y-40),(x+805,y+61),(180,139,68),3)
    for dy in (-40,61):
        cv2.line(raw,(x+805,y+dy),(x+780,y+dy),(158,131,131),2)
    assert any(abs(px-805)<4 for px,_ in frontier_offsets(raw))


def test_wide_frontier_beyond_center_crop_is_not_dropped():
    raw,(x,y)=sample()
    cv2.ellipse(raw,(x,y+192),(138,92),0,45,135,(180,139,68),3)
    for dx in (-98,98):
        cv2.line(raw,(x+dx,y+257),(x+dx,y+219),(158,131,131),2)
    assert any(240<py<320 for _,py in frontier_offsets(raw))


def test_distant_survey_keeps_true_distance_and_does_not_follow_dark_projectiles():
    from play_runtime.vision_score_scene import features
    raw,(x,y)=sample()
    for dy,color in ((514,(180,139,68)),(405,(116,91,50)),(624,(180,139,68))):
        cv2.line(raw,(x-70,y+dy),(x+70,y+dy),color,3)
        for dx in (-70,70):
            cv2.line(raw,(x+dx,y+dy),(x+dx,y+dy-31),(158,131,131),2)
    observed=frontier_offsets(raw)
    assert sorted(y for _,y in observed)==[514,624]
    scene=Scene("field",offset=observed[0])
    vector,_=features(cv2.resize(raw,(960,576)),scene,options(scene,()),[0.]*96,None)
    assert abs(vector[-1]*160-observed[0][1])<4


def test_only_a_clipped_consistent_arc_with_a_real_wall_at_the_other_end_is_retained():
    raw,(x,y)=sample()
    cv2.line(raw,(x+13,y+663),(x+128,y+587),(180,139,68),3)
    assert not frontier_offsets(raw)
    cv2.line(raw,(x+128,y+587),(x+128,y+530),(158,131,131),2)
    points=frontier_offsets(raw)
    assert len(points)==1 and points[0][1]>580
    raw[y+630:]=0
    assert not frontier_offsets(raw)


def test_small_gate_needs_parallel_banks_and_is_not_a_portal_flash():
    raw,(x,y)=sample()
    cv2.line(raw,(x+72,y+60),(x+95,y+60),(180,139,68),3)
    for dx in (72,95):
        cv2.line(raw,(x+dx,y+60),(x+dx,y+26),(158,131,131),2)
    assert len(frontier_offsets(raw))==1
    missing=raw.copy()
    missing[y+24:y+55,x+91:x+99]=0
    assert not frontier_offsets(missing)
    raw[y+65:y+90,x+60:x+116]=(245,248,255)
    assert not frontier_offsets(raw)


def test_long_curved_edge_is_verified_by_width_and_both_ends_instead_of_total_length():
    raw,(x,y)=sample()
    cv2.ellipse(raw,(x,y+456),(171,125),0,0,180,(180,139,68),3)
    for dx in (-171,171):
        cv2.line(raw,(x+dx,y+456),(x+dx,y+408),(158,131,131),2)
    assert len(frontier_offsets(raw))==1
    cv2.ellipse(raw,(x,y+456),(171,125),0,0,180,(180,139,68),15)
    assert not frontier_offsets(raw)


def test_tiny_gap_across_a_verified_frontier_does_not_destroy_the_observation():
    raw,(x,y)=sample()
    cv2.line(raw,(x-82,y+80),(x+82,y+80),(180,139,68),3)
    for dx in (-82,82):
        cv2.line(raw,(x+dx,y+80),(x+dx,y+47),(158,131,131),2)
    raw[y+75:y+86,x-2:x+3]=0
    assert len(frontier_offsets(raw)) == 1
    raw[y+75:y+86,x-26:x+31]=0
    assert not frontier_offsets(raw)


def test_sustained_frontier_is_an_observation_and_not_a_force_command():
    from play_runtime.vision_score_scene import Reader
    reader=Reader()
    assert reader.track_frontier(((30,70),(-120,30))) == (30,70)
    assert reader.track_frontier(((-32,-11),(40,63))) == (40,63)
    assert reader.track_frontier(()) == (40,63)
    assert reader.track_frontier(((-32,-11),(30,48))) == (30,48)
    assert reader.track_frontier(((-168,-80),)) == (30,48)
    assert reader.track_frontier(((-170,-81),)) == (-170,-81)


def test_lower_left_direction_can_be_aimed_without_entering_chat_and_hold_is_chosen():
    f=Scene("field",bars=((312,441,42),))
    pool=options(f,("move_down","mouse_right"))
    assert len({p.duration for p in pool if p.keys==("move_down",)}) > 1
    shots=[p.point for p in pool if p.keys==("mouse_right",)]
    assert not any(x<435 and y>=245 for x,y in shots)
    assert any(437<=x<472 and y>257 for x,y in shots)


def test_open_inland_corridor_gap_without_fog_is_detected_while_closed_walls_are_not():
    raw, (cx, cy) = sample()
    pts_outer = np.array([
        (cx - 260, cy - 160), (cx + 260, cy - 160),
        (cx + 260, cy + 52), (cx + 260, cy + 108),
        (cx + 260, cy + 200), (cx - 260, cy + 200),
    ], np.int32)
    cv2.polylines(raw, [pts_outer], True, (158, 131, 131), 3)
    raw[cy + 52:cy + 108, cx + 250:cx + 270] = 0
    cv2.line(raw, (cx - 260, cy - 60), (cx - 260, cy + 60), (180, 139, 68), 3)
    found = frontier_offsets(raw)
    assert any(210 <= px <= 300 and 50 <= py <= 110 for px, py in found)
    assert any(px <= -220 and abs(py) <= 40 for px, py in found)

    sealed = raw.copy()
    cv2.line(sealed, (cx + 260, cy + 48), (cx + 260, cy + 112), (158, 131, 131), 3)
    found_sealed = frontier_offsets(sealed)
    assert not any(210 <= px <= 300 and 50 <= py <= 110 for px, py in found_sealed)


def test_open_corridor_handles_wide_gaps_corner_walls_and_small_aspect_crops():
    for gap_px in (80, 100):
        raw, (cx, cy) = sample()
        half_g = gap_px // 2
        pts = np.array([
            (cx - 260, cy - 160), (cx + 260, cy - 160),
            (cx + 260, cy + 80 - half_g), (cx + 260, cy + 80 + half_g),
            (cx + 260, cy + 200), (cx - 260, cy + 200),
        ], np.int32)
        cv2.polylines(raw, [pts], True, (158, 131, 131), 3)
        raw[cy + 80 - half_g:cy + 80 + half_g, cx + 248:cx + 272] = 0
        found = frontier_offsets(raw)
        assert any(200 <= px <= 290 and 50 <= py <= 110 for px, py in found)

    raw_corner, (cx, cy) = sample()
    pts_c = np.array([
        (cx - 260, 3), (cx + 260, 3),
        (cx + 260, cy + 40), (cx + 260, cy + 120),
        (cx + 260, cy + 220), (cx - 260, cy + 220),
    ], np.int32)
    cv2.polylines(raw_corner, [pts_c], True, (158, 131, 131), 3)
    raw_corner[cy + 40:cy + 120, cx + 248:cx + 272] = 0
    found_c = frontier_offsets(raw_corner)
    assert any(200 <= px <= 290 and 50 <= py <= 110 for px, py in found_c)

    small = np.zeros((576, 960, 3), np.uint8)
    sx, sy = 480, round(0.485 * 576)
    small[sy - 1:sy + 2, sx - 2:sx + 2] = (0, 130, 213)
    pts_s = np.array([
        (sx - 110, sy - 70), (sx + 110, sy - 70),
        (sx + 110, sy + 18), (sx + 110, sy + 50),
        (sx + 110, sy + 90), (sx - 110, sy + 90),
    ], np.int32)
    cv2.polylines(small, [pts_s], True, (158, 131, 131), 2)
    small[sy + 18:sy + 50, sx + 104:sx + 116] = 0
    cv2.rectangle(small, (10, 10), (70, 50), (158, 131, 131), 2)
    cv2.rectangle(small, (900, 40), (950, 160), (158, 131, 131), 2)
    found_s = frontier_offsets(small)
    assert any(200 <= px <= 300 and 40 <= py <= 120 for px, py in found_s)
