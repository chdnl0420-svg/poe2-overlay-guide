import cv2
import numpy as np

from play_runtime.vision_survey import Survey, registration


def test_partial_death_photo_coverage_keeps_unique_overlap_evidence_at_viewport_edge():
    rng = np.random.default_rng(421)
    a = (rng.random((338, 640)) < .019).astype(np.uint8)
    b = (rng.random(a.shape) < .019).astype(np.uint8)
    b[:, 450:] = a[:, :190]
    assert registration(a, b, extended=True) is None
    assert registration(a, b, extended=True, partial_reference=True) == (1800, 0)
    unrelated = (rng.random(a.shape) < .019).astype(np.uint8)
    assert registration(a, unrelated, extended=True, partial_reference=True) is None
    assert registration(a, b[:-8], extended=True, partial_reference=True) is None


def test_boss_return_requires_two_consistent_map_views_and_is_scoped_to_instance(tmp_path, monkeypatch):
    from play_runtime import vision_survey as module
    survey = Survey(tmp_path)
    zone = "MapTrial:23"
    mask = np.zeros((338, 640), np.uint8)
    photo = np.zeros((576, 960, 3), np.uint8)
    survey._open(zone, mask.shape)
    survey.pair = ((mask.copy(), (80, 40)), (mask.copy(), (124, 40)))
    survey.goals = [[300, 140]]
    survey.pair_id = 0
    for shifts in (((15, 30), None), ((15, 30), (159, 30)), ((15, 30), (59, 30))):
        results = iter(shifts)
        monkeypatch.setattr(module, "registration", lambda *a, **kw: next(results))
        saved = survey.remember_boss_death(zone, photo, 10.)
        assert saved == (shifts[-1] == (59, 30))
    monkeypatch.setattr(Survey, "_locate", lambda self, m: (120, 60))
    assert survey.boss_offset(zone, mask) == (55, 50)
    restored = Survey(tmp_path)
    restored._open(zone, mask.shape)
    assert restored.boss_offset(zone, mask) == (55, 50)
    restored.finish_boss_return()
    assert restored.boss_offset(zone, mask) is None
    assert not restored.remember_boss_death(zone, photo, 10.)
    restored._open("MapTrial:24", mask.shape)
    assert restored.boss_offset("MapTrial:24", mask) is None


def test_nearby_boss_room_across_a_wall_is_not_an_arrival(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from play_runtime import vision_survey as module
    s = Survey(tmp_path)
    zone = "MapTrial:7"
    mask = np.zeros((338, 640), np.uint8)
    s._open(zone, mask.shape)
    s.pair = ((mask, (20, 0)), (mask.copy(), (60, 0)))
    s.pair_id = 0
    s.goals = [[0, 0]]
    s.boss_world = (10., 0.)
    monkeypatch.setattr(s, "_locate", lambda pixels: (0, 0))
    monkeypatch.setattr(module, "cost_surface", lambda *args: SimpleNamespace(distance=132.))
    assert s.observe(zone, mask, None) == (10, 0)
    assert s.goal == "boss_retry"
    assert s.boss_world == (10., 0.)
    monkeypatch.setattr(module, "cost_surface", lambda *args: SimpleNamespace(distance=12.))
    assert s.observe(zone, mask, None) is None
    assert s.cost is None and s.boss_world is None


def test_tab_wall_path_survives_lower_left_bend_and_bottom_gate(tmp_path):
    from play_runtime.vision_survey import wall_observation
    raw=np.zeros((1351,2560,3),np.uint8)
    path=np.array([(1310,610),(584,610),(584,1040),(1090,1040),(1090,1310),
                   (1240,1310),(1240,898),(736,898),(736,742),(1310,742)],np.int32)
    cv2.polylines(raw,[path],True,(158,131,131),2)
    cv2.line(raw,(55,1110),(272,1272),(158,131,131),2)
    wall=wall_observation(raw)
    m=Survey(tmp_path)
    m.observe("MapA:4",wall,(-120,625))
    assert m.cost is not None and m.cost.distance>1350
    assert m.cost.gain((-32,0))>15 and m.cost.gain((0,120))==0
    assert not wall[-60:,:80].any()


def test_fast_pan_reassociates_a_visible_gate_before_a_nearer_candidate(tmp_path):
    a=walls()
    b=np.roll(a,-35,axis=1)
    m=Survey(tmp_path)
    m.observe("MapA:2",a,(280,20))
    assert m.observe("MapA:2",b,None,((2,17),(140,20)))==(140,20)
    assert m.goal is not None
    assert m.observe("MapA:2",b,None,((2,17),)) is None


def test_new_frontier_reuses_identity_after_pan_back_and_restart(tmp_path):
    a=walls()
    b=np.roll(a,-18,axis=1)
    m=Survey(tmp_path)
    m.observe("MapA:1",a,(155,80))
    m.observe("MapA:1",b,(83,80))
    first=m.goal
    assert first is not None
    m.observe("MapA:1",b,(-180,190))
    assert m.goal is None
    m.observe("MapA:1",a,(-108,190))
    assert m.goal is not None and m.goal!=first
    m=Survey(tmp_path)
    m.observe("MapA:1",a,(155,80))
    m.observe("MapA:1",b,(83,80))
    assert m.goal==first
    m.observe("MapA:2",a,(155,80))
    assert m.goal is None


def test_open_fog_mouth_preserves_a_scoring_surface_for_motion(tmp_path):
    from play_runtime.vision_survey import wall_observation
    frame=np.zeros((1351,2560,3),np.uint8)
    cv2.polylines(frame,[np.array([(1160,985),(1160,550),(1400,550),(1400,985)],np.int32)],
                  False,(158,131,131),2)
    cv2.line(frame,(1160,985),(1400,985),(180,139,68),2)
    m=Survey(tmp_path)
    m.observe("MapC:5",wall_observation(frame),(0,330))
    assert m.cost and 310<m.cost.distance<355
    assert m.cost.gain((0.,40.))>25
    assert m.cost.gain((0.,-40.))<-25


def test_vertical_checkpoint_reentry_uses_two_anchors_beyond_half_the_frame(tmp_path):
    world=np.zeros((550,640),np.uint8)
    cv2.rectangle(world,(294,103),(346,477),1,2)
    rng=np.random.default_rng(483)
    for x,y in rng.integers((98,211),(257,323),(45,2)):
        cv2.line(world,(int(x),int(y)),(int(x+27),int(y+8)),1,1)
    m=Survey(tmp_path)
    m.observe("MapReentry:1",world[180:518],(0,260))
    m.observe("MapReentry:1",world[200:538],(0,180))
    restored=Survey(tmp_path)
    assert restored.observe("MapReentry:1",world[:338],None)==(0,980)
    assert restored.cost is not None and 970<restored.cost.distance<1000
    assert restored.cost.gain((0,36))>30
    old=world[:338].copy()
    cv2.line(old,(293,234),(347,234),1,3)
    restored.links=[(old,(0,980))]
    assert restored.observe("MapReentry:1",world[:338],None)==(0,980)
    assert restored.cost is not None
    assert restored.observe("MapReentry:2",world[:338],None) is None


def test_rejoining_distant_checkpoint_uses_linked_observations_in_same_instance_only(tmp_path):
    rng=np.random.default_rng(9)
    scene=np.zeros((850,640),np.uint8)
    cv2.rectangle(scene,(288,73),(352,805),1,2)
    for x,y in rng.integers((88,15),(254,813),(215,2)):
        cv2.line(scene,(int(x),int(y)),(int(x+24),int(y+8)),1,1)
    m=Survey(tmp_path)
    for y in (420,450):
        m.observe("MapA:7",scene[y:y+338],(0,(639-y-164)*4))
    assert m.observe("MapA:7",scene[:338],None) is None
    assert not m.remember("MapA:7",scene[264:602])
    for y in (365,330,285,250,210,170,125,95,60):
        assert m.remember("MapA:7",scene[y:y+338])
    restored=Survey(tmp_path)
    assert restored.observe("MapA:7",scene[:338],None)==(0,1900)
    assert restored.cost and 1880<restored.cost.distance<1910
    assert restored.observe("MapA:8",scene[:338],None) is None
    assert not restored.remember("MapA:8",scene[110:448])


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


def test_scoring_surface_distinguishes_progress_from_the_wrong_side_of_a_barrier():
    from play_runtime.vision_survey import cost_surface
    mask=np.zeros((284,640),np.uint8)
    poly=np.array([(270,123),(335,123),(335,207),(392,207),
                   (392,120),(437,120),(437,237),(270,237)],np.int32)
    cv2.polylines(mask,[poly],True,1,2)
    cost=cost_surface(mask,(320,139),(413,139))
    assert cost is not None and cost.distance>680
    assert cost.gain((0.,36.))>24
    assert cost.gain((0.,-36.)) < -24
    assert cost.gain((92.,0.))==0.
    assert cost.gain((368.,0.))==0.
    assert not cost_surface(np.zeros_like(mask),(320,139),(413,139))


def test_offscreen_target_uses_two_verified_masks_to_measure_a_corridor(tmp_path):
    a=np.zeros((284,640),np.uint8)
    cv2.rectangle(a,(87,112),(488,174),1,2)
    cv2.circle(a,(241,141),15,1,2)
    cv2.circle(a,(385,126),10,1,2)
    b=np.roll(a,-20,axis=1)
    current=np.roll(a,60,axis=1)
    mem=Survey(tmp_path)
    mem.observe("MapA:1",a,(640,0))
    mem.observe("MapA:1",b,(560,0))
    assert mem.observe("MapA:1",current,None)==(880,0)
    assert 865<mem.cost.distance<975
    assert mem.cost.gain((28.,0.))>0
    assert mem.observe("MapA:2",current,None) is None
    assert mem.cost is None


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


def test_travel_cost_waypoint_bypasses_u_barrier_within_short_range():
    import math
    from play_runtime.vision_survey import cost_surface

    mask = np.zeros((284, 640), np.uint8)
    poly = np.array([(270, 123), (335, 123), (335, 207), (392, 207),
                     (392, 120), (437, 120), (437, 237), (270, 237)], np.int32)
    cv2.polylines(mask, [poly], True, 1, 2)
    cost = cost_surface(mask, (320, 139), (413, 139))
    wp = cost.waypoint((372, 0))
    assert wp is not None
    assert cost.distance > 680
    assert wp[1] > 40 and abs(wp[0]) < wp[1]
    assert math.hypot(*wp) <= 161.


def test_survey_retires_reached_or_stalled_fake_goal_and_persists_switch(tmp_path):
    world = np.zeros((420, 720), np.uint8)
    cv2.rectangle(world, (240, 100), (480, 260), 1, 2)
    rng = np.random.default_rng(77)
    for x, y in rng.integers((255, 115), (445, 235), (28, 2)):
        cv2.line(world, (int(x), int(y)), (int(x + 18), int(y + 6)), 1, 1)

    def view(sx, sy):
        return world[sy:sy + 338, sx:sx + 640].copy()

    fake_pt = (140, 0)
    open_pt = (440, 200)
    m = Survey(tmp_path)
    m.observe("MapCaldera:1", view(0, 0), fake_pt, (fake_pt, open_pt))
    m.observe("MapCaldera:1", view(10, 0), (100, 0), ((100, 0), (400, 200)))
    assert m.pair_id == 0
    m.observe("MapCaldera:1", view(20, 0), (60, 0), ((60, 0), (360, 200)))
    switched = m.observe("MapCaldera:1", view(22, 0), (52, 0), ((52, 0), (352, 200)))
    assert switched == (352, 200)
    assert len(m.retired_goals) == 1

    restored = Survey(tmp_path)
    assert restored.observe("MapCaldera:1", view(22, 0), (52, 0), ((52, 0), (352, 200))) == (352, 200)
    assert len(restored.retired_goals) == 1

    m2 = Survey(tmp_path / "safe_distant")
    m2.observe("MapCaldera:2", view(0, 0), (360, 0), ((360, 0), (440, 200)))
    m2.observe("MapCaldera:2", view(10, 0), (320, 0), ((320, 0), (400, 200)))
    for _ in range(22):
        assert m2.observe("MapCaldera:2", view(10, 0), (320, 0), ((320, 0), (400, 200))) == (320, 0)
    assert not m2.retired_goals

    m3 = Survey(tmp_path / "stationary_close")
    assert m3.observe("MapCaldera:3", view(22, 0), (52, 0), ((52, 0), (352, 200))) == (52, 0)
    assert m3.goal is None
    assert m3.observe("MapCaldera:3", view(22, 0), (52, 0), ((52, 0), (352, 200))) == (352, 200)
    assert m3.observe("MapCaldera:3", view(22, 0), (52, 0), ((52, 0), (352, 200))) == (352, 200)

    m4 = Survey(tmp_path / "radius_and_sole")
    m4.observe("MapCaldera:4", view(0, 0), (140, 0), ((140, 0), (225, 0)))
    m4.observe("MapCaldera:4", view(10, 0), (100, 0), ((100, 0), (185, 0)))
    m4.observe("MapCaldera:4", view(20, 0), (60, 0), ((60, 0), (145, 0)))
    assert m4.observe("MapCaldera:4", view(22, 0), (52, 0), ((52, 0), (137, 0))) == (137, 0)
    assert len(m4.retired_goals) == 1
    assert m4.observe("MapCaldera:4", view(28, 0), (113, 0), ((113, 0),)) == (113, 0)
    assert m4.observe("MapCaldera:4", view(42, 0), (57, 0), ((57, 0),)) == (57, 0)
    assert m4.observe("MapCaldera:4", view(42, 0), (57, 0), ((57, 0),)) == (57, 0)
    assert len(m4.retired_goals) == 1


def test_survey_retires_chained_close_goal_when_goal_is_none_and_handles_open_coastline_without_wall_leak(tmp_path):
    world = np.zeros((420, 720), np.uint8)
    cv2.rectangle(world, (240, 100), (480, 260), 1, 2)
    rng = np.random.default_rng(77)
    for x, y in rng.integers((255, 115), (445, 235), (28, 2)):
        cv2.line(world, (int(x), int(y)), (int(x + 18), int(y + 6)), 1, 1)

    def view(sx, sy):
        return world[sy:sy + 338, sx:sx + 640].copy()

    m = Survey(tmp_path / "chain")
    m.observe("MapCaldera:10", view(0, 0), (140, 0), ((140, 0), (140, 72), (440, 200)))
    m.observe("MapCaldera:10", view(10, 0), (100, 0), ((100, 0), (100, 72), (400, 200)))
    m.observe("MapCaldera:10", view(20, 0), (60, 0), ((60, 0), (60, 72), (360, 200)))
    first_switch = m.observe("MapCaldera:10", view(22, 0), (52, 0), ((52, 0), (52, 72), (352, 200)))
    assert first_switch == (52, 72)
    assert m.pair_id is not None and m.goal is None

    assert m.observe("MapCaldera:10", view(22, 0), (52, 72), ((52, 72), (352, 200))) == (52, 72)
    assert m.pair_id is not None and m.goal is None
    second_switch = m.observe("MapCaldera:10", view(22, 0), (52, 72), ((52, 72), (352, 200)))
    assert second_switch == (352, 200)
    assert len(m.retired_goals) == 2
    assert m.observe("MapCaldera:10", view(22, 0), (52, 72), ((52, 72), (352, 200))) == (352, 200)

    open_coast = np.zeros((338, 640), np.uint8)
    open_coast[160:170, 336] = 1
    m_open = Survey(tmp_path / "open_coast")
    assert m_open.observe("MapCaldera:11", open_coast, (-80, 0), ((-80, 0), (260, 140))) == (-80, 0)
    assert m_open.cost is None
    assert m_open.observe("MapCaldera:11", open_coast, (-40, 0), ((-40, 0), (260, 140))) == (260, 140)

    walled = np.zeros((338, 640), np.uint8)
    cv2.line(walled, (328, 120), (328, 210), 1, 2)
    m_wall = Survey(tmp_path / "behind_wall")
    assert m_wall.observe("MapCaldera:12", walled, (60, 0), ((60, 0), (260, 140))) == (60, 0)
    assert m_wall.cost is None
    assert m_wall.observe("MapCaldera:12", walled, (60, 0), ((60, 0), (260, 140))) == (60, 0)
    assert m_wall.observe("MapCaldera:12", walled, (60, 0), ((60, 0), (260, 140))) == (60, 0)
    assert not m_wall.retired_goals


def test_travel_cost_waypoint_preserves_steering_magnitude_around_narrow_wall_corner():
    import math
    from play_runtime.vision_survey import TravelCost, cost_surface

    dist = np.full((80, 120), 1.e4, np.float32)
    for x in range(10, 63):
        dist[40, x] = (62 - x) * 4. + 180.
    for x in range(62, 108):
        dist[39, x] = (107 - x) * 4.
    dist[39, 61] = 1.e4

    far_cost = TravelCost(dist, 60, 40)
    wp_far = far_cost.waypoint()
    assert wp_far is not None
    assert wp_far[0] > 0 and wp_far[1] < 0
    assert math.hypot(*wp_far) >= 150.
    assert math.hypot(*wp_far) <= 161.

    dist_near = np.full((80, 120), 1.e4, np.float32)
    for x in range(58, 63):
        dist_near[40, x] = (62 - x) * 4. + 76.
    for x in range(62, 82):
        dist_near[39, x] = (81 - x) * 4.
    dist_near[39, 61] = 1.e4

    near_cost = TravelCost(dist_near, 60, 40)
    wp_near = near_cost.waypoint()
    assert wp_near is not None
    assert 72. <= math.hypot(*wp_near) <= 88.

    dist_close = np.full((40, 40), 1.e4, np.float32)
    for x in range(10, 30):
        dist_close[20, x] = (29 - x) * 4.
    for px_rem in (28, 20, 12, 4):
        wp_c = TravelCost(dist_close, 29 - px_rem // 4, 20).waypoint()
        assert wp_c == (px_rem, 0)

    mask_u = np.zeros((338, 640), np.uint8)
    cv2.rectangle(mask_u, (280, 90), (365, 220), 1, 2)
    mask_u[110:163, 320] = 1
    cs_u = cost_surface(mask_u, (318, 160), (326, 150))
    assert cs_u is not None
    wp_u = cs_u.waypoint()
    assert wp_u is not None
    assert wp_u[1] > 0
    assert math.hypot(*wp_u) >= 60.


def test_cost_surface_connects_open_mouthed_canyon_without_exterior_leak_or_wall_wrap():
    from pathlib import Path
    from play_runtime.vision_survey import cost_surface, wall_observation

    canyon = np.zeros((338, 640), np.uint8)
    cv2.line(canyon, (220, 200), (500, 95), 1, 2)
    cv2.line(canyon, (232, 224), (512, 119), 1, 2)
    canyon[130:142, 385:399] = 0

    cs = cost_surface(canyon, (320, 174), (490, 112))
    assert cs is not None
    wp = cs.waypoint()
    assert wp is not None and wp[0] > 0 and wp[1] < 0

    assert cost_surface(canyon, (320, 174), (380, 95)) is None

    split = canyon.copy()
    cv2.line(split, (360, 145), (372, 175), 1, 2)
    assert cost_surface(split, (320, 174), (490, 112)) is None

    for width in (14, 20, 26, 34):
        corridor = np.zeros((338, 640), np.uint8)
        cv2.line(corridor, (220, 150), (460, 150), 1, 2)
        cv2.line(corridor, (220, 150 + width), (460, 150 + width), 1, 2)
        cs_w = cost_surface(corridor, (250, 150 + width // 2), (430, 150 + width // 2))
        assert cs_w is not None
        wp_w = cs_w.waypoint()
        assert wp_w is not None and wp_w[0] > 0
        assert cost_surface(corridor, (250, 150 + width // 2), (340, 120)) is None
        split_w = corridor.copy()
        cv2.line(split_w, (340, 150), (340, 150 + width), 1, 2)
        assert cost_surface(split_w, (250, 150 + width // 2), (430, 150 + width // 2)) is None

    watch = Path(r"C:\Users\NX3GAMES\AppData\Local\Temp\poe2-v478-watch")
    for fname, off in (("v478_w0.jpg", (720, -197)), ("v478_w1.jpg", (891, -285))):
        p = watch / fname
        if p.exists():
            lines = wall_observation(cv2.imread(str(p)))
            target = (round(320 + off[0] / 4), round(164 + off[1] / 4))
            real_cs = cost_surface(lines, (320, 164), target)
            assert real_cs is not None
            real_wp = real_cs.waypoint()
            assert real_wp is not None and real_wp[0] > 0 and real_wp[1] < 0
            if fname == "v478_w1.jpg":
                g = real_cs.dist
                cx, cy = real_cs.x, real_cs.y
                gx0, gy0 = 320 - cx, 164 - cy
                seen = {(cx, cy)}
                for _ in range(500):
                    best = min(
                        ((g[cy + dy, cx + dx], cx + dx, cy + dy)
                         for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                         if (dx or dy) and 0 <= cy + dy < g.shape[0] and 0 <= cx + dx < g.shape[1]
                         and (cx + dx, cy + dy) not in seen),
                        default=(g[cy, cx], cx, cy),
                    )
                    if best[0] >= g[cy, cx]:
                        break
                    cx, cy = best[1], best[2]
                    seen.add((cx, cy))
                    if 440 <= cx + gx0 <= 449:
                        assert cy + gy0 <= 135
                    elif 450 <= cx + gx0 <= 480:
                        assert cy + gy0 <= 134


def test_cost_surface_blocks_disconnected_u_peninsulas_and_seals_1px_diagonal_crack():
    from play_runtime.vision_survey import cost_surface

    p8 = np.zeros((338, 640), np.uint8)
    cv2.line(p8, (260, 140), (306, 140), 1, 2)
    cv2.line(p8, (306, 140), (306, 188), 1, 2)
    cv2.line(p8, (260, 188), (306, 188), 1, 2)
    cv2.line(p8, (314, 140), (360, 140), 1, 2)
    cv2.line(p8, (314, 140), (314, 188), 1, 2)
    cv2.line(p8, (314, 188), (360, 188), 1, 2)
    assert cost_surface(p8, (298, 164), (322, 164)) is None
    assert cost_surface(p8, (275, 164), (345, 164)) is None

    p8_20 = np.zeros((338, 640), np.uint8)
    cv2.line(p8_20, (220, 154), (306, 154), 1, 2)
    cv2.line(p8_20, (306, 154), (306, 174), 1, 2)
    cv2.line(p8_20, (220, 174), (306, 174), 1, 2)
    cv2.line(p8_20, (314, 154), (400, 154), 1, 2)
    cv2.line(p8_20, (314, 154), (314, 174), 1, 2)
    cv2.line(p8_20, (314, 174), (400, 174), 1, 2)
    assert cost_surface(p8_20, (240, 164), (380, 164)) is None

    lwall = np.zeros((338, 640), np.uint8)
    cv2.line(lwall, (300, 120), (300, 150), 1, 2)
    cv2.line(lwall, (300, 150), (330, 150), 1, 2)
    assert cost_surface(lwall, (315, 135), (340, 135)) is None

    adv = np.zeros((338, 640), np.uint8)
    cv2.line(adv, (270, 100), (346, 100), 1, 2)
    cv2.line(adv, (270, 250), (346, 250), 1, 2)
    cv2.line(adv, (270, 120), (296, 120), 1, 2)
    cv2.line(adv, (270, 120), (270, 230), 1, 2)
    cv2.line(adv, (296, 120), (296, 230), 1, 2)
    cv2.line(adv, (320, 120), (320, 230), 1, 2)
    cv2.line(adv, (346, 120), (346, 230), 1, 2)
    cv2.line(adv, (320, 230), (346, 230), 1, 2)
    assert cost_surface(adv, (283, 175), (333, 175)) is None

    m = cv2.getRotationMatrix2D((308, 175), 45, 1.0)
    rot = (cv2.warpAffine(adv, m, (640, 338)) > 0).astype(np.uint8)
    o_r = tuple(map(int, m @ np.array([283, 175, 1])))
    t_r = tuple(map(int, m @ np.array([333, 175, 1])))
    assert cost_surface(rot, o_r, t_r) is None

    bay = np.zeros((338, 640), np.uint8)
    cv2.line(bay, (260, 100), (500, 100), 1, 2)
    cv2.line(bay, (260, 100), (260, 180), 1, 2)
    cv2.line(bay, (500, 100), (500, 180), 1, 2)
    cv2.line(bay, (260, 180), (500, 180), 1, 2)
    cv2.line(bay, (260, 138), (454, 138), 1, 2)
    cv2.line(bay, (458, 134), (500, 134), 1, 2)
    bay[136, 453:456] = 1
    bay[135, 455:458] = 0
    bay[134, 457] = 1
    cv2.line(bay, (400, 138), (400, 180), 1, 2)
    assert cost_surface(bay, (320, 155), (480, 155)) is None


def test_cost_surface_blocks_adjacent_same_direction_peninsulas_and_connects_t_junction_and_wide_corridor():
    from play_runtime.vision_survey import cost_surface

    g1 = np.zeros((320, 480), np.uint8)
    for seg in ((200, 120, 214, 120), (200, 120, 200, 230), (214, 120, 214, 222),
                (226, 120, 240, 120), (226, 120, 226, 222), (240, 120, 240, 230)):
        cv2.line(g1, seg[:2], seg[2:], 1, 1)
    assert cost_surface(g1, (207, 160), (233, 160)) is None

    g2 = np.zeros((320, 480), np.uint8)
    for seg in ((200, 120, 214, 120), (200, 120, 200, 230), (214, 120, 214, 230),
                (226, 120, 240, 120), (226, 120, 226, 230), (240, 120, 240, 230)):
        cv2.line(g2, seg[:2], seg[2:], 1, 1)
    assert cost_surface(g2, (207, 160), (233, 160)) is None

    m = cv2.getRotationMatrix2D((220, 175), 35, 1.0)
    rot_g1 = (cv2.warpAffine(g1, m, (480, 320)) > 0).astype(np.uint8)
    o_g = tuple(map(int, m @ np.array([207, 160, 1])))
    t_g = tuple(map(int, m @ np.array([233, 160, 1])))
    assert cost_surface(rot_g1, o_g, t_g) is None

    same_rm = np.zeros((320, 480), np.uint8)
    for seg in ((200, 120, 236, 120), (200, 120, 200, 230), (236, 120, 236, 230)):
        cv2.line(same_rm, seg[:2], seg[2:], 1, 1)
    assert cost_surface(same_rm, (215, 160), (225, 160)) is not None

    tj = np.zeros((320, 480), np.uint8)
    for seg in ((150, 100, 450, 100), (450, 100, 450, 240), (150, 240, 450, 240), (200, 109, 200, 240)):
        cv2.line(tj, seg[:2], seg[2:], 1, 1)
    tc_tj = cost_surface(tj, (250, 170), (400, 170))
    assert tc_tj is not None and abs(float(tc_tj.distance) - 600.0) <= 1.0

    w42 = np.zeros((320, 480), np.uint8)
    for seg in ((100, 140, 220, 140), (100, 140, 100, 260), (100, 260, 220, 260),
                (220, 140, 220, 180), (262, 140, 262, 180),
                (220, 222, 220, 260), (262, 222, 262, 260),
                (262, 140, 380, 140), (380, 140, 380, 260), (262, 260, 380, 260)):
        cv2.line(w42, seg[:2], seg[2:], 1, 1)
    assert cost_surface(w42, (150, 200), (330, 200)) is not None

    roi_edge = np.zeros((320, 480), np.uint8)
    for seg in ((40, 0, 80, 0), (40, 0, 40, 50), (80, 0, 80, 50)):
        cv2.line(roi_edge, seg[:2], seg[2:], 1, 1)
    assert cost_surface(roi_edge, (50, 25), (70, 25)) is not None

    r12 = np.zeros((320, 480), np.uint8)
    for seg in ((150, 140, 200, 140), (150, 140, 150, 170), (150, 170, 200, 170),
                (220, 110, 270, 110), (270, 110, 270, 140), (220, 140, 270, 140)):
        cv2.line(r12, seg[:2], seg[2:], 1, 1)
    assert cost_surface(r12, (175, 155), (245, 125)) is None

    g_split = np.zeros((320, 480), np.uint8)
    for seg in ((200, 120, 204, 120), (210, 120, 214, 120), (200, 120, 200, 230), (214, 120, 214, 222),
                (226, 120, 230, 120), (236, 120, 240, 120), (226, 120, 226, 222), (240, 120, 240, 230)):
        cv2.line(g_split, seg[:2], seg[2:], 1, 1)
    assert cost_surface(g_split, (207, 160), (233, 160)) is None

    for gap in (8, 10, 20, 42):
        indoor = np.zeros((320, 480), np.uint8)
        for seg in ((100, 100, 300, 100), (300, 100, 300, 220),
                    (100, 220, 300, 220), (100, 100, 100, 220), (200, 100 + gap, 200, 220)):
            cv2.line(indoor, seg[:2], seg[2:], 1, 1)
        assert cost_surface(indoor, (150, 160), (250, 160)) is not None
