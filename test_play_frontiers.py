import numpy as np

from play_runtime import poe2_local_reflex_bot as bot
from play_runtime.poe2_quest_goal_matcher import build_goal_profile,classify_label_target


def test_marsh_quest_keeps_verified_exit_despite_ocr_noise():
    marsh=build_goal_profile("모래에 휩쓸린 습지","비말역 킵3")
    assert "지구라트" in marsh["goalSummary"]
    assert classify_label_target("지구라트 야영지",marsh)=="goal"
    assert classify_label_target("거점",marsh)=="avoid"
    assert classify_label_target("체크포인트",marsh)=="avoid"


def test_follow_the_nearby_opening_and_keep_it_across_camera_shifts():
    v=bot.ReflexVision()
    try:
        center=(480,271)
        assert v.track_frontier([(660,370),(436,206)],center,576,1) is None
        assert v.track_frontier([(662,371),(439,207)],center,576,1.2)==(439,207)
        v.shift_frontiers(51,17)
        assert v.track_frontier([(490,224),(445,197)],center,576,1.4)==(490,224)
        v.skipped_frontier=(300,330)
        v.shift_frontiers(2,3)
        assert v.skipped_frontier==(302,333)
    finally:
        v.close()


def test_bfs_guides_the_player_round_a_wall_blocking_the_straight_line():
    mask=np.zeros((260,400),np.uint8)
    mask[100:,211:216]=255
    nav=dict(originImg=(480,271),frontierImg=(557,271),mapScale=.125,
             renderInfo=dict(wallMaskRoi=mask,roiRect=(280,141,680,401)))
    route=bot.frontier_route(nav)
    assert route and route[0]==nav["originImg"]
    assert route[1][1] < 271
    assert bot._clear_segment(route[0],route[1],mask,(280,141))
    assert np.linalg.norm(np.array(route[1])-np.array(route[0])) <= 24
    mask[:,211:216]=255
    assert not bot.frontier_route(nav)


def test_fog_step_probes_a_projected_cell_and_checks_full_world_hazards():
    from types import SimpleNamespace
    v=bot.ReflexVision()
    try:
        mask=np.zeros((576,960),np.uint8)
        grid=mask.copy()
        grid[:,525:]=1
        nav=dict(originImg=(480,271),frontierImg=(670,271),mapScale=.125,goalKind="corridor",
                 moveImg=None,renderInfo=dict(usedTabRidge=True,wallGrid=grid,movementGrid=grid,
                 wallMaskRoi=mask,roiRect=(0,0,960,576)))
        zones=SimpleNamespace(forbidden=mask.copy(),transit_blocked=mask.copy())
        a=SimpleNamespace(hsv=np.full((576,960,3),130,np.uint8),navigation=nav,zones=zones,
                          hazards=[],patterns=[],boxes=[])
        point=v.detour(a,1,heading=2)
        assert point and point[0]>590
        a.zones.transit_blocked[:,518:]=255
        point=v.detour(a,2,heading=2)
        assert point is None or point[0]<518
    finally:
        v.close()

def test_retreat_skill_targets_real_enemy_opposite_clear_landing(monkeypatch):
    from types import SimpleNamespace
    mask=np.zeros((576,960),np.uint8)
    group=[(415,271),(423,251),(436,287),(427,302),(417,230)]
    boxes=[dict(x=x-20,y=y-30,w=40,h=60,kind="hp_bar",aimX=x,aimY=y,confirmed=True) for x,y in group]
    nav=dict(originImg=(480,271),fogTargets=[(621,292)],
             renderInfo=dict(wallMaskRoi=mask.copy(),roiRect=(0,0,960,576)))
    zones=SimpleNamespace(forbidden=mask.copy(),transit_blocked=mask.copy())
    a=SimpleNamespace(hsv=np.full((576,960,3),130,np.uint8),navigation=nav,zones=zones,
                        hazards=[],patterns=[],boxes=boxes)
    skills=SimpleNamespace(ready={"T"},slots={"T":"Escape_Shot"},role=lambda k:"retreat",until={})
    monkeypatch.setattr(bot,"sample_aim_point_in_box",lambda b:(b["aimX"],b["aimY"]))
    box,aim,key,landing=bot.pack_retreat(a,group,skills,10)
    assert key=="T" and box in boxes and aim in group and landing[0]>565
    skills.until["Escape_Shot"]=11
    assert not bot.pack_retreat(a,group,skills,10)
    a.zones.transit_blocked[:,500:]=255
    assert not bot.pack_retreat(a,group,skills,12)
    a.zones.transit_blocked.fill(0)
    for b in boxes:
        b["confirmed"]=False
    assert not bot.pack_retreat(a,group,skills,12)


def test_loot_waits_for_boss_even_if_no_local_bar_is_detected(tmp_path,monkeypatch):
    from play_runtime import computer
    from threading import Event
    client=computer.GameComputer(tmp_path,Event())
    monkeypatch.setattr(computer,"read",lambda p:{"mode":"MOVE"})
    monkeypatch.setattr(bot,"is_active_ingame_hud_bgr",lambda f:True)
    monkeypatch.setattr(bot,"detect_any_ui_panel_open_bgr",lambda f:False)
    monkeypatch.setattr(bot,"detect_top_boss_bar_bgr",lambda f:True)
    monkeypatch.setattr(bot,"detect_monsters_with_boxes_bgr",lambda f:([],[]))
    assert not client.safe_field(np.zeros((576,960,3),np.uint8))

def test_checkpoint_mask_keeps_a_route_open_when_label_padding_ends_exactly_on_player():
    frame=np.zeros((576,960,3),np.uint8)
    label=dict(x=451,y=234,w=50,h=12,cx=476,cy=240,label="체크포인트")
    zones=bot.build_interaction_zones_bgr(frame,avoid_boxes=[label])
    assert zones.forbidden[240,476] and zones.forbidden[271,480]
    assert not zones.transit_blocked[271,480]
    assert bot._clear_segment((480,271),(371,265),zones.transit_blocked)
    assert not bot._clear_segment((480,271),(476,199),zones.transit_blocked)


def test_stalled_route_preserves_click_exclusion_even_at_padding_boundary():
    for dy in range(-4,5):
        b=dict(x=451,y=234+dy,w=50,h=12,cx=476,cy=240+dy,label="체크포인트")
        blocked=bot.apply_waypoint_ignore_mask(None,[b],576,960,origin=(480,271))
        assert not blocked[271,480]
        assert blocked[240+dy,476]
        assert bot._clear_segment((480,271),(371,271),blocked)

def test_checkpoint_side_step_keeps_marker_and_pad_outside_click_path():
    from types import SimpleNamespace
    v=bot.ReflexVision()
    try:
        v.confirmed=True
        v.stuck_count=6
        origin=(480,271)
        mask=np.zeros((576,960),np.uint8)
        nav=dict(originImg=origin,frontierImg=(618,151),mapScale=.125,moveImg=None,goalKind="corridor",
                 renderInfo=dict(roiRect=(0,0,960,576),usedTabRidge=True,wallGrid=mask,
                                 movementGrid=mask,wallMaskRoi=mask))
        marker=mask.copy()
        marker[204:357,402:556]=255
        transit=marker.copy()
        transit[266:272,:481]=0
        transit[271,480]=0
        zones=SimpleNamespace(forbidden=marker,waypoint_mask=marker,transit_blocked=transit)
        analysis=SimpleNamespace(hsv=np.full((576,960,3),115,np.uint8),zones=zones,
                                 navigation=nav,hazards=[],patterns=[],boxes=[])
        point=v.explore_point(analysis,20)
        assert point and point[0]<399 and not marker[point[1],point[0]]
        assert bot.safe_move_point(analysis,point)
        transit[:,412]=255
        assert not v.explore_point(analysis,21)
    finally:
        v.close()

def test_nearby_fog_in_front_of_trees_does_not_disappear_before_crossing_it():
    import cv2
    frame=np.full((576,960,3),90,np.uint8)
    x0,x1,y0,y1=bot._map_bounds(960,576)
    walls=np.zeros((y1-y0,x1-x0),np.uint8)
    fog=walls.copy()
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
    for x,y in ((473,242),(480,269),(599,296)):
        cv2.ellipse(fog,(x-x0,y-y0),(19,4),0,0,360,255,1)
    hsv[y0:y1,x0:x1][fog>0]=(102,125,165)
    frame=cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR)
    nav=bot.choose_bfs_frontier_direction_from_map_bgr(frame,0,{},1,return_debug=True,
            prepared_walls=walls,prepared_fog=fog,hsv=hsv)[4]
    assert (473,242) in nav["fogTargets"]
    assert (480,269) not in nav["fogTargets"]
    assert (599,296) in nav["fogTargets"]

def test_revive_matches_the_checkpoint_text_with_and_without_spectate(monkeypatch):
    import cv2
    from play_runtime import poe2_checkpoint as cp
    monkeypatch.setattr(cp.bot,"estimate_hp_mp_ratio_bgr",lambda a:(0.,.8))
    monkeypatch.setattr(cp,"_life_lines",lambda crop: lines)
    for cx in (477,551):
        lines=["생명력 0/911"]
        im=np.zeros((576,960,3),np.uint8)
        im[390:399,451:502,2]=225
        template=cp._button()
        im[419:441,cx-83:cx+83]=cv2.cvtColor(template,cv2.COLOR_GRAY2BGR)
        assert cp.revive_point(im)==(cx,430)
        im[419:441]=0
        assert cp.revive_point(im) is None
        im[419:441,cx-83:cx+83]=cv2.cvtColor(template,cv2.COLOR_GRAY2BGR)
        for lines in ([], ["생명력 1/911"]):
            assert cp.revive_point(im) is None
        lines=["생명력 0/911"]
        im[390:399]=0
        assert cp.revive_point(im) is None

def test_checkpoint_label_protects_the_click_even_when_the_ground_glow_is_faint():
    import cv2
    a=np.full((576,960,3),64,np.uint8)
    label=bot._label_features()["checkpoint"]
    h,w=label.shape
    a[119:119+h,504:504+w]=cv2.cvtColor(label,cv2.COLOR_GRAY2BGR)
    assert bot.build_interaction_zones_bgr(a).forbidden[204,529]
    assert bot.build_interaction_zones_bgr(a).forbidden[125,529]
    assert not bot.build_interaction_zones_bgr(a).forbidden[271,370]


def test_checkpoint_map_recovery_never_closes_passive_tree_or_an_unmarked_window(monkeypatch):
    from play_runtime import panels,poe2_quest_goal_matcher as goals
    from unittest.mock import Mock
    reader=Mock()
    monkeypatch.setattr(goals,"PersistentWinRtOcr",lambda lang:reader)
    image=np.zeros((576,960,3),np.uint8)
    reader.recognize_bgr.return_value=[{"text":"체크포인트"}]
    assert not panels.checkpoint_map(image)
    monkeypatch.setattr(panels,"close_point",lambda *args:True)
    assert panels.checkpoint_map(image)
    reader.recognize_bgr.return_value=[{"text":"패시브 스킬"}]
    assert not panels.checkpoint_map(image)


def test_checkpoint_close_only_allowed_on_a_fresh_confirmation(tmp_path,monkeypatch):
    from play_runtime import computer
    from threading import Event
    from unittest.mock import Mock
    app=computer.GameComputer(tmp_path,Event())
    a=np.zeros((576,960,3),np.uint8)
    app.ready=lambda:True
    app.capture=lambda:({},a)
    monkeypatch.setattr(bot,"game_window_matches",lambda s:True)
    monkeypatch.setattr(bot,"smooth_click",lambda fn,x,y,**args:fn("click",{"x":x,"y":y}))
    monkeypatch.setattr(bot,"call_worker",Mock(return_value={"ok":True}))
    monkeypatch.setattr(computer,"checkpoint_map",Mock(side_effect=[True,False]))
    assert not app.close_checkpoint()
    bot.call_worker.assert_not_called()
    monkeypatch.setattr(computer,"checkpoint_map",lambda f:True)
    assert app.close_checkpoint()
    assert bot.call_worker.call_count==1

def test_partial_enemy_bar_crossed_by_highlight_must_have_a_clear_red_core():
    def make_scene(clear_bar,upper):
        a=np.full((576,960,3),105,np.uint8)
        if upper:a[31:40,400:550]=(12,14,124)
        a[231:258,456:459]=(14,14,157)
        if clear_bar:
            a[246:250,438:468]=19
            a[247:249,438:462]=(29,31,126)
        return a
    assert not bot.detect_monsters_bgr(make_scene(False,True))
    assert not bot.detect_monsters_bgr(make_scene(True,False))
    assert len(bot.detect_monsters_bgr(make_scene(True,True)))==1


def test_dim_poison_near_player_requires_combat_and_sufficient_coverage():
    import cv2
    from play_runtime.poe2_boss_patterns import detect_attack_cues,predict_attacks
    hsv=np.full((576,960,3),(30,55,35),np.uint8)
    cv2.ellipse(hsv,(463,265),(67,42),0,0,360,(36,141,58),-1)
    cv2.ellipse(hsv,(425,265),(11,14),0,0,360,(36,155,92),-1)
    assert not detect_attack_cues(hsv)
    hsv[30:39,401:568]=(1,191,122)
    cues=detect_attack_cues(hsv)
    assert any(q.kind=="poison" for q in cues)
    assert predict_attacks(cues,[],.2,960,576).kind=="poison"
    hsv[170:370,365:601]=(70,63,50)
    assert not detect_attack_cues(hsv)


def test_clear_retreat_keeps_original_map_projection():
    from types import SimpleNamespace
    mask=np.zeros((576,960),np.uint8)
    nav=dict(originImg=(480,271),mapScale=.125,fogTargets=[(624,230)],
             renderInfo=dict(wallMaskRoi=mask,roiRect=(0,0,960,576)))
    zones=SimpleNamespace(forbidden=mask.copy(),transit_blocked=mask.copy())
    a=SimpleNamespace(hsv=np.full((576,960,3),115,np.uint8),zones=zones,
                      navigation=nav,hazards=[],patterns=[],boxes=[])
    assert bot.clear_retreat(a,(580,271))
    assert nav.get("mapScale")==.125

def test_dark_arena_can_escape_poison_with_projected_route_but_not_through_walls():
    from types import SimpleNamespace
    from play_runtime.poe2_boss_patterns import AttackPattern
    mask=np.zeros((576,960),np.uint8)
    hsv=np.full((576,960,3),(20,40,32),np.uint8)
    grid=np.ones_like(mask)
    grid[241:301,453:508]=0
    nav=dict(originImg=(480,271),mapScale=.125,renderInfo=dict(
        wallMaskRoi=mask,wallGrid=grid,roiRect=(0,0,960,576)))
    zones=SimpleNamespace(forbidden=mask.copy(),transit_blocked=mask.copy())
    gas=AttackPattern("poison",np.int32([[435,224],[499,224],[499,324],[435,324]]),(467,274),64,eta=0.)
    a=SimpleNamespace(hsv=hsv,zones=zones,navigation=nav,hazards=[],patterns=[gas],boxes=[],danger=gas)
    p=bot.choose_boss_escape(a)
    assert p and bot.safe_move_point(a,p)
    zones.transit_blocked[:]=255
    assert not bot.choose_boss_escape(a)
    zones.transit_blocked.fill(0)
    hsv[:,:,2]=10
    assert not bot.choose_boss_escape(a)

def test_marsh_gate_does_not_send_the_player_back_to_the_visible_checkpoint():
    from types import SimpleNamespace
    v=bot.ReflexVision()
    mask=np.zeros((576,960),np.uint8)
    info=dict(usedTabRidge=True,wallGrid=mask.copy(),movementGrid=mask.copy(),wallMaskRoi=mask.copy(),roiRect=(0,0,960,576))
    nav=dict(originImg=(480,271),frontierImg=(550,401),moveImg=(546,410),goalKind="corridor",zone="모래에 휩쓸린 습지",renderInfo=info)
    z=SimpleNamespace(forbidden=mask.copy(),transit_blocked=mask.copy(),waypoint_mask=mask.copy(),forest_checkpoint=(529,125))
    z.forbidden[98:248,457:607]=255
    a=SimpleNamespace(hsv=np.full((576,960,3),53,np.uint8),navigation=nav,zones=z,hazards=[],patterns=[],boxes=[])
    try:
        p=v.explore_point(a,10)
        assert p and p[0]<457 and p[1]<225 and bot.safe_move_point(a,p)
        nav["goalKind"]="label"
        assert v.explore_point(a,11)==(546,410)
        z.transit_blocked[:]=255
        assert not bot.marsh_gate_step(a,{},12)
    finally:
        v.close()


def test_marsh_gate_marker_needs_forest_glow_and_correct_zone():
    import cv2
    a=np.full((576,960,3),25,np.uint8)
    label=bot._label_features()["checkpoint"]
    h,w=label.shape
    a[119:119+h,504:504+w]=cv2.cvtColor(label,cv2.COLOR_GRAY2BGR)
    zone="모래에 휩쓸린 습지"
    assert bot.build_interaction_zones_bgr(a,zone_name=zone).forest_checkpoint is None
    a[113:386,210:377]=(18,65,41)
    a[191:223,506:551]=(156,79,10)
    assert bot.build_interaction_zones_bgr(a,zone_name=zone).forest_checkpoint
    assert not bot.build_interaction_zones_bgr(a,zone_name="다른 지역").forest_checkpoint

def test_dark_tail_with_red_tint_has_to_span_the_remaining_bar():
    frame=np.full((576,960,3),32,np.uint8)
    frame[31:40,400:548]=(11,12,126)
    frame[121:125,406:426]=(21,29,123)
    assert not bot.detect_monsters_bgr(frame)
    frame[121:125,426:430]=(14,23,36)
    assert not bot.detect_monsters_bgr(frame)
    frame[121:125,430:436]=(14,23,36)
    hits,boxes=bot.detect_monsters_with_boxes_bgr(frame)
    assert len(hits)==1 and boxes[0]["aimX"]==421
    frame[121:125,432:436]=112
    assert not bot.detect_monsters_bgr(frame)


def test_damage_escape_keeps_distance_and_skips_occupied_or_blocked_floor():
    from types import SimpleNamespace
    mask=np.zeros((576,960),np.uint8)
    walls=mask.copy()
    walls[:,540]=255
    nav=dict(originImg=(480,271),mapScale=.125,renderInfo=dict(
        wallMaskRoi=walls,wallGrid=mask.copy(),roiRect=(0,0,960,576)))
    z=SimpleNamespace(forbidden=mask.copy(),transit_blocked=mask.copy())
    enemy=dict(x=365,y=210,w=55,h=106,aimX=390,aimY=265,kind="hp_bar",misses=0)
    a=SimpleNamespace(navigation=nav,zones=z,hsv=np.full((576,960,3),48,np.uint8),boxes=[enemy],hazards=[],patterns=[])
    aim=bot.damage_escape(a)
    assert aim[0]>570 and bot.safe_move_point(a,aim)
    z.transit_blocked[:,518:]=255
    assert (other:=bot.damage_escape(a)) is None or other[0]<518
    z.transit_blocked[:]=255
    assert bot.damage_escape(a) is None
    z.transit_blocked.fill(0)
    a.hsv.fill(0)
    assert bot.damage_escape(a) is None

def test_single_close_enemy_gets_mark_and_buff_only_when_it_is_safe():
    from play_runtime.skill_bar import SkillBar
    bar=SkillBar()
    bar.slots={"RMB":"Ice_Shot","T":"Snipers_Mark","Q":"Barrage","E":"Escape_Shot"}
    bar.ready=set(bar.slots)
    assert bar.choose(1,.14,1,.89,.64,True,True)=="E"
    assert bar.choose(1,.14,1,.89,.64,True,False)=="T"
    bar.used("T",1)
    assert bar.choose(2,.14,1,.89,.64,True,False)=="RMB"
    assert bar.choose(2,.14,1,.89,.64,True,False,frozen=True)=="Q"
    assert bar.choose(2,.14,1,.55,.64,True,False)=="RMB"
    assert bar.choose(2,.14,4,.89,.64,True,False)=="RMB"
    assert bar.choose(2,.14,1,.89,.15,True,False)=="RMB"
    assert bar.choose(2,.14,1,.89,.64,False,False)=="RMB"

def test_boss_moving_out_of_hover_needs_two_strong_rows_and_a_shaded_tail():
    a=np.full((576,960,3),34,np.uint8)
    a[196:198,399:414]=(28,29,137)
    a[195:199,414:429]=(15,22,32)
    assert bot.detect_monsters_bgr(a)
    a[195:199,414:429]=(20,22,23)
    assert not bot.detect_monsters_bgr(a)
    a[195:199,414:429]=(15,22,32)
    a[196:198,399:414]=(28,29,88)
    assert not bot.detect_monsters_bgr(a)

def test_fading_poison_can_escape_only_when_fresh_low_health_and_route_clear(monkeypatch):
    import cv2
    from types import SimpleNamespace
    from play_runtime.poe2_boss_patterns import AttackPattern
    frame=np.full((576,960,3),60,np.uint8)
    mask=np.zeros((576,960),np.uint8)
    z=SimpleNamespace(forbidden=mask.copy(),waypoint_mask=mask,waypoints=[])
    gas=AttackPattern("poison",np.int32([[435,224],[499,224],[499,324],[435,324]]),(467,274),64,eta=0.)
    a=SimpleNamespace(hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV),patterns=[gas],danger=gas)
    def escape(dt=.21):
        return bot._verify_escape(a,frame,cv2.cvtColor(frame,cv2.COLOR_BGR2HSV),z,(630,357),dt)
    assert not escape()
    frame[475:550,28:96]=(0,0,145)
    assert not escape()
    frame[475:532,28:96]=60
    assert .03<bot.estimate_hp_mp_ratio_bgr(frame)[0]<.59
    assert escape()
    assert not escape(.5)
    z.forbidden[357,630]=255
    assert not escape()
    z.forbidden.fill(0)
    side=AttackPattern("circle",np.int32([[550,267],[580,267],[580,330],[550,330]]),(565,299),32)
    monkeypatch.setattr(bot,"detect_attack_cues",lambda *args:[side])
    assert not escape()
    monkeypatch.setattr(bot,"detect_attack_cues",lambda *args:[])
    gas.kind="line"
    assert not escape()

def test_nearly_empty_bar_needs_two_rows_with_a_full_shaded_tail():
    f=np.full((576,960,3),48,np.uint8)
    f[144:146,406:410]=(36,40,95)
    assert not bot.detect_monsters_bgr(f)
    f[144:146,410:435]=(15,21,35)
    hp,boxes=bot.detect_monsters_with_boxes_bgr(f)
    assert len(hp)==1 and boxes[0]["aimX"]==421 and boxes[0]["barPixels"]==4
    mask=np.zeros(f.shape[:2],np.uint8)
    mask[144:146,406:410]=255
    assert not bot.detect_monsters_with_boxes_bgr(f,mask)[0]
    for bad in (np.roll(f,-111,axis=0),np.roll(f,280,axis=0)):
        assert not bot.detect_monsters_bgr(bad)
    f[144,410:435]=50
    assert not bot.detect_monsters_bgr(f)
    f[144:146,410:435]=(6,8,23)
    assert not bot.detect_monsters_bgr(f)
    f[144:146,410:435]=(15,21,35)
    f[136:144,405:436,2]+=18
    f[146:152,405:436,2]+=18
    assert not bot.detect_monsters_bgr(f)

def test_white_shield_and_red_bar_share_the_same_target_center():
    a=np.full((576,960,3),35,np.uint8)
    a[169:173,442:451]=(28,32,124)
    assert not bot.detect_monsters_bgr(a)
    a[169:172,421:442]=(98,107,144)
    hp,boxes=bot.detect_monsters_with_boxes_bgr(a)
    assert len(hp)==1 and boxes[0]["aimX"]==436
    assert not bot.detect_monsters_bgr(np.roll(a,-139,axis=0))
    a[166:178,421:442]=(98,107,144)
    assert not bot.detect_monsters_bgr(a)
    a[166:178,421:442]=35
    a[169:172,421:442]=(210,110,150)
    assert not bot.detect_monsters_bgr(a)
    a[169:172,421:442]=(98,107,144)
    a[169:173,442:451]=35
    assert not bot.detect_monsters_bgr(a)

def test_dim_marsh_checkpoint_protects_the_pad_while_camera_moves():
    import cv2
    f=np.full((576,960,3),25,np.uint8)
    label=bot._label_features()["checkpoint"]
    h,w=label.shape
    noisy=np.clip(label+np.random.default_rng(34).normal(0,64,(h,w)),0,255).astype(np.uint8)
    f[110:110+h,504:504+w]=cv2.cvtColor(noisy,cv2.COLOR_GRAY2BGR)
    f[125:385,205:386]=(18,65,41)
    zone="모래에 휩쓸린 습지"
    assert not bot.build_interaction_zones_bgr(f,zone_name=zone).forbidden[181,496]
    f[178:189,520:539]=(156,79,10)
    f[188:203,553:567]=(142,88,40)
    z=bot.build_interaction_zones_bgr(f,zone_name=zone)
    assert z.forbidden[181,496] and z.forbidden[115,529]
    assert not z.forbidden[181,402]


def test_full_shield_needs_long_even_red_tinted_rows_above_dark_ground():
    f=np.full((576,960,3),32,np.uint8)
    f[383,535:562]=(143,146,160)
    f[384,535:562]=(89,92,137)
    f[385,535:562]=(116,119,164)
    hits,boxes=bot.detect_monsters_with_boxes_bgr(f)
    assert len(hits)==1 and abs(boxes[0]["aimX"]-548)<=1
    assert not bot.detect_monsters_bgr(np.roll(f,-350,axis=0))
    f[381:383,535:562]=144
    f[386:390,535:562]=144
    assert not bot.detect_monsters_bgr(f)
    f[:]=32
    f[383:386,535:562]=142
    assert not bot.detect_monsters_bgr(f)
    f[383:386,535:550]=(89,92,137)
    assert not bot.detect_monsters_bgr(f)


def test_explore_point_obeys_verified_backward_first_leg():
    from types import SimpleNamespace
    import cv2
    v = bot.ReflexVision()
    try:
        v.confirmed = True
        origin = (480, 271)
        walls = np.zeros((576, 960), np.uint8)
        # Small U-cup right below player that makes 2px-grid frontier_route loop NORTH first,
        # The coarse movement grid alone would incorrectly prefer a forward click.
        cv2.line(walls, (472, 278), (488, 278), 255, 2)
        cv2.line(walls, (472, 266), (472, 278), 255, 2)
        cv2.line(walls, (488, 266), (488, 278), 255, 2)
        grid = np.zeros((144, 240), np.uint8)
        nav = dict(
            originImg=origin,
            frontierImg=(405, 393),
            mapScale=0.125,
            moveImg=(460, 320),
            goalKind="corridor",
            zone="모래에 휩쓸린 습지",
            renderInfo=dict(
                roiRect=(0, 0, 960, 576),
                usedTabRidge=True,
                wallGrid=grid,
                movementGrid=grid,
                wallMaskRoi=walls,
            ),
        )
        route = bot.frontier_route(nav)
        assert route and route[1][1] < origin[1], f"expected backward north detour in route, got {route[:3]}"
        zero = np.zeros((576, 960), np.uint8)
        zones = SimpleNamespace(forbidden=zero.copy(), waypoint_mask=zero.copy(), transit_blocked=zero.copy(), forest_checkpoint=None)
        analysis = SimpleNamespace(
            hsv=np.full((576, 960, 3), 120, np.uint8),
            zones=zones,
            navigation=nav,
            hazards=[],
            patterns=[],
            boxes=[],
        )
        point = v.explore_point(analysis, 10.0)
        assert point is not None and point[1] < origin[1], f"must exit the U before turning: {point}"
    finally:
        v.close()


def test_marsh_gate_step_yields_when_all_fog_targets_are_opposite():
    from types import SimpleNamespace
    mask = np.zeros((576, 960), np.uint8)
    info = dict(usedTabRidge=True, wallGrid=mask.copy(), movementGrid=mask.copy(), wallMaskRoi=mask.copy(), roiRect=(0, 0, 960, 576))
    nav = dict(
        originImg=(480, 271),
        frontierImg=(443, 457),
        fogTargets=[(443, 457), (370, 452), (679, 399)],
        moveImg=(460, 340),
        goalKind="corridor",
        zone="모래에 휩쓸린 습지",
        renderInfo=info,
    )
    z = SimpleNamespace(forbidden=mask.copy(), transit_blocked=mask.copy(), waypoint_mask=mask.copy(), forest_checkpoint=(541, 142))
    a = SimpleNamespace(hsv=np.full((576, 960, 3), 53, np.uint8), navigation=nav, zones=z, hazards=[], patterns=[], boxes=[])
    assert bot.marsh_gate_step(a, {}, 10.0) is None

def test_marsh_without_frontier_keeps_heading_and_projects_click_to_map():
    from types import SimpleNamespace
    v=bot.ReflexVision()
    try:
        v.travel_direction=2
        walls=np.zeros((576,960),np.uint8)
        walls[:,540]=255
        nav=dict(originImg=(480,271),moveImg=(465,271),goalKind="corridor",zone="모래에 휩쓸린 습지",
                 renderInfo=dict(usedTabRidge=True,roiRect=(0,0,960,576),wallGrid=walls,wallMaskRoi=walls))
        zero=np.zeros_like(walls)
        a=SimpleNamespace(navigation=nav,hsv=np.full((576,960,3),120,np.uint8),
            zones=SimpleNamespace(forbidden=zero,waypoint_mask=zero,transit_blocked=zero),
            hazards=[],patterns=[],boxes=[])
        point=v.explore_point(a,10)
        assert point and point[0]>600
        assert bot._map_step(nav,(480,271),point)[0]<540
        walls[:,490]=255
        point=v.explore_point(a,11)
        assert not point or bot._map_step(nav,(480,271),point)[0]<490
    finally:
        v.close()

def test_marsh_repeated_area_prefers_unvisited_exit(monkeypatch):
    from types import SimpleNamespace
    v=bot.ReflexVision()
    try:
        v.travel_direction=2
        v.visited_grid[26:49,49:72]=1
        v.visited_grid[26:36,54:67]=0
        nav=dict(originImg=(480,271),moveImg=(632,271),goalKind="corridor",zone="모래에 휩쓸린 습지",
                 renderInfo=dict(usedTabRidge=True))
        a=SimpleNamespace(navigation=nav,hsv=np.zeros((576,960,3),np.uint8),zones=None,patterns=[])
        monkeypatch.setattr(v,"detour",lambda a,t,heading: (480,110) if heading==0 else (641,271))
        assert v.explore_point(a,10)==(480,110)
        nav["goalKind"]="label"
        assert v.explore_point(a,11)==(632,271)
    finally:
        v.close()

def test_tab_atlas_remembers_offscreen_walls_and_rejects_unrelated_views():
    from play_runtime.tab_atlas import TabAtlas
    rng=np.random.default_rng(412)
    world=(rng.random((100,360))<.07).astype(np.uint8)*255
    atlas=TabAtlas()
    for step in range(0,201,20):
        view=world[:,step:step+144].copy()
        view[42:59,62:83]=0
        assert atlas.observe(view,(72,50),(-20,0),step+1)
        if step==0:
            start=atlas.position
        assert atlas.position==(start[0]+step,start[1])
    assert atlas.trail[start[1],start[0]]
    assert atlas.walls[start[1]-50:start[1]+50,start[0]-72:start[0]-5].any()
    old=atlas.position
    assert not atlas.observe(np.zeros_like(view),(72,50),None,202)
    assert not atlas.observe((rng.random(view.shape)<.07).astype(np.uint8)*255,(72,50),(5,0),203)
    assert atlas.position==old
    assert atlas.observe(world[:,:144],(72,50),None,206)
    assert atlas.position==start


def test_tab_atlas_routes_back_to_an_unvisited_branch():
    import cv2
    from play_runtime.tab_atlas import TabAtlas
    from play_runtime.poe2_local_reflex_bot import _trace_grid_path
    a=TabAtlas()
    image=np.zeros((240,320),np.uint8)
    cv2.rectangle(image,(15,15),(305,220),255,2)
    cv2.line(image,(160,15),(160,170),255,3)
    assert a.observe(image,(70,70),None,1)
    x,y=a.position
    a.trail[y-54:y+150,x-54:x+89]=255
    a.plan(2,_trace_grid_path)
    assert a.path and a.path[-1][0]>x+90
    assert max(y1 for x1,y1 in a.path if abs(x1-x-90)<6)>y+97
    assert a.preview().ndim==3

def test_atlas_guidance_stays_on_route_without_clicking_checkpoint(monkeypatch):
    from types import SimpleNamespace
    v=bot.ReflexVision()
    try:
        mask=np.zeros((576,960),np.uint8)
        info=dict(usedTabRidge=True,roiRect=(0,0,960,576),wallMaskRoi=mask,wallGrid=mask)
        nav=dict(originImg=(480,288),moveImg=(450,309),goalKind="corridor",zone="모래에 휩쓸린 습지",
                 atlasPath=[(480,288),(480,284),(480,280),(480,276),(480,272)],renderInfo=info)
        zones=SimpleNamespace(forbidden=mask.copy(),waypoint_mask=mask.copy(),transit_blocked=mask.copy(),forest_checkpoint=(470,200))
        zones.forbidden[110:245,450:515]=255
        a=SimpleNamespace(navigation=nav,hsv=np.full((576,960,3),120,np.uint8),zones=zones,patterns=[],boxes=[],hazards=[])
        point=v.explore_point(a,1)
        nav["zone"]="다른 지역"
        nav.pop("atlasGuidance")
        point=v.explore_point(a,1.5)
        assert nav["atlasGuidance"] and point[1]<220 and not zones.forbidden[point[1],point[0]]
        assert bot.safe_move_point(a,point)
        assert bot._map_step(nav,(480,288),(480,188))==(480,280)
        nav["goalKind"]="label"
        assert v.explore_point(a,2)==(450,309)
    finally:
        v.close()

def test_atlas_repeat_detection_uses_net_motion_not_click_count():
    from play_runtime.tab_atlas import TabAtlas
    rng=np.random.default_rng(73)
    src=(rng.random((120,240))<.08).astype(np.uint8)*255
    a=TabAtlas()
    for i in range(18):
        x=8*(i%2)
        assert a.observe(src[:,x:x+150],(75,60),None,i)
    assert a.revisiting
    assert a.observe(src[:,56:206],(75,60),(-48,0),18)
    assert not a.revisiting

def test_atlas_portal_creates_separate_map_and_relocates_on_return():
    rng=np.random.default_rng(66)
    a,b=[(rng.random((144,220))<.05).astype(np.uint8)*255 for _ in range(2)]
    v=bot.ReflexVision()
    try:
        assert v.map_frame(a,(110,72),None,1,None)
        first=v.atlas
        assert not v.map_frame(b,(110,72),None,3,None)
        assert v.map_frame(b,(110,72),None,7,None)
        assert first is not v.atlas
        assert v.map_frame(a,(110,72),None,10,None)
        assert v.atlas is first and first.frames==2
    finally:
        v.close()

def test_atlas_learns_then_expires_repeated_physical_blocks():
    from play_runtime.tab_atlas import TabAtlas
    from play_runtime.poe2_local_reflex_bot import _trace_grid_path
    import cv2,math
    a=TabAtlas()
    frame=np.zeros((140,180),np.uint8)
    cv2.rectangle(frame,(10,10),(170,130),255,2)
    assert a.observe(frame,(70,70),None,1)
    x,y=a.position
    a.goal=(x+62,y+2)
    a.best=62
    a.progress=1
    for t in (2,4):
        a.command((150,0),t)
        a.measure(t+.5)
    a.plan(5,_trace_grid_path)
    assert a.path and all(math.dist(p,(x+12,y))>5 for p in a.path)
    a.plan(100,_trace_grid_path)
    assert not a.blocks
    a.command((150,0),101)
    a.position=(x+9,y)
    a.measure(102)
    assert not a.blocks

def test_centered_marsh_checkpoint_allows_departure_without_crossing_marker():
    f=np.full((576,960,3),100,np.uint8)
    wp=dict(label="체크포인트",x=390,y=317,w=56,h=14,cx=422,cy=324)
    zones=bot.build_interaction_zones_bgr(f,avoid_boxes=[wp],zone_name="모래에 휩쓸린 습지")
    origin=(480,288)
    assert zones.forbidden[324,422] and zones.forbidden[288,480]
    assert not zones.transit_blocked[288,480]
    assert bot._clear_segment(origin,(641,288),zones.transit_blocked)
    assert not bot._clear_segment(origin,(355,366),zones.transit_blocked)

def test_rare_partial_bar_requires_dark_remainder_body_and_clear_hud(monkeypatch):
    f=np.full((576,960,3),100,np.uint8)
    f[175:178,191:200]=(51,45,121)
    f[175:178,200:221]=(24,20,37)
    f[179:181,200:221]=(16,15,42)
    f[170:174,190:224]=(13,12,11)
    f[179:182,190:224]=(15,14,12)
    f[176:178,208:214]=(22,20,53)
    monkeypatch.setattr(bot,"special_bar",lambda f:("rare",30,None,None),raising=False)
    f[199:230,189:191]=(10,28,150)
    boxes=bot.detect_monsters_with_boxes_bgr(f)[1]
    assert len(boxes)==1 and abs(boxes[0]["aimX"]-206)<=2
    ignore=np.zeros((576,960),np.uint8)
    ignore[160:190,180:230]=255
    assert not bot.detect_monsters_with_boxes_bgr(f,ignore)[1]
    f[175:178,200:221]=(130,135,135)
    assert not bot.detect_monsters_with_boxes_bgr(f)[1]

def test_marsh_repeat_does_not_fall_back_to_checkpoint(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    vision=bot.ReflexVision()
    gate=Mock(return_value=(300,250))
    monkeypatch.setattr(bot,"marsh_gate_step",gate)
    try:
        vision.frontier=(480,220)
        analysis=SimpleNamespace(navigation=dict(moveImg=None,goalKind="corridor",revisiting=True,
            zone="모래에 휩쓸린 습지",renderInfo=dict(usedTabRidge=True)),patterns=[])
        assert vision.explore_point(analysis,10) is None
        gate.assert_not_called()
        analysis.navigation["revisiting"]=False
        assert vision.explore_point(analysis,11)==(300,250)
    finally:
        vision.close()

def test_loop_replans_without_missing_path_timer(tmp_path,monkeypatch):
    from play_runtime import play_audit
    monkeypatch.setattr(play_audit,"log_event",lambda *a,**k:None)
    audit=play_audit.PlayAudit(tmp_path)
    audit.progress("A","goal",1,(100,100),"MOVE",False)
    assert audit.progress("A","goal",61,(103,102),"MOVE",False)["reason"]=="loop"
    assert audit.blocked is None
    assert audit.replan_due(61)
    assert not audit.replan_due(62)
    audit.progress("B","goal",63,(100,100),"MOVE",True)
    audit.progress("B","goal",94,(100,100),"MOVE",True)
    assert audit.replan_due(94)

def test_map_trial_switches_and_rejects_stale_or_blocked(monkeypatch):
    from play_runtime.tab_atlas import trial_mode, TabAtlas
    config=dict(start=100)
    assert [trial_mode(config,100+t) for t in (0,1800,3600,21600)]==["local","gemini","local","local"]
    atlas=TabAtlas()
    atlas.position=(100,100)
    atlas.review=dict(id="r",expires=70,points=[(130,120)],origin=atlas.position)
    valid=np.ones((50,50),np.uint8)
    assert not atlas.select_review(dict(id="other",choice=1),valid,0,0,60)
    assert not atlas.select_review(dict(id="r",choice=1),valid,0,0,71)
    valid[:]=0
    assert not atlas.select_review(dict(id="r",choice=1),valid,0,0,60)
    valid[:]=1
    assert atlas.select_review(dict(id="r",choice=1),valid,0,0,60)==(130,120)
    atlas.position=(50,60)
    assert atlas.select_review(dict(id="r",choice=1),valid,0,0,60)==(130,120)

def test_map_trial_reroutes_only_to_current_reachable_choice(tmp_path,monkeypatch):
    import json,cv2
    from play_runtime import tab_atlas
    monkeypatch.setattr(tab_atlas,"ROOT",tmp_path)
    monkeypatch.setattr(tab_atlas,"log_event",lambda *a,**k:None)
    atlas=tab_atlas.TabAtlas()
    image=np.zeros((240,320),np.uint8)
    cv2.rectangle(image,(15,15),(305,220),255,2)
    assert atlas.observe(image,(150,100),None,1)
    atlas.revisiting=True
    atlas.plan(2,bot._trace_grid_path,"gemini","test","objective",cv2.cvtColor(image,cv2.COLOR_GRAY2BGR))
    req=atlas.review
    assert req
    assert (tmp_path/"map_reviews"/(req["id"]+"_tab.jpg")).is_file()
    (tmp_path/"map_answer.json").write_text(json.dumps(dict(id=req["id"],choice=2)))
    atlas.plan(3,bot._trace_grid_path,"gemini","test","objective")
    assert atlas.assisted and atlas.path[-1]==req["points"][1]
    atlas.plan(4,bot._trace_grid_path,"local","test","objective")
    assert atlas.goal==req["points"][1] and atlas.assisted

def test_hp_box_height_follows_body_and_ignores_lower_background():
    img=np.full((180,160,3),130,np.uint8)
    img[30:51,70:91]=30
    img[79:110,:]=45
    assert 18<=bot.body_extent(img,80,30,52,109)<=30
    img[30:110,70:91]=30
    img[79:110,:70]=130
    img[79:110,91:]=130
    assert bot.body_extent(img,80,30,52,109)>=75

def test_open_lane_extends_but_stops_before_barrier(monkeypatch):
    from types import SimpleNamespace
    nav=dict(originImg=(480,270),goalKind="corridor")
    a=SimpleNamespace(navigation=nav,hazards=[],patterns=[],boxes=[])
    img=np.zeros((576,960,3),np.uint8)
    monkeypatch.setattr(bot,"ground_label_at",lambda f,p:False)
    monkeypatch.setattr(bot,"safe_move_point",lambda a,p:p[0]<700)
    assert 650<bot.extend_move(img,a,(560,270))[0]<700
    nav["goalKind"]="label"
    assert bot.extend_move(img,a,(560,270))==(560,270)
    nav["goalKind"]="corridor"
    a.hazards=[{}]
    assert bot.extend_move(img,a,(560,270))==(560,270)

def test_wide_textured_body_keeps_full_height():
    img=np.full((180,160,3),90,np.uint8)
    img[30:106,51:109]=np.tile(np.array([45,135],np.uint8),29)[None,:,None]
    assert 68<=bot.body_extent(img,80,30,52,109)<=86

def test_atlas_aim_follows_diagonal_instead_of_rounding_to_compass(monkeypatch):
    from types import SimpleNamespace
    v=bot.ReflexVision()
    try:
        nav=dict(originImg=(480,270),moveImg=None,goalKind="corridor",
                 atlasPath=[(480,270),(484,270),(488,274),(492,274),(496,278),(500,278),(504,282)])
        a=SimpleNamespace(navigation=nav,hsv=np.zeros((576,960,3),np.uint8),hazards=[],patterns=[],boxes=[])
        monkeypatch.setattr(bot,"safe_move_point",lambda a,pt:True)
        x,y=v.explore_point(a,5)
        assert x>660 and .35<(y-270)/(x-480)<.6
    finally:
        v.close()


def test_destination_survives_long_detour_and_replan(monkeypatch):
    import cv2
    from play_runtime import tab_atlas
    monkeypatch.setattr(tab_atlas,"log_event",lambda *a,**k:None)
    a=tab_atlas.TabAtlas()
    img=np.zeros((240,320),np.uint8)
    cv2.rectangle(img,(15,15),(305,220),255,2)
    cv2.line(img,(160,15),(160,170),255,4)
    assert a.observe(img,(120,60),None,1)
    x,y=a.position
    target=(x+80,y)
    a.goal=target
    a.assisted=True
    a.plan(2,bot._trace_grid_path,"gemini","zone","quest")
    first=len(a.path)
    assert first>20
    a.position=x,y+60
    a.plan(50,bot._trace_grid_path,"gemini","zone","quest")
    assert a.goal==target and len(a.path)<first and a.progress==50
    a.replan()
    assert a.goal==target and not a.path
    a.plan(100,bot._trace_grid_path,"gemini","zone","quest")
    assert a.path and a.goal==target
    a.plan(100.5,bot._trace_grid_path,"gemini","zone","bad OCR")
    assert a.goal==target
    a.position=target
    a.plan(101,bot._trace_grid_path,"gemini","zone","quest")
    assert a.goal!=target


def test_unreachable_requires_independent_observations(monkeypatch):
    import cv2
    from play_runtime import tab_atlas
    monkeypatch.setattr(tab_atlas,"log_event",lambda *a,**k:None)
    a=tab_atlas.TabAtlas()
    img=np.zeros((240,320),np.uint8)
    cv2.rectangle(img,(15,15),(305,220),255,2)
    assert a.observe(img,(120,60),None,1)
    x,y=a.position
    target=(x+80,y)
    a.goal=target
    for now in (1,5,10):
        a.plan(now,lambda *args:[])
        assert a.goal==target
    a.frames+=1
    a.plan(15,lambda *args:[])
    assert a.goal==target
    a.frames+=1
    a.plan(20,bot._trace_grid_path)
    assert a.goal==target and a.path and not a.failed_frames
    for now in (30,40,50):
        a.frames+=1
        a.plan(now,lambda *args:[])
    assert a.goal!=target

def test_service_screen_cannot_mutate_exploration_or_invalidate_destination(monkeypatch):
    from unittest.mock import Mock
    from concurrent.futures import Future
    v=bot.ReflexVision()
    try:
        v.atlas_zone="field"
        old=v.atlas
        old.goal=(310,305)
        old.assisted=True
        old.path=[(300,304),(310,305)]
        old.pending=((300,304),(90,0),1)
        old.failed_crossings=[((300,304),1)]
        image=np.zeros((576,960,3),np.uint8)
        nav=dict(zone="town",originImg=(480,288),renderInfo=dict(usedTabRidge=False))
        planner=Mock(return_value=(None,None,None,None,nav))
        monkeypatch.setattr(bot,"choose_bfs_frontier_direction_from_map_bgr",planner)
        job=Future()
        job.set_result(None)
        v._navigate(image,image,job,job,dict(currentZone="town",zoneChanged=True,navigationPaused=True),10)
        assert v.atlas is old and old.goal==(310,305) and old.assisted
        assert not old.pending and not old.path
        assert planner.call_args.kwargs["tab_history"] is None
        nav["zone"]="field"
        v._navigate(image,image,job,job,dict(currentZone="field",zoneChanged=True),30)
        assert v.atlas is old and old.goal==(310,305)
        assert old.failed_crossings==[((300,304),1)]
        nav["zone"]="next"
        v._navigate(image,image,job,job,dict(currentZone="next",zoneChanged=True),31)
        assert v.atlas is not old and v.atlas.goal is None and not v.atlas.failed_crossings
    finally:
        v.close()

def test_committed_route_never_falls_back_to_opposing_direction(monkeypatch):
    from types import SimpleNamespace
    v=bot.ReflexVision()
    try:
        v.atlas.position=(800,800)
        v.atlas.goal=(880,800)
        nav=dict(originImg=(480,270),moveImg=(230,270),goalKind="corridor",
                 atlasPath=[(480,270),(484,270),(488,270),(492,270)],destinationActive=True)
        a=SimpleNamespace(navigation=nav,hsv=np.zeros((576,960,3),np.uint8),hazards=[],patterns=[],boxes=[])
        monkeypatch.setattr(bot,"safe_move_point",lambda a,p:False)
        monkeypatch.setattr(v,"detour",lambda *args,**kwargs:None)
        assert v.explore_point(a,5) is None
        assert v.explore_point(a,6) is None
        assert v.atlas.goal==(880,800) and v.atlas.blocks[-1][2]
        assert nav["routeBlocked"]
    finally:
        v.close()

def test_atlas_does_not_steer_back_to_passed_cells():
    from play_runtime.tab_atlas import TabAtlas
    atlas=TabAtlas()
    atlas.position=(100,100)
    atlas.goal=(140,100)
    atlas.path=[(104,100),(108,100),(112,100),(116,100)]
    assert not atlas.route_outdated()
    atlas.position=(115,100)
    assert atlas.route_outdated()
    atlas.position=(104,116)
    assert atlas.route_outdated()
    assert atlas.goal==(140,100)

def test_transient_label_does_not_change_route_objective(tmp_path,monkeypatch):
    from play_runtime.poe2_quest_goal_matcher import QuestGoalTracker,classify_label_target
    t=QuestGoalTracker(tmp_path/"empty",ocr_fn=lambda _:[],enable_async_ocr=False)
    t._apply_zone_update("모래에 휩쓸린 습지","- 모라계")
    monkeypatch.setattr(t,"_same_label",lambda *args:True)
    t.goal_points=[(300,200,"지구라트 야영지")]
    state=t.step(None)
    assert state["matchedGoalText"]=="지구라트 야영지"
    assert state["goalText"]=="지구라트 찾기"
    assert classify_label_target("- 모라계",state["goalProfile"])=="neutral"
    t.close()

def test_lateral_sliding_cannot_count_as_forward_progress():
    from play_runtime.tab_atlas import TabAtlas
    a=TabAtlas()
    a.aligned=True
    for t in (1,2):
        a.position=(100,100)
        a.command((130,0),t)
        a.position=(99,109)
        a.measure(t+.5)
    assert a.blocks and a.blocks[-1][2]
    a.blocks.clear()
    a.command((100,100),4)
    a.position=(110,120)
    a.measure(4.6)
    assert not a.blocks

def test_temporary_obstruction_does_not_retire_reachable_destination(monkeypatch):
    import cv2
    from play_runtime import tab_atlas
    monkeypatch.setattr(tab_atlas,"log_event",lambda *a,**k:None)
    atlas=tab_atlas.TabAtlas()
    frame=np.zeros((140,180),np.uint8)
    cv2.rectangle(frame,(10,10),(170,130),255,2)
    assert atlas.observe(frame,(70,70),None,1)
    x,y=atlas.position
    target=(x+62,y+2)
    atlas.goal=target
    atlas.assisted=True
    atlas.blocks=[(target,20,True)]
    for t in (2,3,4):
        atlas.frames+=1
        atlas.plan(t,bot._trace_grid_path,"gemini")
    assert atlas.goal==target and atlas.assisted and not atlas.failed_frames
    assert atlas.temporary_barrier and atlas.path and atlas.path[-1]!=target
    atlas.plan(21,bot._trace_grid_path,"gemini")
    assert not atlas.temporary_barrier and atlas.path[-1]==target

def test_short_route_before_temporary_block_never_extends_past_it(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    vision=bot.ReflexVision()
    try:
        nav=dict(originImg=(480,270),moveImg=(650,270),goalKind="corridor",
                 atlasPath=[(480,270),(484,270)],destinationActive=True,temporaryBarrier=True)
        a=SimpleNamespace(navigation=nav,hsv=np.zeros((576,960,3),np.uint8),hazards=[],patterns=[],boxes=[])
        detour=Mock(return_value=(650,270))
        monkeypatch.setattr(vision,"detour",detour)
        assert vision.explore_point(a,10) is None
        detour.assert_not_called()
        assert nav["routeBlocked"]
    finally:
        vision.close()

def test_moved_origin_does_not_blacklist_a_valid_direction():
    mask=np.zeros((60,60),np.uint8)
    assert bot.path_rejection((15,15),(20,15),(30,15),(40,15),mask,(0,0),mask)=="ORIGIN_CHANGED"
    assert bot.path_rejection((15,15),(15,15),(30,15),(40,15),mask,(0,0),mask) is None
    obstruction=mask.copy()
    obstruction[15,24]=255
    assert bot.path_rejection((15,15),(15,15),(30,15),(40,15),obstruction,(0,0),mask)=="PATH_BLOCKED"
    assert bot.path_rejection((15,15),(15,15),(30,15),(40,15),mask,(0,0),obstruction)=="TRANSIT_BLOCKED"

def test_rejected_retreat_requests_fresh_escape_without_faking_cooldown():
    for reason in ("TARGET_LOST","FORBIDDEN_POINT","UNSAFE_RETREAT"):
        assert bot.needs_escape_recheck("retreat",reason)
    assert not bot.needs_escape_recheck("primary","TARGET_LOST")
    assert not bot.needs_escape_recheck("retreat","INPUT_CANCELLED")
    assert not bot.needs_escape_recheck("retreat","MODULES_NOT_READY_PAUSE")

def test_unreachable_branch_loses_priority_after_short_ban_expires(monkeypatch):
    import cv2,math
    from play_runtime import tab_atlas
    monkeypatch.setattr(tab_atlas,"log_event",lambda *a,**k:None)
    atlas=tab_atlas.TabAtlas()
    image=np.zeros((240,320),np.uint8)
    cv2.rectangle(image,(15,15),(305,220),255,2)
    assert atlas.observe(image,(150,100),None,1)
    atlas.plan(2,bot._trace_grid_path)
    failed=atlas.goal
    assert failed
    atlas.set_destination(None,3,"unreachable")
    atlas.plan(60,bot._trace_grid_path)
    assert math.dist(failed,atlas.goal)>32
    atlas.set_destination(None,61,"objective_changed")
    atlas.plan(62,bot._trace_grid_path)
    assert atlas.goal==failed

def test_repeated_failed_crossings_retire_only_stalled_local_branch(monkeypatch):
    from play_runtime import tab_atlas
    monkeypatch.setattr(tab_atlas,"log_event",lambda *a,**k:None)
    atlas=tab_atlas.TabAtlas()
    atlas.position=(100,100)
    atlas.aligned=True
    atlas.set_destination((300,100),0,"frontier")
    atlas.best=200
    for n in range(16):
        atlas.command((150,0),n)
        atlas.measure(n+.5)
        if n==7:
            atlas.progress=n+.5
            atlas.best=180
    assert atlas.goal==(300,100)
    for n in range(16,50):
        atlas.command((150,0),n)
        atlas.measure(n+.5)
    assert not atlas.goal and atlas.failed_branches

def test_route_obstruction_and_failed_moves_share_progress_history(monkeypatch):
    from play_runtime import tab_atlas
    monkeypatch.setattr(tab_atlas,"log_event",lambda *a,**k:None)
    atlas=tab_atlas.TabAtlas()
    atlas.position=(100,100)
    atlas.aligned=True
    atlas.set_destination((300,100),0,"frontier")
    atlas.best=200
    for t in (1,3,10,17):
        atlas.record_obstruction(atlas.position,(10,0),t)
    assert atlas.goal and len(atlas.failed_crossings)==3
    atlas.command((100,0),25)
    atlas.measure(25.5)
    assert atlas.goal is None and atlas.failed_branches

def test_frontier_cost_measures_walkable_distance_around_wall():
    from play_runtime.tab_atlas import walking_distance
    free=np.ones((30,30),np.uint8)
    free[:-1,10]=0
    targets=np.zeros_like(free)
    targets[2,12]=targets[12,7]=1
    distance=walking_distance(free,(7,2),targets)
    assert distance[2,12]==59
    assert distance[12,7]==10
    assert not free[2,10]
    free[-1,10]=0
    assert np.isinf(walking_distance(free,(7,2),targets)[2,12])

def test_repeated_failed_route_survives_expiry_of_temporary_obstacle(monkeypatch):
    from play_runtime import tab_atlas
    monkeypatch.setattr(tab_atlas,"log_event",lambda *a,**kw:None)
    atlas=tab_atlas.TabAtlas()
    atlas.position=(100,100)
    atlas.set_destination((114,100),0,"frontier")
    atlas.best=16
    for stamp in (1,63,125,187):
        atlas.record_obstruction(atlas.position,(14,0),stamp)
        atlas.record_obstruction(atlas.position,(14,0),stamp+1)
        if stamp<187:
            assert atlas.goal
    assert atlas.goal is None and atlas.failed_branches


def test_boss_retry_relocalizes_before_using_old_map(monkeypatch):
    from play_runtime import tab_atlas
    monkeypatch.setattr(tab_atlas,"log_event",lambda *a,**k:None)
    a=tab_atlas.TabAtlas()
    wall=np.random.default_rng(1).integers(0,2,(120,180),dtype=np.uint8)*255
    assert a.observe(wall,(90,60),None,1)
    a.frames=5
    a.note_boss("A","instance",2)
    assert a.arm_retry("A","instance",4)
    assert not a.observe(wall,(90,60),None,6)
    assert a.observe(wall,(90,60),None,7)
    assert a.goal==(1024,1024) and a.retrying
    a.note_boss("A","instance",9)
    assert not a.arm_retry("A","other",10)


def test_short_unvisited_branch_is_not_excluded_by_nearby_visited_path():
    from play_runtime.tab_atlas import frontier_candidates
    reached=np.zeros((30,30),np.uint8)
    reached[15,2:28]=2
    reached[12:16,10]=2
    trail=np.zeros_like(reached)
    trail[15,2:28]=255
    fog=np.zeros_like(trail)
    fog[11,10]=255
    valid=frontier_candidates(reached,trail,np.full_like(trail,3),np.full_like(trail,12),fog)
    assert valid[12,10] and not valid[15,10]


def test_unexecutable_route_retires_only_after_active_stall(monkeypatch):
    from play_runtime import tab_atlas
    monkeypatch.setattr(tab_atlas,"log_event",lambda *a,**k:None)
    atlas=tab_atlas.TabAtlas()
    atlas.position=(100,100)
    atlas.aligned=True
    atlas.set_destination((220,100),0,"frontier")
    atlas.best=120
    for t in list(range(12))+list(range(120,128)):
        atlas.observe_execution(t,True,False)
    assert atlas.goal
    atlas.progress=128
    atlas.position=(112,100)
    for t in range(128,144):
        atlas.observe_execution(t,True,False)
    assert atlas.goal
    for t in range(144,165):
        atlas.observe_execution(t,True,False)
    assert not atlas.goal and atlas.failed_branches
    assert atlas.objective is None


def test_exit_requires_exact_objective_and_live_marker(monkeypatch):
    frame=np.zeros((576,960,3),np.uint8)
    goal=dict(currentZone="A",goalProfile=dict(currentZone="A",goalKeywords=["목표 지역"]),
              goalPoints=[(500,300,"목표 지역")])
    monkeypatch.setattr(bot,"detect_zone_portal_exits_bgr",lambda *a:[(505,310)])
    assert bot.quest_exit(frame,None,goal)==(500,300,"목표 지역")
    for wrong in ("거점","목표 지역 찾기","다른 지역"):
        assert not bot.quest_exit(frame,None,dict(goal,goalPoints=[(500,300,wrong)]))
    assert not bot.quest_exit(frame,None,dict(goal,goalPoints=[(700,300,"목표 지역")]))
    assert not bot.quest_exit(frame,None,dict(goal,goalPoints=[]))


def test_frontier_prefers_fog_boundary_over_already_revealed_broad_area(monkeypatch):
    import cv2
    from play_runtime import tab_atlas
    monkeypatch.setattr(tab_atlas,"log_event",lambda *a,**k:None)
    reached=np.full((40,60),2,np.uint8)
    trail=np.zeros_like(reached)
    trail[20,25:35]=255
    clear=np.full((40,60),4.0,np.float32)
    yy,xx=np.indices(reached.shape,dtype=np.float32)
    d=cv2.magnitude(xx-30,yy-20)
    fog=np.zeros_like(reached)
    fog[20,48]=255
    valid=tab_atlas.frontier_candidates(reached,trail,clear,d,fog)
    assert valid[20,46] and not valid[20,10]
    avoid=np.zeros(reached.shape,bool)
    avoid[15:26,42:55]=True
    fallback=tab_atlas.frontier_candidates(reached,trail,clear,d,fog,avoid)
    assert fallback[20,10] and not fallback[20,46]

    atlas=tab_atlas.TabAtlas()
    walls=np.zeros((240,320),np.uint8)
    cv2.rectangle(walls,(15,15),(305,220),255,2)
    fog_roi=np.zeros_like(walls)
    cv2.line(fog_roi,(268,96),(268,144),255,3)
    assert atlas.observe(walls,(140,120),None,1,fog=fog_roi)
    x,y=atlas.position
    atlas.plan(2,bot._trace_grid_path)
    assert atlas.goal is not None and atlas.goal[0]>x+90


def test_sealed_corridor_blocks_fall_back_to_terrain_for_fog_exit_and_active_goal(monkeypatch):
    import cv2,math
    from play_runtime import tab_atlas
    monkeypatch.setattr(tab_atlas,"log_event",lambda *a,**k:None)
    atlas=tab_atlas.TabAtlas()
    walls=np.zeros((280,260),np.uint8)
    cv2.rectangle(walls,(16,16),(244,264),255,4)
    # Narrow central corridor around y=130 with opening x=106..154 (48px wide).
    cv2.line(walls,(16,130),(106,130),255,4)
    cv2.line(walls,(154,130),(244,130),255,4)
    fog_roi=np.zeros_like(walls)
    cv2.line(fog_roi,(112,232),(148,232),255,3)
    assert atlas.observe(walls,(130,84),None,1,fog=fog_roi)
    x,y=atlas.position
    # Multiple confirmed blocks seal `free` across the corridor, plus 1 recent block within 18px.
    near_block=(x,y+14)
    atlas.blocks=[
        ((x-18,y+44),100,True),
        ((x-6,y+44),100,True),
        ((x+6,y+44),100,True),
        ((x+18,y+44),100,True),
        (near_block,100,True),
    ]
    atlas.plan(2,bot._trace_grid_path)
    assert atlas.goal is not None and atlas.goal[1]>y+100
    assert atlas.path and atlas.path[-1][1]>y+100
    assert all(math.dist(p,near_block)>4 for p in atlas.path)

    # Active goal beyond the sealed corridor also survives and stays routable across frames.
    goal_before=atlas.goal
    for t in (3,4,5,6):
        assert atlas.observe(walls,(130,84),None,t,fog=fog_roi)
        atlas.plan(t,bot._trace_grid_path)
    assert atlas.goal==goal_before and not atlas.failed_frames and atlas.path


def test_extract_tab_fog_masks_bottom_hud_border():
    import cv2
    hsv=np.full((576,960,3),(130,20,30),np.uint8)
    # Real map fog opening in the middle of the ROI.
    cv2.line(hsv,(460,240),(510,240),(102,125,165),3)
    # Fake orange HUD border along bottom HUD strip (inside _map_bounds y1=472 and full-frame bottom).
    cv2.line(hsv,(320,456),(640,456),(102,140,175),4)
    cv2.line(hsv,(320,512),(640,512),(102,140,175),4)

    x0,x1,y0,y1=bot._map_bounds(960,576)
    roi_fog=bot.extract_tab_fog_bgr(hsv[y0:y1,x0:x1],960)
    assert cv2.countNonZero(roi_fog[:350,:])>0
    assert cv2.countNonZero(roi_fog[450-y0:,:])==0

    full_fog=bot.extract_tab_fog_bgr(hsv,960)
    assert cv2.countNonZero(full_fog[:400,:])>0
    assert cv2.countNonZero(full_fog[450:,:])==0


def test_wide_open_fog_exit_seals_outside_floodfill_and_routes_to_fog_front(monkeypatch):
    import cv2
    from play_runtime import tab_atlas
    monkeypatch.setattr(tab_atlas,"log_event",lambda *a,**k:None)
    atlas=tab_atlas.TabAtlas()
    walls=np.zeros((280,320),np.uint8)
    # U-shaped corridor 120px wide (30 grid cells > 19) open at the bottom toward y=232.
    cv2.line(walls,(100,40),(220,40),255,3)
    cv2.line(walls,(100,40),(100,232),255,3)
    cv2.line(walls,(220,40),(220,232),255,3)
    fog_roi=np.zeros_like(walls)
    cv2.ellipse(fog_roi,(160,232),(60,12),0,0,180,255,3)
    assert atlas.observe(walls,(160,92),None,1,fog=fog_roi)
    x,y=atlas.position
    atlas.plan(2,bot._trace_grid_path)
    assert atlas.goal is not None and atlas.goal[1]>y+100
    assert atlas.path and atlas.path[-1][1]>y+100


def test_narrow_bridge_blocked_by_near_and_multiple_blocks_falls_back_to_unblocked(monkeypatch):
    import cv2
    from play_runtime import tab_atlas
    monkeypatch.setattr(tab_atlas,"log_event",lambda *a,**k:None)
    atlas=tab_atlas.TabAtlas()
    walls=np.zeros((280,260),np.uint8)
    cv2.rectangle(walls,(16,16),(244,264),255,4)
    # Narrow 16px bridge opening (x=122..138) at y=130 so even a single radius-2 block seals terrain.
    cv2.line(walls,(16,130),(122,130),255,4)
    cv2.line(walls,(138,130),(244,130),255,4)
    fog_roi=np.zeros_like(walls)
    cv2.line(fog_roi,(112,232),(148,232),255,3)
    assert atlas.observe(walls,(130,114),None,1,fog=fog_roi)
    x,y=atlas.position
    # Near confirmed block (<=18px) right in the 16px bridge + downstream confirmed block.
    atlas.blocks=[
        ((x,y+14),100,True),
        ((x,y+26),100,True),
    ]
    atlas.plan(2,bot._trace_grid_path)
    assert atlas.goal is not None and atlas.goal[1]>y+90
    assert atlas.path and atlas.path[-1][1]>y+90

    # Active goal continues to route through unblocked fallback on subsequent frames.
    goal_before=atlas.goal
    for t in (3,4,5,6):
        assert atlas.observe(walls,(130,114),None,t,fog=fog_roi)
        atlas.plan(t,bot._trace_grid_path)
    assert atlas.goal==goal_before and not atlas.failed_frames and atlas.path


def test_thin_diagonal_wall_with_adjacent_trail_detours_instead_of_piercing(monkeypatch):
    import cv2
    from play_runtime import tab_atlas
    monkeypatch.setattr(tab_atlas,"log_event",lambda *a,**k:None)
    atlas=tab_atlas.TabAtlas()
    walls=np.zeros((260,260),np.uint8)
    cv2.rectangle(walls,(16,16),(244,244),255,3)
    # 1px diagonal divider (x+y=240) between two parallel corridors, open past (180,60).
    cv2.line(walls,(18,222),(180,60),255,1)
    fog_roi=np.zeros_like(walls)
    cv2.line(fog_roi,(68,88),(92,64),255,3)
    for t in range(1,12):
        assert atlas.observe(walls,(124,120),None,t,fog=fog_roi)
        cx,cy=atlas.position
        for dx,dy in ((0,0),(12,-12),(-12,12)):
            cv2.circle(atlas.trail,(cx+dx,cy+dy),6,255,-1)
    atlas.plan(12,bot._trace_grid_path)
    l,t_b,_,_=atlas.bounds
    assert atlas.goal is not None and atlas.path
    assert (atlas.goal[0]-l)+(atlas.goal[1]-t_b)<220
    assert any((px-l)>180 or (py-t_b)<60 for px,py in atlas.path)
    for (x1,y1),(x2,y2) in zip([atlas.position]+atlas.path,atlas.path):
        rx1,ry1=x1-l,y1-t_b
        rx2,ry2=x2-l,y2-t_b
        if min(rx1,rx2)<=180 and max(ry1,ry2)>=60:
            assert (rx1+ry1-240)*(rx2+ry2-240)>0


def test_narrow_choke_opens_via_thin_free_and_top_boss_bar_fog_is_masked(monkeypatch):
    import cv2
    from play_runtime import tab_atlas

    # 1) extract_tab_fog_bgr masks top-center boss/rare bar border (0.25 <= nx <= 0.75, y <= 0.14*h).
    hsv = np.full((576, 960, 3), (130, 20, 30), np.uint8)
    cv2.line(hsv, (460, 240), (510, 240), (102, 125, 165), 3)  # real map fog
    cv2.line(hsv, (340, 42), (620, 42), (102, 150, 185), 4)    # top boss bar gold border
    cv2.line(hsv, (340, 68), (620, 68), (102, 150, 185), 4)    # lower boss bar trim inside tab ROI
    x0, x1, y0, y1 = bot._map_bounds(960, 576)
    roi_fog = bot.extract_tab_fog_bgr(hsv[y0:y1, x0:x1], 960)
    assert cv2.countNonZero(roi_fog[100:, :]) > 0
    assert cv2.countNonZero(roi_fog[:80 - y0, 300 - x0:660 - x0]) == 0
    full_fog = bot.extract_tab_fog_bgr(hsv, 960)
    assert cv2.countNonZero(full_fog[150:, :]) > 0
    assert cv2.countNonZero(full_fog[:80, 240:720]) == 0

    # 2) Narrow 8px choke between two rooms: 3x3 dilation seals it, thin_free opens it when fog exists.
    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **k: None)
    atlas = tab_atlas.TabAtlas()
    walls = np.zeros((240, 240), np.uint8)
    cv2.rectangle(walls, (16, 16), (224, 224), 255, 3)
    # Vertical dividing wall at x=120 with a narrow 8px gap at y=116..124.
    cv2.line(walls, (120, 16), (120, 114), 255, 2)
    cv2.line(walls, (120, 126), (120, 224), 255, 2)
    fog_roi = np.zeros_like(walls)
    cv2.line(fog_roi, (176, 80), (176, 160), 255, 4)
    for t in range(1, 10):
        assert atlas.observe(walls, (70, 120), None, t, fog=fog_roi)
    atlas.plan(10, bot._trace_grid_path)
    assert atlas.goal is not None and atlas.goal[0] > atlas.bounds[0] + 130
    assert atlas.path


def test_marsh_unlabeled_flame_not_blocked_while_wrong_exit_and_dark_goal_nameplate_work():
    import cv2
    from play_runtime.poe2_quest_goal_matcher import build_goal_profile

    # 1) Unlabeled orange flame/effect in 모래에 휩쓸린 습지 must NOT create EXIT X forbidden circle/cone.
    marsh_img = np.full((576, 960, 3), 85, np.uint8)
    cv2.rectangle(marsh_img, (475, 195), (485, 209), (0, 118, 235), -1)  # orange flame north of player
    assert bot.detect_zone_portal_exits_bgr(marsh_img) == [(480, 202)]
    marsh_zones = bot.build_interaction_zones_bgr(marsh_img, zone_name="모래에 휩쓸린 습지", goal_text="지구라트 찾기")
    assert marsh_zones.exits == []
    assert not marsh_zones.forbidden[202, 480]

    # 2) Explicit wrong-zone exit label in avoid_boxes MUST still be blocked with EXIT X.
    wrong_exit = {"label": "데샤르", "x": 455, "y": 195, "w": 50, "h": 14, "cx": 480, "cy": 202}
    road_zones = bot.build_interaction_zones_bgr(marsh_img, avoid_boxes=[wrong_exit], zone_name="통곡의 길", goal_text="데샤르의 첨탑")
    assert (480, 202) in road_zones.exits
    assert road_zones.forbidden[202, 480]

    # 3) Dark world nameplate ("지구라트 야영지") works in quest_exit even without an orange portal marker,
    #    while right-side quest tracker HUD (x > 0.72*w) is strictly rejected.
    gate_img = np.full((576, 960, 3), 110, np.uint8)
    # Draw dark world nameplate box at (400, 180, 120, 22) with bright text inside.
    cv2.rectangle(gate_img, (400, 180), (520, 202), (18, 18, 18), -1)
    cv2.putText(gate_img, "ZIGGURAT", (412, 196), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 205, 165), 1, cv2.LINE_AA)
    # Draw a fake dark box in right quest tracker HUD (x=760..850).
    cv2.rectangle(gate_img, (760, 140), (850, 162), (18, 18, 18), -1)
    cv2.putText(gate_img, "ZIGGURAT", (766, 156), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 205, 165), 1, cv2.LINE_AA)

    hsv = cv2.cvtColor(gate_img, cv2.COLOR_BGR2HSV)
    profile = build_goal_profile("모래에 휩쓸린 습지", "지구라트 찾기")
    goal_world = dict(currentZone="모래에 휩쓸린 습지", goalProfile=profile, goalPoints=[(460, 191, "지구라트 야영지")])
    assert bot.quest_exit(gate_img, hsv, goal_world) == (460, 191, "지구라트 야영지")

    goal_hud = dict(currentZone="모래에 휩쓸린 습지", goalProfile=profile, goalPoints=[(805, 151, "지구라트 야영지")])
    assert bot.quest_exit(gate_img, hsv, goal_hud) is None


def test_tab_atlas_bridges_faded_gap_to_disconnected_fog_island_and_respects_baked_walls(monkeypatch):
    import cv2
    from play_runtime import tab_atlas

    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **k: None)
    atlas = tab_atlas.TabAtlas()
    walls = np.zeros((320, 420), np.uint8)
    # Main explored continent on bottom-right (x=220..390, y=170..290) with a faded NW corridor mouth.
    cv2.line(walls, (220, 170), (390, 170), 255, 3)
    cv2.line(walls, (390, 170), (390, 290), 255, 3)
    cv2.line(walls, (220, 290), (390, 290), 255, 3)
    cv2.line(walls, (220, 215), (220, 290), 255, 3)
    # Disconnected NW fog island (x=40..130, y=35..120), gap ~120px (>23 grid cells) across faded bridge.
    cv2.line(walls, (40, 35), (130, 35), 255, 3)
    cv2.line(walls, (40, 35), (40, 120), 255, 3)
    cv2.line(walls, (40, 120), (110, 120), 255, 3)
    cv2.line(walls, (130, 35), (130, 95), 255, 3)

    fog_roi = np.zeros_like(walls)
    cv2.line(fog_roi, (56, 52), (56, 98), 255, 4)

    assert atlas.observe(walls, (310, 230), None, 1.0, fog=fog_roi)
    l, t, _, _ = atlas.bounds
    cx, cy = atlas.position
    # Mark main continent explored so no local fog remains there.
    atlas.trail[cy - 55:cy + 55, cx - 80:cx + 75] = 255

    atlas.plan(2.0, bot._trace_grid_path)
    assert atlas.goal is not None and atlas.goal[0] < l + 130 and atlas.goal[1] < t + 120
    assert atlas.path and atlas.path[-1][0] < l + 130 and atlas.path[-1][1] < t + 120

    # Active goal on the island keeps routing across the faded gap on subsequent frames.
    atlas.frames += 1
    atlas.replan()
    atlas.plan(3.0, bot._trace_grid_path)
    assert atlas.goal is not None and atlas.path

    # If a permanent baked wall blocks the entire gap, bridging MUST refuse and retire the island goal.
    island_goal = atlas.goal
    bx, by = l + 170, t + 145
    cv2.line(atlas.baked_walls, (bx - 160, by + 160), (bx + 160, by - 160), 255, 10)
    atlas.replan()
    for step in range(4, 8):
        atlas.frames += 1
        atlas.plan(float(step), bot._trace_grid_path)
    assert atlas.goal != island_goal
    assert atlas.goal is None or atlas.goal[0] >= l + 130


def test_tab_atlas_never_bridges_exterior_void_and_switches_around_baked_bridge_blocks(monkeypatch):
    import cv2
    from play_runtime import tab_atlas

    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **k: None)

    # 1) Parallel outer walls separated by a 68px (17-cell) exterior void must NOT be merged into free,
    #    and a 1px thin wall must NOT be pierced by thin_free when routing to a NW fog island.
    atlas = tab_atlas.TabAtlas()
    walls = np.zeros((340, 380), np.uint8)
    # Main lower-right corridor (y=230..290, x=210..350) with an exterior 1px wall gap near (210, 238..244)
    # and a real interior corridor going East->North->West along the top (x=300..350 -> y=45..230 -> x=50..350).
    cv2.line(walls, (210, 246), (210, 290), 255, 2)
    cv2.line(walls, (210, 230), (210, 236), 255, 2)
    cv2.line(walls, (210, 290), (350, 290), 255, 2)
    cv2.line(walls, (350, 45), (350, 290), 255, 2)
    cv2.line(walls, (45, 45), (350, 45), 255, 2)
    cv2.line(walls, (45, 45), (45, 160), 255, 2)
    cv2.line(walls, (45, 160), (145, 160), 255, 2)
    # Inner wall separating the NW branch from the lower-right branch across a 68px exterior void (y=160..230).
    cv2.line(walls, (210, 230), (295, 230), 255, 1)  # 1px thin wall
    cv2.line(walls, (295, 105), (295, 230), 255, 2)
    cv2.line(walls, (145, 105), (295, 105), 255, 2)
    cv2.line(walls, (145, 105), (145, 160), 255, 2)

    fog_roi = np.zeros_like(walls)
    cv2.line(fog_roi, (64, 70), (64, 130), 255, 4)

    for t in range(1, 5):
        assert atlas.observe(walls, (250, 260), None, float(t), fog=fog_roi)
    l, t_b, _, _ = atlas.bounds
    atlas.plan(5.0, bot._trace_grid_path)
    assert atlas.goal is not None and atlas.path
    # Path MUST stay inside the real interior corridor (going East/North past x>295), NEVER across the exterior void (x<210, y>160).
    assert not any((px - l) < 200 and (py - t_b) > 165 for px, py in atlas.path)
    assert any((px - l) >= 295 for px, _ in atlas.path)

    # 2) When two disconnected corridor mouths exist and a baked_wall blocks one mouth,
    #    bridge_disconnected_fog excludes radius-5 around the baked wall and switches to the other open mouth.
    atlas2 = tab_atlas.TabAtlas()
    w2 = np.zeros((300, 380), np.uint8)
    # Bottom room (y=190..270, x=30..350) and Top room (y=30..110, x=30..350), separated by an 80px (20-cell) gap
    # with two 76px-wide (19-cell > close_17, <= 2*13 corridor_support) mouths: left (x=56..132) and right (x=236..312).
    cv2.rectangle(w2, (30, 30), (350, 110), 255, 3)
    cv2.rectangle(w2, (30, 190), (350, 270), 255, 3)
    for mx0, mx1 in ((56, 132), (236, 312)):
        cv2.line(w2, (mx0, 110), (mx0, 190), 255, 3)
        cv2.line(w2, (mx1, 110), (mx1, 190), 255, 3)
        cv2.line(w2, (mx0 + 4, 110), (mx1 - 4, 110), 0, 5)
        cv2.line(w2, (mx0 + 4, 190), (mx1 - 4, 190), 0, 5)

    fog2 = np.zeros_like(w2)
    cv2.line(fog2, (190, 52), (190, 88), 255, 4)
    assert atlas2.observe(w2, (94, 230), None, 1.0, fog=fog2)
    l2, t2, _, _ = atlas2.bounds
    cx2, cy2 = atlas2.position
    atlas2.trail[cy2 - 35:cy2 + 35, cx2 - 60:cx2 + 250] = 255
    # Place a baked_wall block sealing the left mouth (x=56..132, y=150).
    cv2.line(atlas2.baked_walls, (l2 + 56, t2 + 150), (l2 + 132, t2 + 150), 255, 4)
    atlas2.plan(2.0, bot._trace_grid_path)
    assert atlas2.goal is not None and atlas2.path
    # Bridge MUST switch to the open right mouth (x >= l2 + 230) instead of crossing the left baked_wall!
    assert any((px - l2) >= 230 and t2 + 115 <= py <= t2 + 185 for px, py in atlas2.path)

    # 3) Direct bridge_disconnected_fog test: even a narrow 1-cell baked block in a 9-cell corridor neck
    #    excludes a radius-5 circle on nav_grid==0, forcing bridge_disconnected_fog to switch to the alternate neck.
    nav = np.zeros((60, 80), np.uint8)
    nav[40:55, 5:75] = 1   # bottom continent
    nav[5:20, 5:75] = 1    # top island
    rch = nav.copy()
    rch[40:55, 5:75] = 2
    bar = np.ones((60, 80), np.uint8)
    bar[40:55, 5:75] = 0
    bar[5:20, 5:75] = 0
    bar[20:40, 12:21] = 0  # left 9-cell corridor neck
    bar[20:40, 58:67] = 0  # right 9-cell corridor neck
    bkd = np.zeros((60, 80), np.uint8)
    bkd[30, 16] = 1        # single-cell baked block at center of 9-cell left neck (gap <= 4 cells each side)
    fg = np.zeros((60, 80), np.uint8)
    fg[10, 40] = 255
    bridged = tab_atlas.bridge_disconnected_fog(nav, rch, bar, bkd, fg, [], 0, 0)
    assert bridged is not None
    assert not bridged[30, 12:21].any() and bridged[30, 58:67].any()


def test_tab_atlas_near_confirmed_block_never_floods_zeros_or_picks_origin_corner(monkeypatch):
    import cv2
    from play_runtime import tab_atlas

    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **k: None)
    atlas = tab_atlas.TabAtlas()
    walls = np.zeros((240, 260), np.uint8)
    cv2.rectangle(walls, (20, 20), (240, 220), 255, 3)
    fog_roi = np.zeros_like(walls)
    cv2.line(fog_roi, (200, 80), (200, 160), 255, 4)
    assert atlas.observe(walls, (80, 120), None, 1.0, fog=fog_roi)
    l, t, _, _ = atlas.bounds
    cx, cy = atlas.position
    # Confirmed block at ~9.5px from player position previously cleared free[sy, sx]=0,
    # causing floodFill to flood all 0s and minMaxLoc to pick (0, 0) == (l+2, t+2).
    atlas.blocks = [((cx - 7, cy - 7), 100.0, True)]
    atlas.plan(2.0, bot._trace_grid_path)
    assert atlas.goal is not None
    assert atlas.goal != (l + 2, t + 2)
    assert atlas.goal[0] > cx + 40
    assert atlas.path


def test_tab_atlas_suppresses_enclosed_donut_hole_void_and_routes_around_loop(monkeypatch):
    import cv2
    from play_runtime import tab_atlas

    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **k: None)

    # Donut-shaped corridor loop (outer box 40..360 x 40..280, inner cliff 100..300 x 100..220)
    # with fog on the NW side (68, 70..110) and player at bottom-center (200, 250).
    # Even with small wall breaks on the inner cliff wall, the enclosed central void must be excluded
    # so the path follows the corridor loop instead of cutting through the central dark cliff.
    for break_inner_wall, brazier_only in ((False, False), (True, False), (True, True)):
        atlas = tab_atlas.TabAtlas()
        walls = np.zeros((320, 400), np.uint8)
        cv2.rectangle(walls, (40, 40), (360, 280), 255, 3)
        cv2.rectangle(walls, (100, 100), (300, 220), 255, 3)
        if break_inner_wall:
            cv2.line(walls, (186, 220), (214, 220), 0, 5)  # 28px break near bottom inner cliff wall

        fog_roi = np.zeros_like(walls)
        if not brazier_only:
            cv2.line(fog_roi, (68, 60), (68, 110), 255, 4)
        # In-world background orange brazier/torch sitting inside / near inner rim of central donut cliff
        cv2.circle(fog_roi, (205, 165), 10, 255, -1)

        for t in range(1, 5):
            assert atlas.observe(walls, (200, 250), None, float(t), fog=fog_roi)
        l, t_b, _, _ = atlas.bounds
        # Mark bottom & right corridor visited so it prefers routing through the remaining corridor,
        # without ever cutting into the central enclosed cliff (x=120..280, y=120..200) or targeting the brazier.
        atlas.trail[t_b + 230:t_b + 270, l + 160:l + 340] = 255
        atlas.plan(5.0, bot._trace_grid_path)
        assert atlas.goal is not None and atlas.path
        assert not any(l + 115 <= px <= l + 285 and t_b + 115 <= py <= t_b + 205 for px, py in atlas.path)


def test_tab_atlas_bridges_fogless_unvisited_continent_across_thin_choke_and_pinched_neck(monkeypatch):
    import cv2
    from play_runtime import tab_atlas

    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **k: None)

    # 1) No fog anywhere (fog == 0), narrow 8px choke separates explored lower room from unvisited upper continent.
    #    Even with small unvisited corners left in lower room, thin_free unlocks and prioritizes the upper continent.
    atlas = tab_atlas.TabAtlas()
    walls = np.zeros((300, 340), np.uint8)
    cv2.rectangle(walls, (20, 20), (320, 280), 255, 3)
    cv2.line(walls, (20, 150), (166, 150), 255, 2)
    cv2.line(walls, (174, 150), (320, 150), 255, 2)  # 8px choke at x=166..174
    assert atlas.observe(walls, (170, 215), None, 1.0, fog=np.zeros_like(walls))
    l, t_b, _, _ = atlas.bounds
    cx, cy = atlas.position
    atlas.trail[cy - 45:cy + 45, cx - 125:cx + 125] = 255
    atlas.plan(2.0, bot._trace_grid_path)
    assert atlas.goal is not None and atlas.goal[1] < t_b + 145
    assert atlas.path and atlas.path[-1][1] < t_b + 145

    # Active goal on the fogless upper continent stays routable on the next frame.
    prev_goal = atlas.goal
    atlas.frames += 1
    atlas.plan(3.0, bot._trace_grid_path)
    assert atlas.goal == prev_goal and atlas.path

    # 2) No fog anywhere, corridor-supported pinched 2px neck seals the bridge between lower and upper continents.
    #    bridge_disconnected_fog opens the pinched neck (unless blocked by baked_walls).
    atlas2 = tab_atlas.TabAtlas()
    w2 = np.zeros((300, 340), np.uint8)
    cv2.rectangle(w2, (20, 20), (320, 120), 255, 3)
    cv2.rectangle(w2, (20, 180), (320, 280), 255, 3)
    cv2.line(w2, (130, 120), (130, 180), 255, 3)
    cv2.line(w2, (210, 120), (210, 180), 255, 3)
    cv2.line(w2, (134, 120), (206, 120), 0, 5)
    cv2.line(w2, (134, 180), (206, 180), 0, 5)
    cv2.line(w2, (130, 150), (210, 150), 255, 2)  # pinched 2px corridor neck barrier
    assert atlas2.observe(w2, (170, 230), None, 1.0, fog=np.zeros_like(w2))
    l2, t2, _, _ = atlas2.bounds
    cx2, cy2 = atlas2.position
    atlas2.trail[cy2 - 35:cy2 + 35, cx2 - 120:cx2 + 120] = 255
    atlas2.plan(2.0, bot._trace_grid_path)
    assert atlas2.goal is not None and atlas2.goal[1] < t2 + 125
    assert atlas2.path and atlas2.path[-1][1] < t2 + 125


def test_tab_atlas_retires_pacing_stall_seals_baked_gaps_and_extend_move_caps_at_goal(monkeypatch):
    import cv2, math
    from types import SimpleNamespace
    from play_runtime import tab_atlas

    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **k: None)

    # 1) Pacing +/-20px back and forth without reducing goal distance retires stalled goal after 24s.
    atlas = tab_atlas.TabAtlas()
    walls = np.zeros((240, 260), np.uint8)
    cv2.rectangle(walls, (16, 16), (244, 224), 255, 3)
    assert atlas.observe(walls, (100, 120), None, 1.0)
    l, t_b, _, _ = atlas.bounds
    cx, cy = atlas.position
    stuck_goal = (cx + 80, cy)
    atlas.set_destination(stuck_goal, 10.0, "frontier")
    for sec in range(26):
        atlas.position = (cx + (20 if sec % 2 else 0), cy)
        atlas.observe_execution(11.0 + sec, True, True)
    assert atlas.goal is None
    assert any(pt == stuck_goal for pt, _ in atlas.failed_branches)
    assert any(pt == stuck_goal for pt, _ in atlas.avoid)

    # 2) Adjacent baked_walls segments separated by a 1-cell gap seal via MORPH_CLOSE(5,5).
    atlas2 = tab_atlas.TabAtlas()
    assert atlas2.observe(walls, (100, 120), None, 1.0)
    l2, t2, _, _ = atlas2.bounds
    cv2.line(atlas2.baked_walls, (l2 + 140, t2 + 16), (l2 + 140, t2 + 114), 255, 4)
    cv2.line(atlas2.baked_walls, (l2 + 140, t2 + 124), (l2 + 140, t2 + 224), 255, 4)  # 10px (~2.5-cell) gap
    atlas2.plan(2.0, bot._trace_grid_path)
    assert atlas2.goal is not None and atlas2.goal[0] < l2 + 140

    # 3) extend_move never extrapolates past route[-1] (GOAL) when atlasPath is short.
    nav = dict(
        originImg=(480, 270),
        goalKind="corridor",
        atlasGuidance=True,
        atlasPath=[(480, 270), (492, 260)],  # dist~15.6px * 12.5 = 195px screen limit
    )
    a = SimpleNamespace(navigation=nav, hazards=[], patterns=[], boxes=[])
    img = np.zeros((576, 960, 3), np.uint8)
    monkeypatch.setattr(bot, "ground_label_at", lambda f, p: False)
    monkeypatch.setattr(bot, "safe_move_point", lambda a_, p: True)
    ext = bot.extend_move(img, a, (550, 212))
    assert math.hypot(ext[0] - 480, ext[1] - 270) <= 200


def test_thick_orange_effect_blob_removed_and_unvisited_continent_runs_despite_unreachable_fog(monkeypatch):
    import cv2
    from play_runtime import tab_atlas

    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **k: None)

    # 1) extract_tab_fog_bgr preserves thin 3px Tab fog stroke and drops thick boss-fire orange blob.
    hsv = np.full((576, 960, 3), (130, 20, 30), np.uint8)
    cv2.line(hsv, (460, 240), (520, 240), (102, 125, 165), 3)  # real thin Tab fog line
    cv2.circle(hsv, (340, 260), 16, (102, 165, 200), -1)        # thick boss fire blob (dt >= 4.2px)
    fog_px = bot.extract_tab_fog_bgr(hsv, 960)
    assert cv2.countNonZero(fog_px[234:246, 455:525]) > 0
    assert cv2.countNonZero(fog_px[240:280, 320:360]) == 0

    # 2) TabAtlas.plan strips thick (dt_cl >= 2.25) orange blob AND still falls back to _unvisited_continents
    #    even when a disconnected unreachable small fog speck exists elsewhere.
    atlas = tab_atlas.TabAtlas()
    w_img = np.zeros((380, 440), np.uint8)
    cv2.rectangle(w_img, (30, 270), (350, 350), 255, 3)   # South visited room
    cv2.rectangle(w_img, (30, 110), (350, 190), 255, 3)   # North unvisited corridor continent (zero fog)
    cv2.line(w_img, (130, 190), (130, 270), 255, 3)
    cv2.line(w_img, (210, 190), (210, 270), 255, 3)
    cv2.line(w_img, (134, 190), (206, 190), 0, 5)
    cv2.line(w_img, (134, 270), (206, 270), 0, 5)
    cv2.line(w_img, (130, 230), (210, 230), 255, 2)       # pinched archway barrier
    # Small unreachable orange noise speck far in exterior void + thick fire blob on the left
    fog_roi = np.zeros_like(w_img)
    cv2.circle(fog_roi, (70, 230), 16, 255, -1)           # thick blob in exterior (must be filtered)
    fog_roi[30:36, 410:416] = 255                         # tiny isolated speck far outside walls (>17 cells away)
    assert atlas.observe(w_img, (170, 310), None, 1.0, fog=fog_roi)
    l, t_b, _, _ = atlas.bounds
    cx, cy = atlas.position
    atlas.trail[cy - 35:cy + 35, cx - 150:cx + 170] = 255
    atlas.plan(2.0, bot._trace_grid_path)
    assert atlas.goal is not None and atlas.goal[1] < t_b + 225
    assert atlas.path and atlas.path[-1][1] < t_b + 225

    # 3) _apply_nav_atlas masks combat boxes/effects out of fogMaskRoi (and large effects/bosses out of walls) before map_frame.
    vis = bot.ReflexVision()
    try:
        captured = {}
        monkeypatch.setattr(vis, "map_frame", lambda w_m, origin, shift, now, fog_m: captured.update(w=w_m.copy(), f=fog_m.copy()) or False)
        roi_fog = np.zeros((100, 100), np.uint8)
        roi_fog[20:40, 20:40] = 255
        roi_walls = np.zeros((100, 100), np.uint8)
        roi_walls[20:40, 20:40] = 200
        nav = dict(
            zone="모래에 휩쓸린 습지",
            renderInfo=dict(usedTabRidge=True, fogMaskRoi=roi_fog, wallMaskRoi=roi_walls),
        )
        nav["_atlasCtx"] = (roi_walls, 50, 50, 100, 100)
        vis._apply_nav_atlas(nav, {"goalText": ""}, 1.0, combat_items=[{"x": 115, "y": 115, "w": 30, "h": 30, "kind": "aoe"}])
        assert cv2.countNonZero(captured["f"]) == 0
        assert cv2.countNonZero(captured["w"]) == 0
    finally:
        vis.close()


def test_tab_atlas_prioritizes_large_unvisited_continent_over_residual_fog_and_keeps_move_on_path_and_skips_shaky_loot(tmp_path, monkeypatch):
    import cv2
    import time
    import threading
    from types import SimpleNamespace
    from unittest.mock import Mock
    from play_runtime import tab_atlas, computer

    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **k: None)

    # 1) Even when a small reachable residual fog speck (< 45 fog_band cells) remains in an explored East branch,
    #    TabAtlas concurrently evaluates _unvisited_continents(), bridges a multi-cell pinched archway (up to 9 cells),
    #    and prioritizes the large unvisited NW plaza continent (area >= 180 -> bonus 24..32) without crossing outside void.
    atlas = tab_atlas.TabAtlas()
    w_img = np.zeros((420, 520), np.uint8)
    # Explored South-East corridor (x=180..480, y=280..380)
    cv2.rectangle(w_img, (180, 280), (480, 380), 255, 3)
    # Large unvisited North-West plaza continent (x=30..230, y=30..180 -> > 200 grid cells, zero fog)
    cv2.rectangle(w_img, (30, 30), (230, 180), 255, 3)
    # Narrow archway bridge connecting (180..224, 180..280) with a thicker 16px (4-5 grid cell) pinched arch shadow
    cv2.line(w_img, (180, 180), (180, 280), 255, 3)
    cv2.line(w_img, (224, 180), (224, 280), 255, 3)
    cv2.line(w_img, (184, 180), (220, 180), 0, 5)
    cv2.line(w_img, (184, 280), (220, 280), 0, 5)
    cv2.rectangle(w_img, (180, 222), (224, 238), 255, -1)  # 16px (~5 grid cells) thick pinched arch shadow

    # Small reachable residual fog speck in the far East corner of explored corridor
    fog_roi = np.zeros_like(w_img)
    fog_roi[326:332, 464:470] = 255

    assert atlas.observe(w_img, (230, 330), None, 1.0, fog=fog_roi)
    l, t_b, _, _ = atlas.bounds
    cx, cy = atlas.position
    atlas.trail[t_b + 286:t_b + 374, l + 186:l + 448] = 255
    atlas.plan(2.0, bot._trace_grid_path)
    assert atlas.goal is not None
    # Must choose the NW plaza continent (y < t_b + 180), NOT backtrack East to the tiny fog speck (x > l + 440)!
    assert atlas.goal[1] < t_b + 180 and atlas.goal[0] < l + 235
    assert atlas.path and atlas.path[-1][1] < t_b + 180
    # Path must pass through the archway corridor (x >= l + 172), never across exterior void (x < l + 165, y > t_b + 190).
    assert not any((px - l) < 165 and (py - t_b) > 190 for px, py in atlas.path)

    # 2) ReflexVision.explore_point keeps MOVE on the PATH corridor when detouring around an immediate obstacle,
    #    and never leaves a stale NE PATH/GOAL drawn when bypassing!
    vis = bot.ReflexVision()
    try:
        walls = np.zeros((576, 960), np.uint8)
        # Wall separating NE path corridor from an unrelated NW pocket across the wall
        cv2.line(walls, (452, 120), (452, 310), 255, 3)
        cv2.line(walls, (476, 268), (520, 268), 255, 3)  # blocks direct NE ray slightly so direct ahead[] fails
        route = [(480, 288)] + [(480 + i * 4, 288 - i * 3) for i in range(1, 16)]
        grid = np.zeros((144, 240), np.uint8)
        nav = dict(
            originImg=(480, 288),
            moveImg=(320, 140),  # stale opposing NW moveImg across the wall
            goalKind="corridor",
            atlasPath=route,
            destinationActive=True,
            revisiting=False,
            renderInfo=dict(
                usedTabRidge=True,
                roiRect=(0, 0, 960, 576),
                wallMaskRoi=walls,
                wallGrid=grid,
                movementGrid=grid,
            ),
        )
        zero = np.zeros((576, 960), np.uint8)
        zones = SimpleNamespace(forbidden=zero.copy(), waypoint_mask=zero.copy(), transit_blocked=zero.copy(), forest_checkpoint=None)
        analysis = SimpleNamespace(
            hsv=np.full((576, 960, 3), 120, np.uint8),
            zones=zones,
            navigation=nav,
            hazards=[],
            patterns=[],
            boxes=[],
        )
        pt = vis.explore_point(analysis, 10.0)
        assert pt is None or pt[0] > 480

        # When stuck_count >= 4 + revisiting + route_dir blocked triggers bypass, stale NE pathImg/goalImg are cleared to match bypass move!
        nav.pop("atlasGuidance", None)
        nav.pop("directRoute", None)
        vis.stuck_count = 5
        vis.blocked_until[1] = 100.0
        nav["revisiting"] = True
        nav["pathImg"] = list(route)
        nav["goalImg"] = route[-1]
        bpt = vis.explore_point(analysis, 10.0)
        if bpt is not None:
            assert "atlasGuidance" not in nav
            assert nav.get("goalImg") is None
            assert nav["pathImg"][0] == (480, 288) and len(nav["pathImg"]) == 2
    finally:
        vis.close()

    # 3) GameComputer.pick does NOT open inventory (read_bag) before clicking when baseline exists,
    #    preserves refresh_bag=False on failed unclicked pickup, and cools down shaky failed labels for ~10s during motion/combat.
    monkeypatch.setattr(computer, "log_event", lambda *a, **k: None)
    (tmp_path / "reflex_bot_status.json").write_text('{"mode":"MOVE","detectedMonsters":0,"lastBgShiftPx":14.5}', encoding="utf-8")
    app = computer.GameComputer(tmp_path, threading.Event())
    app.gear_reference = np.zeros((576, 960, 3), np.uint8)
    app.bag_checked_at = 0.0  # > 15s old!
    app.refresh_bag = False
    app.stop.wait = lambda _: False
    frame = np.full((576, 960, 3), 30, np.uint8)
    cv2.rectangle(frame, (300, 220), (384, 236), (12, 55, 70), -1)
    cv2.putText(frame, "RARE BOW", (305, 232), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 235, 255), 1)
    box = (300, 220, 84, 16)
    app.cards = {"r1": box}
    app.image = frame.copy()
    app.until = time.monotonic() + 10.0
    app.read_bag = Mock()
    # Label moved/blurred away on capture -> ok: False, clicked: undefined/False
    app.capture = Mock(return_value=({}, np.full_like(frame, 30)))
    app.safe_field = lambda f: True
    res = app.pick("r1", "rare", time.monotonic())
    assert res["ok"] is False and not res.get("clicked")
    app.read_bag.assert_not_called()
    assert app.refresh_bag is False
    # Same shaky label coordinate is suppressed during cooldown on immediate re-offer
    monkeypatch.setattr(computer, "find_labels", lambda f: [box])
    app.next_scan = 0.0
    assert app.offer(frame, time.monotonic()) == {}


def test_faded_walls_multihop_continent_chain_follow_none_guard_and_camp_portal_backoff(tmp_path, monkeypatch):
    import cv2
    import threading
    from unittest.mock import Mock
    import ui_header_detector as ui
    from play_runtime import tab_atlas, computer, panels

    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **k: None)
    monkeypatch.setattr(computer, "log_event", lambda *a, **k: None)

    # 1) Faded walls (wall_val = 58 after observe() decay over 40+ frames) do NOT evaporate under 4x4 downsampling,
    #    and multi-hop chained unvisited continents (hop 1 -> hop 2 -> large plaza) sum connected component area
    #    so the multi-archway NW chain beats an isolated dead-end pocket without crossing exterior void.
    atlas = tab_atlas.TabAtlas()
    w_img = np.zeros((560, 620), np.uint8)
    # Explored South-East corridor (x=280..580, y=420..520)
    cv2.rectangle(w_img, (280, 420), (580, 520), 255, 2)
    # Isolated small East dead-end pocket (x=470..560, y=280..360 -> ~360 grid cells total, single hop)
    cv2.rectangle(w_img, (470, 280), (560, 360), 255, 2)
    cv2.line(w_img, (500, 360), (500, 420), 255, 2)
    cv2.line(w_img, (532, 360), (532, 420), 255, 2)
    cv2.line(w_img, (504, 360), (528, 360), 0, 5)
    cv2.line(w_img, (504, 420), (528, 420), 0, 5)
    cv2.rectangle(w_img, (500, 386), (532, 396), 255, -1)  # 10px pinch

    # Multi-hop NW archway chain:
    # Room 1 (x=220..320, y=290..360) -> Room 2 (x=150..240, y=180..245) -> Giant Ziggurat Plaza (x=24..220, y=24..140)
    cv2.rectangle(w_img, (220, 290), (320, 360), 255, 2)
    cv2.line(w_img, (280, 360), (280, 420), 255, 2)
    cv2.line(w_img, (316, 360), (316, 420), 255, 2)
    cv2.line(w_img, (284, 360), (312, 360), 0, 5)
    cv2.line(w_img, (284, 420), (312, 420), 0, 5)
    cv2.rectangle(w_img, (280, 384), (316, 396), 255, -1)  # Arch 1 pinch

    cv2.rectangle(w_img, (150, 180), (240, 245), 255, 2)
    cv2.line(w_img, (216, 245), (216, 290), 255, 2)
    cv2.line(w_img, (248, 245), (248, 290), 255, 2)
    cv2.line(w_img, (220, 245), (244, 245), 0, 5)
    cv2.line(w_img, (220, 290), (244, 290), 0, 5)
    cv2.rectangle(w_img, (216, 262), (248, 274), 255, -1)  # Arch 2 pinch

    cv2.rectangle(w_img, (24, 24), (220, 140), 255, 2)
    cv2.line(w_img, (156, 140), (156, 180), 255, 2)
    cv2.line(w_img, (188, 140), (188, 180), 255, 2)
    cv2.line(w_img, (160, 140), (184, 140), 0, 5)
    cv2.line(w_img, (160, 180), (184, 180), 0, 5)
    cv2.rectangle(w_img, (156, 154), (188, 166), 255, -1)  # Arch 3 pinch

    assert atlas.observe(w_img, (320, 470), None, 1.0, fog=np.zeros_like(w_img))
    # Simulate 40 frames of movement so wall threshold reaches 55 while decayed walls stay at 58!
    atlas.frames = 40
    atlas.walls = (atlas.walls > 0).astype(np.uint8) * 58
    l, t_b, _, _ = atlas.bounds
    atlas.trail[t_b + 426:t_b + 514, l + 286:l + 574] = 255
    atlas.plan(2.0, bot._trace_grid_path)
    assert atlas.goal is not None and len(atlas.path) > 15
    # Must select the NW multi-hop chain (x < l + 325, y < t_b + 365), NOT the isolated East pocket (x > l + 465)!
    assert atlas.goal[0] < l + 325 and atlas.goal[1] < t_b + 365
    # Next frame active-goal follow must also keep tracing through the multi-hop chain without dropping the goal!
    atlas.frames += 1
    atlas.replan()
    atlas.plan(3.0, bot._trace_grid_path)
    assert atlas.goal is not None and len(atlas.path) > 15

    # 2) TabAtlas.follow() defensive guards never raise TypeError when goal/position/free/trace outputs are None or OOB.
    grid = np.ones((20, 20), np.uint8)
    atlas.goal = None
    atlas.follow(grid, (5, 5), 0, 0, lambda *a: None, 4.0)
    assert atlas.path == []
    atlas.goal = (40, 40)
    atlas.follow(grid, (5, 5), 0, 0, lambda *a: [None, (5, 5), (6, 5), (7, 5), (8, 5)], 4.0)
    assert len(atlas.path) == 4
    atlas.goal = (9999, 9999)  # Out of bounds -> cleanly marks unreachable without exception
    atlas.follow(grid, (5, 5), 0, 0, lambda *a: None, 5.0)
    assert atlas.goal is None

    # 3) GameComputer Marsh starting camp portal/stash loop prevention:
    #    - When identify & open_vendor were both skipped in camp and open_stash is absent, fails fast (>=2)
    #      with a 420s portal backoff, and transitions directly to "return" if the return portal is visible!
    #    - Resets portal_retry_at immediately when currentZone changes to a newly entered zone (e.g. "지구라트 야영지").
    app = computer.GameComputer(tmp_path, threading.Event())
    app.safe_field = lambda f: True
    app.origin = "모래에 휩쓸린 습지"
    app.in_camp = True
    app.identify_approached = True
    app.vendor_approached = True
    app.storage = "open_stash"
    app.failures = 2
    app.next_service = 0.0
    monkeypatch.setattr(ui, "detect_ui_headers", lambda _: ui.UiHeaderState(set()))
    monkeypatch.setattr(panels, "service_label", lambda frame, action, zone=None: (560, 180) if action == "return" else None)
    f_camp = np.zeros((576, 960, 3), np.uint8)
    assert app.service_prompt(f_camp, 100.0, "모래에 휩쓸린 습지") is None
    assert app.storage == "return" and app.camp_return_tried is True
    assert app.portal_retry_at >= 520.0 and app.check_bag_after >= 520.0
    assert app.portal_backoff_zone == "모래에 휩쓸린 습지"

    # Zone change to "지구라트 야영지" immediately clears portal_retry_at backoff!
    app.gear_reference = np.full((576, 960, 3), 100, np.uint8)
    monkeypatch.setattr(computer, "bag_mask", lambda _: np.ones((5, 12), bool))
    monkeypatch.setattr(computer, "find_poe2_log_path", lambda: None)
    monkeypatch.setattr(computer, "read_latest_zone_from_log", lambda _: "지구라트 야영지")
    monkeypatch.setattr(computer.time, "monotonic", lambda: 150.0)
    app.storage = None
    app.begin_storage(True)
    assert app.portal_retry_at == 0.0 and app.portal_backoff_zone is None
    assert app.storage == "identify"


def test_deadend_circular_arena_detours_via_real_corridor_to_distant_exit_fog_and_clicks_ziggurat_exit(monkeypatch):
    import cv2
    from types import SimpleNamespace
    from play_runtime import tab_atlas

    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **k: None)

    # 1) Dead-end circular arena adjacent to a large central cliff/forest donut void and an open northern exterior cliff:
    #    TabAtlas must NEVER jump across the northern exterior cliff or central donut void, and MUST route out the SE arena
    #    bridge, around the South-West walled corridor chain, up into the NW plaza and top-left orange exit fog!
    atlas = tab_atlas.TabAtlas()
    w_img = np.zeros((460, 560), np.uint8)
    # NW Ziggurat plaza (x=20..180, y=40..180) + top exit staircase (x=68..104, y=10..40)
    cv2.rectangle(w_img, (20, 40), (180, 180), 255, 2)
    cv2.rectangle(w_img, (68, 10), (104, 40), 255, 2)
    cv2.line(w_img, (74, 40), (98, 40), 0, 5)
    cv2.rectangle(w_img, (68, 22), (104, 30), 255, -1)  # pinched exit stair neck

    # West corridor (x=60..112, y=180..380) + South corridor (x=60..460, y=380..432) + East corridor (x=412..460, y=210..432)
    cv2.rectangle(w_img, (60, 180), (112, 380), 255, 2)
    cv2.line(w_img, (66, 180), (106, 180), 0, 5)
    cv2.rectangle(w_img, (60, 220), (112, 232), 255, -1)  # West bridge pinch
    cv2.rectangle(w_img, (60, 380), (460, 432), 255, 2)
    cv2.line(w_img, (66, 380), (106, 380), 0, 5)
    cv2.rectangle(w_img, (250, 380), (262, 432), 255, -1)  # South corridor pinch
    cv2.rectangle(w_img, (412, 210), (460, 432), 255, 2)
    cv2.line(w_img, (418, 380), (454, 380), 0, 5)

    # Dead-end circular ritual arena at (x=290..385, y=170..275), connected ONLY to East corridor via SE bridge (x=385..412, y=230..265).
    # Its West/NW wall is open/broken toward the central donut void (x=115..410, y=185..375), while baked_walls seal its immediate West!
    cv2.line(w_img, (315, 170), (385, 170), 255, 2)
    cv2.line(w_img, (385, 170), (385, 230), 255, 2)
    cv2.line(w_img, (385, 265), (385, 275), 255, 2)
    cv2.line(w_img, (320, 275), (385, 275), 255, 2)
    cv2.line(w_img, (385, 230), (412, 230), 255, 2)
    cv2.line(w_img, (385, 265), (412, 265), 255, 2)
    cv2.line(w_img, (412, 235), (412, 260), 0, 5)

    fog_roi = np.zeros_like(w_img)
    fog_roi[12:20, 74:98] = 255       # Real distant Ziggurat exit fog at top-left!
    fog_roi[188:194, 355:365] = 255   # Small local fog speck inside circular arena

    assert atlas.observe(w_img, (345, 252), None, 1.0, fog=fog_roi)
    atlas.frames = 40
    atlas.walls = (atlas.walls > 0).astype(np.uint8) * 58
    l, t_b, _, _ = atlas.bounds
    # Red baked wall sealing West side of arena where player collided
    cv2.rectangle(atlas.baked_walls, (l + 285, t_b + 195), (l + 325, t_b + 275), 255, -1)
    cv2.circle(atlas.trail, atlas.position, 16, 255, -1)

    atlas.plan(2.0, bot._trace_grid_path)
    assert atlas.goal is not None and len(atlas.path) > 100
    # Must select the top-left Ziggurat exit fog / NW plaza (x < l + 180, y < t_b + 180)!
    assert atlas.goal[0] < l + 180 and atlas.goal[1] < t_b + 180
    # Every point of the path must avoid the central trapped forest void (x in 135..275, y in 200..360)!
    assert not any((l + 135 <= px <= l + 275 and t_b + 200 <= py <= t_b + 360) for px, py in atlas.path)
    # Active goal follow on next frame preserves the multi-hop route!
    atlas.frames += 1
    atlas.replan()
    atlas.plan(3.0, bot._trace_grid_path)
    assert atlas.goal is not None and len(atlas.path) > 100

    # 2) explore_point stops directRoute lookahead before wallMaskRoi barriers instead of shortcutting across walls.
    vis = bot.ReflexVision()
    try:
        w_mask = np.zeros((576, 960), np.uint8)
        cv2.line(w_mask, (420, 250), (540, 250), 255, 4)  # Wall directly North of origin (480, 288)
        # L-shaped route going East first (480,288)->(560,288), then North around the wall (560,220)->(480,220)
        route = [(480, 288), (500, 288), (530, 288), (560, 288), (560, 250), (560, 220), (480, 220)]
        nav = {
            "moveImg": (540, 288),
            "goalKind": "corridor",
            "originImg": (480, 288),
            "atlasPath": route,
            "destinationActive": True,
            "revisiting": False,
            "renderInfo": {"usedTabRidge": True, "roiRect": (0, 0, 960, 576), "wallGrid": np.zeros((144, 240), np.uint8), "wallMaskRoi": w_mask},
        }
        analysis = SimpleNamespace(
            navigation=nav,
            patterns=[],
            hazards=[],
            boxes=[],
            hsv=np.zeros((576, 960, 3), np.uint8),
            zones=SimpleNamespace(forbidden=np.zeros((576, 960), bool), transit_blocked=np.zeros((576, 960), np.uint8), waypoint_mask=None),
        )
        pt = vis.explore_point(analysis, 10.0)
        assert pt is not None
        # Must move East along the first clear leg (pt[0] > 520), NOT shortcut straight North across the wall at x=480!
        assert pt[0] > 520
    finally:
        vis.close()

    # 3) quest_exit & classify_label_target recognize minor OCR variations ("지구라트 야영지" / "지구라트 야영치")
    #    near the top-left world border and ignore simultaneous right-side quest tracker HUD labels!
    profile = build_goal_profile("모래에 휩쓸린 습지", "지구라트 찾기")
    assert classify_label_target("지구라트 야영치", profile) == "goal"
    assert classify_label_target("지구라트 야영지 찾기", profile) == "neutral"
    gate_img = np.full((576, 960, 3), 110, np.uint8)
    cv2.rectangle(gate_img, (72, 48), (188, 70), (16, 16, 16), -1)
    cv2.putText(gate_img, "ZIGGURAT", (82, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (225, 210, 175), 1, cv2.LINE_AA)
    hsv = cv2.cvtColor(gate_img, cv2.COLOR_BGR2HSV)
    goal_multi = dict(
        currentZone="모래에 휩쓸린 습지",
        goalProfile=profile,
        goalPoints=[(820, 140, "지구라트 야영지"), (130, 59, "지구라트 야영치")],
    )
    assert bot.quest_exit(gate_img, hsv, goal_multi) == (130, 59, "지구라트 야영치")


def test_multihop_bridged_goal_persists_across_follow_frames_and_recovers_sole_narrow_throat_baked_wall(monkeypatch):
    import cv2
    from types import SimpleNamespace
    from play_runtime import tab_atlas

    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **k: None)

    # 1) A multi-hop pinched-archway destination to a large unvisited NW plaza + exit fog must:
    #    - NOT be severed by MORPH_ELLIPSE(9,9) ext_void when flanked by narrow parallel bridge walls (sup_bridge),
    #    - Recover across a stale handrail baked_wall when that narrow 2-walled archway is the SOLE throat to a >=120-cell continent,
    #    - Stay continuously routable (path_len > 0, temporary_barrier == False, failed_frames == set()) across 6+ consecutive follow() frames!
    atlas = tab_atlas.TabAtlas()
    w_img = np.zeros((420, 520), np.uint8)
    # Explored SE loop with an enclosed central donut cliff (x=220..420, y=220..340) so donut/ext_void suppression is active!
    cv2.rectangle(w_img, (180, 180), (470, 390), 255, 2)
    cv2.rectangle(w_img, (240, 230), (410, 340), 255, 2)  # central enclosed donut cliff
    # Narrow 16px-wide West bridge (x=152..168, y=135..195) -> intermediate arch island (x=125..185, y=95..140) -> giant NW plaza (x=16..180, y=16..78)
    cv2.line(w_img, (152, 135), (152, 185), 255, 2)
    cv2.line(w_img, (168, 135), (168, 185), 255, 2)
    cv2.line(w_img, (155, 180), (165, 180), 0, 5)
    cv2.rectangle(w_img, (125, 95), (185, 140), 255, 2)
    cv2.line(w_img, (155, 140), (165, 140), 0, 5)
    cv2.line(w_img, (142, 74), (142, 98), 255, 2)
    cv2.line(w_img, (158, 74), (158, 98), 255, 2)
    cv2.rectangle(w_img, (142, 83), (158, 90), 255, -1)  # pinched arch 2
    cv2.rectangle(w_img, (16, 16), (180, 78), 255, 2)

    fog_roi = np.zeros_like(w_img)
    fog_roi[22:30, 24:48] = 255  # NW Ziggurat exit fog

    assert atlas.observe(w_img, (210, 365), None, 1.0, fog=fog_roi)
    atlas.frames = 60
    atlas.walls = (atlas.walls > 0).astype(np.uint8) * 58
    l, t_b, _, _ = atlas.bounds
    # Mark SE corridor loop explored
    atlas.trail[t_b + 186:t_b + 224, l + 186:l + 464] = 255
    atlas.trail[t_b + 346:t_b + 384, l + 186:l + 464] = 255
    atlas.trail[t_b + 186:t_b + 384, l + 186:l + 234] = 255
    atlas.trail[t_b + 186:t_b + 384, l + 416:l + 464] = 255

    # Paint a false-positive handrail baked_wall bar right across the narrow 16px sole West bridge throat!
    cv2.line(atlas.baked_walls, (l + 151, t_b + 162), (l + 169, t_b + 162), 255, 3)

    atlas.plan(2.0, bot._trace_grid_path)
    assert atlas.goal is not None
    initial_goal = atlas.goal
    # Must select the NW Ziggurat exit fog / NW plaza (x < l + 180, y < t_b + 80)!
    assert initial_goal[0] < l + 180 and initial_goal[1] < t_b + 80
    assert len(atlas.path) > 40 and not atlas.temporary_barrier

    # Across 6 consecutive active-goal follow() frames, goal MUST never drop as "unreachable"!
    for step in range(3, 9):
        atlas.frames += 1
        atlas.replan()
        atlas.plan(float(step), bot._trace_grid_path)
        assert atlas.goal == initial_goal
        assert len(atlas.path) > 40
        assert not atlas.temporary_barrier
        assert not atlas.failed_frames

    # 2) Narrow corridor throat requires 3 total hits (2 prior hits) before painting permanent baked_walls,
    #    while still confirming short-term blocks on the 2nd hit.
    throat_atlas = tab_atlas.TabAtlas()
    tw = np.zeros((160, 160), np.uint8)
    cv2.rectangle(tw, (16, 16), (144, 144), 255, 2)
    cv2.line(tw, (72, 40), (72, 120), 255, 2)
    cv2.line(tw, (88, 40), (88, 120), 255, 2)  # 16px narrow corridor throat
    assert throat_atlas.observe(tw, (80, 100), None, 1.0)
    ox_t, oy_t = throat_atlas.position
    throat_atlas.record_obstruction((ox_t, oy_t), (0, -60), 2.0)
    throat_atlas.record_obstruction((ox_t, oy_t), (0, -60), 3.0)
    assert throat_atlas.blocks[-1][2] is True
    assert cv2.countNonZero(throat_atlas.baked_walls) == 0  # Protected on 2nd hit inside narrow throat!
    throat_atlas.record_obstruction((ox_t, oy_t), (0, -60), 4.0)
    assert cv2.countNonZero(throat_atlas.baked_walls) > 0   # Painted only after 3rd repeated hit!

    # 3) explore_point stops lookahead at a pre-bridge turn/choke waypoint so the character aligns to the bridge centerline
    #    instead of clicking diagonally across the bridge handrail, and quest_exit accepts far-left / lower-right world exits.
    vis = bot.ReflexVision()
    try:
        w_mask = np.zeros((576, 960), np.uint8)
        # Route approaches NE from (480, 288) to pre-bridge mouth (500, 276), then turns sharply NW into a narrow bridge (488, 252)
        route = [(480, 288), (490, 282), (500, 276), (494, 264), (488, 252), (482, 240)]
        nav = {
            "moveImg": (510, 270),
            "goalKind": "corridor",
            "originImg": (480, 288),
            "atlasPath": route,
            "destinationActive": True,
            "revisiting": False,
            "renderInfo": {"usedTabRidge": True, "roiRect": (0, 0, 960, 576), "wallGrid": np.zeros((144, 240), np.uint8), "wallMaskRoi": w_mask},
        }
        analysis = SimpleNamespace(
            navigation=nav,
            patterns=[],
            hazards=[],
            boxes=[],
            hsv=np.zeros((576, 960, 3), np.uint8),
            zones=SimpleNamespace(forbidden=np.zeros((576, 960), bool), transit_blocked=np.zeros((576, 960), np.uint8), waypoint_mask=None),
        )
        pt = vis.explore_point(analysis, 10.0)
        assert pt is not None
        # Must align toward the NE pre-bridge waypoint (pt[0] > 500) before turning NW into the bridge!
        assert pt[0] > 500 and pt[1] < 288
    finally:
        vis.close()

    # Far-left (x=42 ~ 0.044*w) and lower-right (x=830 ~ 0.86*w, y=340 ~ 0.59*h > 0.42*h) dark exit labels are both accepted!
    profile = build_goal_profile("모래에 휩쓸린 습지", "지구라트 찾기")
    gate_edge = np.full((576, 960, 3), 110, np.uint8)
    cv2.rectangle(gate_edge, (12, 24), (82, 46), (16, 16, 16), -1)
    cv2.putText(gate_edge, "ZIG", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (225, 210, 175), 1, cv2.LINE_AA)
    cv2.rectangle(gate_edge, (790, 328), (870, 350), (16, 16, 16), -1)
    cv2.putText(gate_edge, "ZIG", (798, 344), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (225, 210, 175), 1, cv2.LINE_AA)
    hsv_e = cv2.cvtColor(gate_edge, cv2.COLOR_BGR2HSV)
    goal_left = dict(currentZone="모래에 휩쓸린 습지", goalProfile=profile, goalPoints=[(45, 35, "지구라트 야영지")])
    assert bot.quest_exit(gate_edge, hsv_e, goal_left) == (45, 35, "지구라트 야영지")
    goal_lr = dict(currentZone="모래에 휩쓸린 습지", goalProfile=profile, goalPoints=[(830, 339, "지구라트 야영지")])
    assert bot.quest_exit(gate_edge, hsv_e, goal_lr) == (830, 339, "지구라트 야영지")


def test_persisted_bridge_corridors_cleanup_deferred_orphan_inventory_close_and_ui_panel_atlas_shield(tmp_path, monkeypatch):
    import base64
    import cv2
    import threading
    from concurrent.futures import Future
    from unittest.mock import Mock
    import ui_header_detector as ui
    from play_runtime import tab_atlas, computer, panels

    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **k: None)
    monkeypatch.setattr(computer, "log_event", lambda *a, **k: None)

    # 1) TabAtlas persists active bridge_corridors and snaps 1-2 cell wall-smoothed goal pixels so
    #    multi-hop bridged destinations never drop after 3 frames when new local frontiers appear.
    atlas = tab_atlas.TabAtlas()
    w_img = np.zeros((320, 400), np.uint8)
    cv2.rectangle(w_img, (210, 180), (370, 290), 255, 2)
    cv2.rectangle(w_img, (24, 24), (160, 120), 255, 2)
    cv2.line(w_img, (160, 100), (210, 180), 255, 2)
    cv2.line(w_img, (176, 90), (226, 170), 255, 2)
    cv2.rectangle(w_img, (178, 125), (206, 138), 255, -1)  # pinched bridge neck
    fog_roi = np.zeros_like(w_img)
    fog_roi[32:40, 36:60] = 255
    assert atlas.observe(w_img, (290, 235), None, 1.0, fog=fog_roi)
    l, t_b, _, _ = atlas.bounds
    atlas.trail[t_b + 186:t_b + 284, l + 216:l + 364] = 255
    atlas.plan(2.0, bot._trace_grid_path)
    assert atlas.goal is not None and cv2.countNonZero(atlas.bridge_corridors) > 0
    saved_goal = atlas.goal
    # Even if goal pixel itself gets touched by a 1-cell wall update, follow() snaps to adjacent reachable cell & keeps routing!
    atlas.walls[saved_goal[1] - 1:saved_goal[1] + 2, saved_goal[0] - 1:saved_goal[0] + 2] = 255
    for step in range(3, 8):
        atlas.frames += 1
        atlas.replan()
        atlas.plan(float(step), bot._trace_grid_path)
        assert atlas.goal is not None and atlas.path and not atlas.failed_frames

    # 2) GameComputer.inspect marks inventory_opened=True when cleanup_deferred interrupts an open inventory panel,
    #    and automatically closes an orphan {"inventory"} panel via X (938, 51) during UI_OPEN_SAFE_PAUSE (zero Esc!).
    app = computer.GameComputer(tmp_path, threading.Event())
    inv_frame = np.full((576, 960, 3), 40, np.uint8)
    _, buf = cv2.imencode(".jpg", inv_frame)
    b64_img = base64.b64encode(buf.tobytes()).decode("ascii")
    app.storage = "enter_portal"
    app.gear_reference = inv_frame.copy()
    (tmp_path / "reflex_bot_status.json").write_text('{"running":true,"mode":"COMBAT","detectedMonsters":2,"currentZone":"모래에 휩쓸린 습지","lastHpRatio":0.95}', encoding="utf-8")
    monkeypatch.setattr(ui, "detect_ui_headers", lambda _: ui.UiHeaderState({"inventory"}))
    monkeypatch.setattr(computer, "bag_mask", lambda _: np.zeros((5, 12), bool))
    app.inspect(b64_img)
    assert app.storage is None and app.deferred_service == "enter_portal"
    assert app.inventory_opened is True

    # Also test direct UI_OPEN_SAFE_PAUSE orphan inventory auto-close via X button (938, 51)!
    app2 = computer.GameComputer(tmp_path, threading.Event())
    app2.gear_reference = inv_frame.copy()
    app2.ready = lambda: True
    app2.capture = lambda: ({"ok": True, "gameHwnd": 1}, inv_frame.copy())
    app2.close_camp_ui = lambda *a: False
    app2.close_unplanned_stash = lambda *a: False
    app2.recheck_gear = lambda s, f, p: (s, f)
    monkeypatch.setattr(computer, "close_point", lambda f, x, y: (x, y) == (938, 51))
    closed_calls = []
    app2.panel_action = lambda act, x, y, f, s, p: closed_calls.append((act, x, y)) or {"state": "sent"}
    (tmp_path / "reflex_bot_status.json").write_text('{"running":true,"mode":"UI_OPEN_SAFE_PAUSE","detectedMonsters":0,"currentZone":"모래에 휩쓸린 습지","lastHpRatio":0.95}', encoding="utf-8")
    app2.inspect(b64_img)
    assert closed_calls == [("close_panel", 938, 51)]

    # 3) ReflexVision._navigate skips TabAtlas map_frame accumulation whenever any UI header panel (e.g. inventory) is open!
    vis = bot.ReflexVision()
    try:
        map_called = []
        monkeypatch.setattr(vis, "map_frame", lambda *a, **k: map_called.append(True) or True)
        monkeypatch.setattr(bot, "choose_bfs_frontier_direction_from_map_bgr", lambda *a, **k: (0, "N", None, None, {"zone": "모래에 휩쓸린 습지", "originImg": (480, 288), "renderInfo": {"usedTabRidge": True}}))
        fut = Future()
        fut.set_result(np.zeros((576, 960), np.uint8))
        vis._navigate(inv_frame, inv_frame, fut, fut, {"currentZone": "모래에 휩쓸린 습지"}, 10.0)
        assert map_called == []
    finally:
        vis.close()


def test_v165_no_cross_wall_move_no_false_deadend_lake_bridge_diagonal_wall_seal_and_ground_label_minimap_immunity(monkeypatch):
    import cv2
    from types import SimpleNamespace
    from play_runtime import tab_atlas, poe2_local_reflex_bot as bot
    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **k: None)

    # 1) detour() & explore_point() never click across a blue wall in wallMaskRoi even if endpoint grid cell is empty!
    vis = bot.ReflexVision()
    try:
        walls = np.zeros((576, 960), np.uint8)
        # Narrow North hallway centered at x=480 with solid left/right walls at x=470 and x=490, closed at South y=340:
        cv2.line(walls, (470, 120), (470, 340), 255, 3)
        cv2.line(walls, (490, 120), (490, 340), 255, 3)
        cv2.line(walls, (468, 340), (492, 340), 255, 3)
        grid = np.zeros((144, 240), np.uint8)  # intentionally empty coarse grid across the wall
        route = [(480, 288), (480, 280), (480, 272), (480, 264), (480, 256)]
        zero = np.zeros((576, 960), np.uint8)
        zones = SimpleNamespace(forbidden=zero.copy(), waypoint_mask=zero.copy(), transit_blocked=zero.copy(), forest_checkpoint=None)
        nav = dict(
            originImg=(480, 288),
            moveImg=(320, 180),  # stale cross-wall NW moveImg
            goalKind="corridor",
            atlasPath=route,
            destinationActive=True,
            revisiting=False,
            renderInfo=dict(usedTabRidge=True, roiRect=(0, 0, 960, 576), wallMaskRoi=walls, wallGrid=grid, movementGrid=grid),
        )
        analysis = SimpleNamespace(hsv=np.full((576, 960, 3), 120, np.uint8), zones=zones, navigation=nav, hazards=[], patterns=[], boxes=[])
        pt = vis.explore_point(analysis, 10.0)
        assert pt is not None
        step_map = bot._map_step(nav, (480, 288), pt)
        assert 471 < step_map[0] < 489 and pt[1] < 288
        # Even when stuck_count >= 4 + revisiting + North blocked triggers bypass detour(), detour() MUST NOT click across x=470 or x=490 walls!
        vis.stuck_count = 5
        vis.blocked_until[0] = 100.0
        nav["revisiting"] = True
        bpt = vis.explore_point(analysis, 10.0)
        if bpt is not None:
            b_map = bot._map_step(nav, (480, 288), bpt)
            assert 471 < b_map[0] < 489 and b_map[1] < 340
    finally:
        vis.close()

    # 2) bridge_disconnected_fog refuses to punch straight through two facing closed horizontal room walls across an open void
    #    (no lateral bridge walls), while bridging a real laterally-walled pinched archway, and clears bridge_corridors on stall/block!
    nav_g = np.zeros((60, 60), np.uint8)
    nav_g[34:50, 20:40] = 1  # South dead-end cove
    nav_g[12:26, 20:40] = 1  # Separate North room across a 6-cell lake gap
    bar = np.zeros((60, 60), np.uint8)
    bar[33, 20:40] = 1  # Closed horizontal wall of South cove
    bar[26, 20:40] = 1  # Closed horizontal wall of North room
    bar[33:50, 20] = 1
    bar[33:50, 39] = 1
    bar[12:27, 20] = 1
    bar[12:27, 39] = 1
    rch = tab_atlas._flood_reached(nav_g, (30, 42))
    target_north = np.zeros((60, 60), bool)
    target_north[14:25, 22:38] = True
    false_bridge = tab_atlas.bridge_disconnected_fog(
        nav_g, rch, bar, np.zeros_like(bar), np.zeros_like(bar), [], 0, 0,
        allow_open_gap=False, target_mask=target_north,
    )
    assert false_bridge is None

    # Now add a real laterally-walled pinched archway on the West (x=10..14, y=25..34) with left/right bridge walls and a 2-cell pinch:
    nav_g2 = nav_g.copy()
    bar2 = bar.copy()
    nav_g2[35:45, 11:21] = 1
    nav_g2[16:25, 11:21] = 1
    bar2[35:45, 20] = 0
    bar2[16:25, 20] = 0
    bar2[24:36, 10] = 1  # West bridge handrail
    bar2[24:36, 14] = 1  # East bridge handrail
    nav_g2[25:29, 11:14] = 1
    nav_g2[31:35, 11:14] = 1
    bar2[29:31, 11:14] = 1  # 2-cell pinched arch shadow flanked by left/right bridge walls
    rch2 = tab_atlas._flood_reached(nav_g2, (30, 42))
    true_bridge = tab_atlas.bridge_disconnected_fog(
        nav_g2, rch2, bar2, np.zeros_like(bar2), np.zeros_like(bar2), [], 0, 0,
        allow_open_gap=False, target_mask=target_north,
    )
    assert true_bridge is not None and tab_atlas._flood_reached(true_bridge, (30, 42))[18, 30] == 2

    # 3) Diagonal 1px castle wall does not 4-neighbor leak in get_thin_free, paint_blocked_wall seals walls even on top of trail,
    #    and bridge_corridors clears on confirmed obstruction / stalled destination!
    atlas = tab_atlas.TabAtlas()
    atlas.bounds = (0, 0, 320, 320)
    atlas.position = (160, 160)
    atlas.aligned = True
    atlas.frames = 20
    cv2.rectangle(atlas.walls, (24, 24), (296, 296), 255, 3)
    # 1px diagonal wall separating SE from NW, open only at NE end (x > 236):
    cv2.line(atlas.walls, (26, 210), (232, 72), 255, 1)
    cv2.circle(atlas.fog, (68, 68), 8, 255, -1)
    cv2.circle(atlas.trail, (160, 160), 22, 255, -1)
    atlas.bridge_corridors[150:170, 150:170] = 255
    atlas.plan(10.0, bot._trace_grid_path)
    assert atlas.path
    # Path must route around NE end (x > 224) rather than leaking diagonally straight NW through the 1px wall!
    assert max(px for px, _ in atlas.path) >= 224
    # Obstruction recorded while standing on dense trail still paints baked_walls onto the forward wall and clears bridge_corridors:
    atlas.position = (150, 142)
    cv2.circle(atlas.trail, (150, 142), 24, 255, -1)
    atlas.bridge_corridors[130:160, 130:160] = 255
    atlas.record_obstruction((150, 142), (-20, -30), 11.0)
    atlas.record_obstruction((150, 142), (-20, -30), 12.0)
    assert cv2.countNonZero(atlas.baked_walls[110:145, 120:155]) > 0
    assert cv2.countNonZero(atlas.bridge_corridors[135:150, 135:150]) == 0

    # 4) ground_label_at ignores faint blue Tab minimap tree rings over dark grass while detecting real dark-box loot labels:
    minimap_frame = np.full((120, 200, 3), (26, 36, 24), np.uint8)
    cv2.circle(minimap_frame, (88, 56), 7, (148, 132, 110), 1)
    cv2.circle(minimap_frame, (112, 60), 6, (148, 132, 110), 1)
    assert not bot.ground_label_at(minimap_frame, (100, 60))


def test_tab_atlas_unseals_self_trapped_pocket_when_baked_walls_sever_visited_trail(monkeypatch):
    import cv2
    from play_runtime import tab_atlas, poe2_local_reflex_bot as bot

    events = []
    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **k: events.append((a, k)))

    atlas = tab_atlas.TabAtlas()
    atlas.bounds = (0, 0, 440, 380)
    atlas.aligned = True
    atlas.frames = 30
    # Outer plaza + small cove at (140..190, 96..140) where West/North/East walls are closed and South neck is sealed by baked_walls:
    cv2.rectangle(atlas.walls, (24, 24), (416, 356), 255, 5)
    cv2.rectangle(atlas.walls, (24, 72), (144, 144), 255, -1)
    cv2.rectangle(atlas.walls, (132, 62), (260, 100), 255, -1)
    cv2.rectangle(atlas.walls, (186, 72), (260, 144), 255, -1)
    # Active orange fog frontier far in the SE plaza (>220px away so disconnected-island bridging cannot jump directly):
    cv2.line(atlas.fog, (388, 290), (388, 330), 255, 5)
    # Long visited green trail across the main corridor AND inside the cove:
    cv2.line(atlas.trail, (330, 290), (165, 165), 255, 26)
    cv2.rectangle(atlas.trail, (150, 108), (180, 136), 255, -1)
    atlas.position = (164, 118)

    # Simulate false baked_walls across the cove mouth + confirmed blocks that completely seal the player inside:
    cv2.rectangle(atlas.baked_walls, (138, 134), (192, 150), 255, -1)
    atlas.blocks.append(((154, 140), 100.0, True))
    atlas.blocks.append(((174, 140), 100.0, True))

    # Frame 30: first isolated frame records isolation without prematurely breaking intentional blocks on a 1-frame transient
    atlas.plan(10.0, bot._trace_grid_path)
    assert atlas.goal is None and len(atlas.isolated_frames) == 1

    # Frame 31: second isolated frame automatically unseals the self-trapped neck and routes back out to the distant fog frontier!
    atlas.frames += 1
    atlas.plan(11.0, bot._trace_grid_path)
    assert atlas.goal is not None and len(atlas.path) > 10
    assert atlas.goal[0] > 340 and atlas.goal[1] > 260
    assert any(ev[0][1] == "pocket_unsealed" for ev in events)


def test_forward_cone_steering_prevents_backward_flips_and_sticky_goal_holds_across_transient_drop(monkeypatch):
    import cv2
    import math
    from types import SimpleNamespace
    from pathlib import Path
    from play_runtime import tab_atlas, poe2_local_reflex_bot as bot

    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **k: None)

    # 1) Forward-cone steering (stabilize_steer & detour): when cruising toward NW goal [419, 169] (stuck < 2),
    #    a noisy backward candidate [399, 428] (South, ~140° flip!) MUST be clamped into the NW forward cone (±72°)
    #    with outer lead distance >= 0.25*h, yielding 0 backward (>=90°) flips across noisy frames!
    vision = bot.ReflexVision()
    try:
        mask_z = np.zeros((576, 960), np.uint8)
        info = dict(usedTabRidge=True, wallGrid=mask_z.copy(), movementGrid=mask_z.copy(), wallMaskRoi=mask_z.copy(), roiRect=(0, 0, 960, 576))
        nav = dict(
            originImg=(480, 245),
            goalImg=(419, 169),
            moveImg=(419, 169),
            goalKind="corridor",
            destinationActive=True,
            zone="모래에 휩쓸린 습지",
            renderInfo=info,
        )
        zones = SimpleNamespace(forbidden=mask_z.copy(), transit_blocked=mask_z.copy(), waypoint_mask=mask_z.copy())
        hsv = np.full((576, 960, 3), (30, 55, 95), np.uint8)
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        analysis = SimpleNamespace(hsv=hsv, zones=zones, navigation=nav, hazards=[], patterns=[], boxes=[])

        first_pt = vision.stabilize_steer(analysis, (419, 169), 10.0, move_held=True, frame=frame)
        assert first_pt is not None and math.dist((480, 245), first_pt) >= 576 * 0.24
        # Inject wild backward/perpendicular noisy candidates ([399, 428] South, [892, 245] East, [522, 395] SE):
        prev_pt = first_pt
        for idx, noisy in enumerate(((399, 428), (892, 245), (522, 395), (380, 410), (430, 160)), start=1):
            steered = vision.stabilize_steer(analysis, noisy, 10.0 + idx * 0.18, move_held=True, frame=frame)
            assert steered is not None
            dx_p, dy_p = prev_pt[0] - 480, prev_pt[1] - 245
            dx_c, dy_c = steered[0] - 480, steered[1] - 245
            cos_step = (dx_p * dx_c + dy_p * dy_c) / (math.hypot(dx_p, dy_p) * math.hypot(dx_c, dy_c))
            # Turn per frame while MoveHold is active must never flip >= 90° (cos_step > 0, in fact <= ~42°)!
            assert cos_step > 0.65
            # And must never point South behind the NW goal (y < 245 or within NW cone):
            cos_goal = (dx_c * (419 - 480) + dy_c * (169 - 245)) / (math.hypot(dx_c, dy_c) * math.hypot(419 - 480, 169 - 245))
            assert cos_goal >= math.cos(math.radians(74.0))
            prev_pt = steered

        # Also verify detour(heading=None) while stuck_count < 2 never picks 90°–180° perpendicular/backward rays:
        vision.direction = 0  # North
        vision.stuck_count = 1
        d_pt = vision.detour(analysis, 12.0)
        assert d_pt is not None and d_pt[1] < 245  # Strictly Northward hemisphere

        # 2) Sticky TabAtlas goal + dead-reckoned alignment hold:
        #    - 3–5 rapid follow failures within < 3.5s keep the active goal & last_valid_path instead of dropping in 0.5s.
        #    - A momentary 1–2s TabAtlas alignment miss preserves destinationActive & steady goalImg via dead reckoning.
        atlas = vision.atlas
        w_img = np.zeros((240, 320), np.uint8)
        cv2.rectangle(w_img, (16, 16), (304, 224), 255, 2)
        assert atlas.observe(w_img, (120, 120), None, 20.0)
        atlas.frames = 5
        gx_t, gy_t = atlas.position[0] + 120, atlas.position[1] - 40
        atlas.set_destination((gx_t, gy_t), 20.0, "frontier")
        atlas.plan(20.1, bot._trace_grid_path)
        assert atlas.goal == (gx_t, gy_t) and len(atlas.path) >= 10
        saved_path = list(atlas.path)

        # Transient 4-frame trace hiccup within 1.2s (< 3.5s & < 7 frames) MUST keep goal and inertial path!
        for k in range(1, 5):
            atlas.frames += 1
            atlas.plan(20.1 + k * 0.25, lambda *a: [])
            assert atlas.goal == (gx_t, gy_t)
            assert len(atlas.path) >= 3

        # Restore normal trace -> clears failed_frames cleanly:
        atlas.frames += 1
        atlas.plan(21.5, bot._trace_grid_path)
        assert atlas.goal == (gx_t, gy_t) and not atlas.failed_frames and len(atlas.path) == len(saved_path)

        # Momentary map_frame miss in _apply_nav_atlas keeps steady dead-reckoned goalImg instead of flipping to local corridor:
        vision.latched_atlas_pos = (float(atlas.position[0]), float(atlas.position[1]))
        vision.latched_atlas_ts = 21.5
        vision.tab_history.shift = (4, -2)
        monkeypatch.setattr(vision, "map_frame", lambda *a, **kw: False)
        nav_drop = dict(
            zone="모래에 휩쓸린 습지",
            originImg=(480, 245),
            goalImg=(880, 420),  # Wildly different SE local corridor candidate
            goalKind="corridor",
            renderInfo=dict(usedTabRidge=True, fogMaskRoi=np.zeros((200, 300), np.uint8), wallMaskRoi=np.zeros((200, 300), np.uint8), roiRect=(100, 80, 860, 500)),
        )
        nav_drop["_atlasCtx"] = (np.zeros((200, 300), np.uint8), 150, 100, 100, 80)
        vision._apply_nav_atlas(nav_drop, {"goalText": "지구라트 찾기"}, 22.0)
        assert nav_drop["destinationActive"] is True
        assert nav_drop["goalImg"] != (880, 420)
        assert nav_drop["goalImg"][0] > 250 and nav_drop["goalImg"][1] < 200
    finally:
        vision.close()

    # 3) Verify game_worker.ps1 MoveSteer WatchMove deadline is >= 1.50s so MoveHold never drops LMB between heartbeats:
    ps1_text = (Path(__file__).resolve().parent / "play_runtime" / "game_worker.ps1").read_text(encoding="utf-8")
    assert "Stopwatch.Frequency * 1.55" in ps1_text and "Stopwatch.Frequency * 0.90" not in ps1_text


def test_unvisited_fogless_interior_plaza_beats_distant_backtrack_and_seals_island_scattered_lake(monkeypatch):
    import cv2
    from play_runtime import tab_atlas, poe2_local_reflex_bot as bot

    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **k: None)

    # Build topology matching live_atlas_1055 / 1125:
    # - Huge unvisited NW pillared plaza (zero remaining orange fog!) connected via a narrow NW bridge neck
    #   with oscillation confirmed-blocks / baked plug at the throat,
    # - Unenclosed central lake filled with small scattered cliff islands (<28 cells) between NW and SE,
    # - Distant SE branch >200 cells away around the southern marsh loop.
    atlas = tab_atlas.TabAtlas()
    atlas.bounds = (0, 0, 880, 560)
    atlas.aligned = True
    atlas.frames = 60

    # NW Ziggurat plaza (x=40..360, y=30..210) with small scattered pillars inside:
    cv2.rectangle(atlas.walls, (40, 30), (360, 210), 58, 3)
    cv2.line(atlas.walls, (120, 30), (170, 30), 0, 6)  # Mapped NW plaza rim opening (<=17 grid cells)
    for px_p, py_p in ((110, 90), (180, 80), (250, 95), (150, 150), (230, 145), (300, 110)):
        cv2.circle(atlas.walls, (px_p, py_p), 9, 58, 2)

    # Narrow NW bridge throat connecting (340, 210) <-> (380, 270) with oscillation block plug:
    cv2.line(atlas.walls, (324, 210), (364, 270), 58, 3)
    cv2.line(atlas.walls, (356, 210), (396, 270), 58, 3)
    cv2.line(atlas.walls, (328, 210), (352, 210), 0, 6)
    cv2.line(atlas.walls, (368, 270), (392, 270), 0, 6)
    cv2.line(atlas.baked_walls, (342, 238), (374, 238), 255, 3)  # Oscillation plug across sole throat

    # Visited south corridor loop (x=360..780, y=270..500) wrapping around the central lake (x=430..700, y=210..430),
    # with an unmapped cliff gap (x=540..630) on the north shore + scattered swamp rocks inside the lake:
    cv2.rectangle(atlas.walls, (360, 270), (430, 490), 58, 3)
    cv2.rectangle(atlas.walls, (360, 430), (780, 500), 58, 3)
    cv2.rectangle(atlas.walls, (700, 250), (820, 500), 58, 3)
    cv2.line(atlas.walls, (368, 270), (392, 270), 0, 6)
    cv2.line(atlas.walls, (360, 435), (430, 435), 0, 8)
    cv2.line(atlas.walls, (430, 440), (430, 486), 0, 6)
    cv2.line(atlas.walls, (700, 440), (700, 486), 0, 6)
    # Scattered small swamp rocks inside the central lake (x=475..665, y=245..395) (<28 grid cells each):
    for lx_i in range(475, 665, 52):
        for ly_i in range(245, 395, 52):
            cv2.circle(atlas.walls, (lx_i, ly_i), 6, 58, 2)

    # Mark south corridor as already visited green trail; NW plaza & far East tip remain unvisited:
    cv2.rectangle(atlas.trail, (370, 280), (420, 480), 255, -1)
    cv2.rectangle(atlas.trail, (370, 440), (715, 490), 255, -1)
    atlas.position = (385, 282)

    atlas.plan(30.0, bot._trace_grid_path)
    assert atlas.goal is not None and atlas.path
    # Must pierce the NW bridge throat and target the nearby giant NW unvisited Ziggurat plaza (x < 360, y < 210),
    # NOT backtrack 200+ cells around the South loop to the East corridor, and NEVER cross the central lake (460..670, 210..380)!
    assert atlas.goal[0] < 360 and atlas.goal[1] < 210
    assert not any(460 <= px <= 670 and 210 <= py <= 380 for px, py in atlas.path)

    # Also verify quest_exit detects a dark-box '지구라트 야영지' label near the top edge (y ~ 0.024*h = 14px on 576p):
    from play_runtime.poe2_quest_goal_matcher import build_goal_profile
    exit_frame = np.full((576, 960, 3), 65, np.uint8)
    cv2.rectangle(exit_frame, (410, 8), (530, 24), (10, 10, 10), -1)
    cv2.putText(exit_frame, "ZIGGURAT", (422, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1)
    goal_dict = {
        "currentZone": "모래에 휩쓸린 습지",
        "goalProfile": build_goal_profile("모래에 휩쓸린 습지", "지구라트 찾기"),
        "goalPoints": [(470, 16, "지구라트 야영지")],
    }
    hit_exit = bot.quest_exit(exit_frame, cv2.cvtColor(exit_frame, cv2.COLOR_BGR2HSV), goal_dict)
    assert hit_exit == (470, 16, "지구라트 야영지")
















