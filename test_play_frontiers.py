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
