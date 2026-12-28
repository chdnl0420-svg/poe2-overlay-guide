import numpy as np

from play_runtime.vision_score_scene import experience_edge, overhead_bars, options, Scene, features


def sample():
    return np.full((1351,2560,3),38,np.uint8)


def test_empty_life_flask_requires_known_hud_and_two_distinct_empty_frames():
    from play_runtime.vision_score_scene import LifeFlaskHud, Scene, options
    sensor = LifeFlaskHud()
    raw = np.zeros((1351, 2560, 3), np.uint8)
    hud = raw[-148:-12, 290:358]
    hud[8:43:2, 13:58] = (20, 105, 195)
    shades = (42 + .22 * (np.arange(31) - 14)**2).astype(np.uint8)
    hud[55:116, 15:46] = np.stack((shades * .8, shades * .85, shades), axis=-1).astype(np.uint8)
    empty = raw.copy()
    assert sensor.read(empty, 1.) is None
    hud[56:118, 15:46] = (10, 18, 190)
    assert sensor.read(raw, 2.) == "flask_liquid"
    partial = empty.copy()
    partial[-148:-12, 290:358][105:118, 15:46] = (10, 18, 190)
    assert sensor.read(partial, 3.) == "flask_liquid"
    assert sensor.read(empty, 4.) is None
    assert sensor.read(empty.copy(), 4.) is None
    assert sensor.read(empty.copy(), 4.2) == "flask_empty"
    occluded = empty.copy()
    occluded[-148:-12, 290:358][54:120, 14:47] = 30
    assert sensor.read(occluded, 5.) is None
    assert sensor.read(occluded, 5.2) is None
    assert sensor.read(raw[:, :, :1], 6.) is None
    assert sensor.read(np.zeros_like(raw), 6.1) is None
    assert sensor.read(raw, 7.) == "flask_liquid"
    raw[:] = empty
    assert sensor.read(raw, 8.) is None
    assert sensor.read(raw, 8.2) == "flask_empty"
    raw[-148:-12, 290:358][56:118, 15:46] = (10, 18, 190)
    assert sensor.read(raw, 8.4) == "flask_liquid"
    unknown = Scene("field", life=.2, signals=())
    assert any(c.keys == ("flask",) for c in options(unknown, ("flask",)))
    blocked = Scene("field", life=.2, signals=("flask_empty",))
    assert not any("flask" in c.keys for c in options(blocked, ("flask", "move_right")))
    assert any(c.keys == ("move_right",) for c in options(blocked, ("flask", "move_right")))


def test_fully_visible_side_bar_can_be_aimed_without_touching_quest_sidebar():
    from play_runtime.vision_score_scene import aim_relation
    raw=sample()
    raw[447:456,2279:2353]=(10,13,25)
    raw[448:455,2281:2351]=(15,21,42)
    raw[450:453,2281:2337]=(30,40,186)
    bars=overhead_bars(raw)
    assert len(bars)==1 and bars[0][0]==868
    pool=options(Scene("field",bars=bars),("mouse_right","skill_8"))
    aligned=[p for p in pool if aim_relation(p,bars)]
    assert {o.keys for o in aligned}=={("mouse_right",),("skill_8",)}
    for p in aligned:
        x,y=p.point
        assert 480<x<590 and abs((y-245)/(x-480)-(bars[0][1]+24-245)/388)<.01
        assert aim_relation(p,bars)=="projected"
    assert not any(p.point and p.point[0]>755 for p in pool)


def test_clipped_aim_preserves_line_of_fire_evidence_without_marking_a_direct_hit():
    from play_runtime.vision_score_scene import EXTRA_TARGETS_END, PRE_BAR_ACTION_DIM, aim_relation
    scene=Scene("field",bars=((414,373,26),(354,456,19)))
    pool=options(scene,("mouse_right",))
    arrow=next(p for p in pool if p.point==(440,337))
    assert aim_relation(arrow,scene.bars)=="projected"
    assert not any(p.point==(414,397) for p in pool)
    _,a=features(np.zeros((576,960,3),np.uint8),scene,pool,[0.]*96,None)
    assert a[pool.index(arrow),PRE_BAR_ACTION_DIM]==1.
    assert a[pool.index(arrow),EXTRA_TARGETS_END]==0.
    assert not aim_relation(arrow,((490,180,70),))
    assert aim_relation(arrow,((440,313,23),))=="direct"


def test_gold_name_and_shield_stripe_do_not_hide_health_or_split_the_fill():
    from play_runtime.vision_score_run import health_bar
    frame=np.zeros((576,960,3),np.uint8)
    frame[9:29,394:566]=25
    frame[9,394:566]=65
    frame[12:14,395:530]=(125,105,79)
    frame[14:25,395:534]=(54,45,123)
    frame[16:23,451:511:3]=(42,152,187)
    frame[16:22,452:512:3]=9
    result=health_bar(frame)
    assert result is not None and abs(result[2]-139)<=1
    frame[16:23,451:511:3]=20
    assert health_bar(frame) is None


def test_empty_and_first_pixels_need_anchored_hud_and_no_floating_color():
    raw=sample()
    raw[-12:-9,722:730]=(119,163,185)
    assert experience_edge(raw) is None
    raw[-20,722:1838]=85
    raw[-18,722:1838]=34
    raw[-7,722:1838]=43
    raw[-5,722:1838]=20
    assert experience_edge(raw)==8/1116
    raw[-12:-9,722:730]=48
    assert experience_edge(raw)==0.
    raw[-12:-9,722]=(119,163,185)
    assert experience_edge(raw)==1/1116
    raw[-12:-9,731:735]=(119,163,185)
    assert experience_edge(raw) is None
    raw[-12:-9,722:1838]=(119,163,185)
    assert experience_edge(raw)==1.
    raw[-12:-9,1837]=48
    assert experience_edge(raw)==1115/1116


def test_flat_drop_plate_does_not_hide_a_menu_and_only_verified_currency_reaches_choices(monkeypatch):
    from play_runtime import vision_io_core as core
    from play_runtime.vision_score_scene import Reader
    f=np.full((576,960,3),23,np.uint8)
    f[39:57,736:801]=(92,173,239)
    f[44:53,742:795:4]=4
    assert not core.detect_any_ui_panel_open_bgr(f)
    f[42:60,130:212]=(86,151,219)
    assert core.detect_any_ui_panel_open_bgr(f)
    f[42:60,130:212]=23
    f[149:167,465:530]=(92,173,239)
    f[154:163,471:524:4]=4
    r=Reader()
    def check(label):
        monkeypatch.setattr(r,"region",lambda *a:[{"text":label}])
        return [o for o in options(r.field(f,True,False),()) if o.label=="loot"]
    assert check("엑잘티드 오브")
    assert check("상위 확장의 오브")
    assert not check("마법 플라스크")
    assert not check("체크포인트")
    assert not check("엑잘티드 오브 팝니다")


def test_antialiased_currency_frame_is_separate_from_panel_title():
    from play_runtime.vision_io_core import detect_any_ui_panel_open_bgr
    f=np.full((576,960,3),23,np.uint8)
    f[39:57,736:801]=(92,173,239)
    f[39,736:801]=(84,158,216)
    f[39:57,736]=(84,158,216)
    f[44:53,742:795:4]=75
    assert not detect_any_ui_panel_open_bgr(f)
    f[39:57,736:801]=(92,173,239)
    assert detect_any_ui_panel_open_bgr(f)


def test_even_a_matching_gray_template_needs_a_non_drop_header():
    import cv2
    from ui_header_detector import detect_ui_headers
    image=np.full((576,960,3),21,np.uint8)
    image[22:40,818:884]=(79,134,231)
    image[25:36,826:879:4]=35
    template=cv2.cvtColor(image[20:42,814:888],cv2.COLOR_BGR2GRAY)
    state=detect_ui_headers(image,templates={"gem_cutting":template},threshold=.70)
    assert not state.visible_panels


def test_inventory_header_veto_still_wins_with_a_currency_label(monkeypatch):
    from play_runtime import vision_io_core as core,vision_atlas_mapping as atlas
    f=np.full((576,960,3),23,np.uint8)
    f[39:57,736:801]=(92,173,239)
    f[44:53,742:795:4]=4
    monkeypatch.setattr(atlas,"_detect_inventory_panel_header",lambda f,h,w,client_y:client_y)
    assert core.detect_any_ui_panel_open_bgr(f)


def test_original_bar_edge_detects_tiny_gain_without_skill_icons_or_background_noise():
    raw=sample()
    assert experience_edge(raw) is None
    raw[-12:-9,722:1212]=(124,171,200)
    raw[-12:-9,772:1838:56]=40
    raw[-12:-9,100:700]=(0,180,255)
    first=experience_edge(raw)
    assert first==490/1116
    raw[-12:-9,1212:1213]=(125,170,202)
    assert experience_edge(raw)==491/1116
    raw[-12:-9,1440:1490]=(110,160,190)
    assert experience_edge(raw) is None
    assert experience_edge(None) is None


def test_partial_hud_cover_and_bright_background_do_not_destroy_the_health_observation():
    raw=sample()
    for x in (775,1390):
        raw[495:504,x-2:x+72]=(12,14,29)
        raw[496:503,x:x+70]=(15,21,42)
        raw[498:501,x:x+24]=(30,40,186)
    raw[491:510,820:870]=(222,220,210)
    raw[491:510,1461:1501]=(213,200,209)
    assert len(overhead_bars(raw))==2
    raw[491:510,802:870]=(221,221,220)
    assert len(overhead_bars(raw))==1


def test_parallel_reader_reports_current_gate_and_bars_from_one_image(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from play_runtime import vision_score_scene as scene
    f=np.zeros((576,960,3),np.uint8)
    raw=sample()
    r=scene.Reader()
    r.bind(f,raw)
    monkeypatch.setattr(r,"life_ratio",lambda *args: .94)
    monkeypatch.setattr(r,"field",lambda *args:scene.Scene("field"))
    monkeypatch.setattr(scene,"overhead_bars",lambda im:((450,220,49),))
    monkeypatch.setattr(scene,"frontier_offsets",lambda im:((175,60),) if im is raw else ())
    with ThreadPoolExecutor(max_workers=1) as pool:
        result=r.read(f,"combat","",None,True,False,map_pool=pool)
        assert result.offset==(175,60) and result.bars==((450,220,49),)
        r.bind(f,raw.copy())
        result=r.read(f,"combat","",None,True,False,map_pool=pool)
        assert result.offset==(175,60) and result.bars
        r.bind(f,raw.copy())
        result=r.read(f,"combat","",None,True,False,map_pool=pool)
        assert result.offset is None and result.bars


def test_enemy_observation_does_not_scan_or_forget_a_tracked_gate(monkeypatch):
    from play_runtime import vision_score_scene as scene
    f=np.zeros((576,960,3),np.uint8)
    r=scene.Reader()
    r.bind(f,f)
    r.frontier=(65,19)
    monkeypatch.setattr(r,"life_ratio",lambda *args: .92)
    monkeypatch.setattr(r,"field",lambda *args:scene.Scene("field",signals=("complete",)))
    monkeypatch.setattr(scene,"overhead_bars",lambda raw:((450,220,49),))
    called=[]
    monkeypatch.setattr(scene,"frontier_offsets",lambda raw:called.append(True) or ((67,19),))
    combat=r.read(f,"combat","",None,True,True)
    assert combat.bars and combat.signals==("complete",) and combat.offset is None
    assert r.frontier==(65,19) and not called
    monkeypatch.setattr(scene,"overhead_bars",lambda raw:())
    assert r.read(f,"combat","",None,True,False).offset==(67,19) and len(called)==1


def test_tiny_fill_requires_horizontal_bar_structure_not_a_spark_on_dark_floor():
    raw=sample()
    raw[465:540,900:1350]=(24,31,40)
    raw[499:502,1010:1012]=(34,39,195)
    assert not overhead_bars(raw)
    raw[496:505,1008:1082]=(12,13,19)
    raw[497:504,1010:1080]=(15,21,42)
    raw[499:502,1010]=(30,37,180)
    assert overhead_bars(raw)==((392,213,1),)


def test_bars_require_structured_background_and_have_no_power_to_choose_actions():
    raw=sample()
    raw[390:394,1200:1242]=(30,37,180)
    assert not overhead_bars(raw)
    for x,n in ((700,1),(1020,43),(1512,70)):
        raw[495:504,x-2:x+72]=(10,13,25)
        raw[496:503,x:x+70]=(15,21,42)
        raw[498:501,x:x+n]=(30,40,186)
    raw[496:498,700:770]=(180,188,148)
    raw[501:503,700:770]=(173,178,134)
    raw[498:501,700]=(60,65,180)
    bars=overhead_bars(raw)
    assert len(bars)==3
    assert sorted(v for x,y,v in bars)==[1,43,70]
    scene=Scene("field",bars=bars)
    pool=options(scene,("move_right","mouse_right","skill_6"))
    assert any(p.kind=="wait" for p in pool)
    assert any(p.keys==("move_right",) for p in pool)
    assert any(p.keys==("mouse_right",) and p.point[0]==396 for p in pool)
    from play_runtime.vision_score_scene import EXTRA_TARGETS_END, PRE_BAR_ACTION_DIM
    _,vectors=features(np.zeros((576,960,3),np.uint8),scene,pool,[.0]*96,None)
    assert any(v[PRE_BAR_ACTION_DIM]>0 for v in vectors)
    assert any(v[EXTRA_TARGETS_END]>0 for v in vectors)
    assert all(not v[PRE_BAR_ACTION_DIM] and not v[EXTRA_TARGETS_END] for p,v in zip(pool,vectors) if not p.point)
