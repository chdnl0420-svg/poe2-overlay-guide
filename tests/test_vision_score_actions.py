import numpy as np
import pytest

from play_runtime.vision_score_scene import Scene, Target, options, features


def test_legal_options_include_idle_move_attack_and_visual_points_without_forcing_choice():
    frame = np.ones((576, 960, 3), np.uint8)
    scene = Scene("field", targets=(Target("ring", (448, 116)),),bars=((480,151,45),))
    choices = options(scene, ("mouse_right", "move_up", "move_left", "dodge"))
    assert any(item.keys == ("move_up", "mouse_right") for item in choices)
    assert any(item.keys == ("mouse_right",) for item in choices)
    assert any(item.keys == ("move_left",) for item in choices)
    assert any(item.kind == "wait" for item in choices)
    assert any(item.kind == "click" and item.point == (448, 116) for item in choices)
    assert not any("move_right" in item.keys for item in choices)
    x, a = features(frame, scene, choices, [0.] * 96, None)
    assert x.ndim == 1 and a.shape[0] == len(choices) and np.isfinite(a).all()
    assert np.unique(a, axis=0).shape[0] == len(choices)


def test_mouse_cannot_transfer_unknown_items_or_equipped_items():
    scene = Scene("atlas", targets=(Target("unread", (700, 392)),
                                   Target("stone", (847, 186)), Target("stone", (692, 405)),
                                   Target("node", (500, 280))))
    choices = options(scene, ("mouse_right", "move_up", "move_left"))
    assert all(not item.keys for item in choices)
    assert all(item.point != (847, 186) for item in choices)
    assert not any(item.kind == "click" and item.point == (700, 392) for item in choices)
    assert [item.point for item in choices if item.kind == "transfer"] == [(692, 405)]
    assert [item.point for item in choices if item.kind == "hover"] == [(700, 392)]


@pytest.mark.parametrize("screen", ["death", "atlas", "town", "hideout", "field"])
def test_none_of_the_interaction_points_is_a_default_or_an_automatic_action(screen):
    scene = Scene(screen)
    choices = options(scene, ())
    assert [x.kind for x in choices] == ["wait"]
    x, a = features(np.zeros((576,960,3), np.uint8), scene, choices, [.05] * 96, None)
    assert len(x) > 96 and a.shape[0] == 1


def test_reading_occupied_bag_square_only_allows_hover_until_its_tooltip_verified(monkeypatch):
    from play_runtime import vision_score_scene as scene
    from play_runtime.vision_atlas_mapping import AtlasObservation
    obs = AtlasObservation(zone_kind="hideout", atlas_ui_open=True, inventory_open=True,
                           atlas_node_selected=True, unidentified_slots=((.72,.68),))
    frame = np.full((576, 960, 3), 32, np.uint8)
    frame[180:182,590:790] = (100,120,155)
    frame[188:197,653:732:2] = 171
    reader = scene.Reader()
    monkeypatch.setattr(reader, "read_text", lambda *a, **kw: [{"text": "경로석 (1등급)"}])
    assert reader.atlas(frame, obs, None).targets == (Target("unread", (691, 392)),)
    assert reader.atlas(frame, obs, (691,392)).targets == (Target("stone", (691,392)),)
    monkeypatch.setattr(reader, "read_text", lambda *a, **kw: [{"text": "경로석 (16등급)"}])
    assert reader.atlas(frame, obs, (691,392)).targets == (Target("unread", (691,392)),)


def test_waypoint_is_not_a_portal_or_a_map_device(monkeypatch):
    from play_runtime import vision_score_scene as scene
    reader = scene.Reader()
    frame = np.zeros((576,960,3), np.uint8)
    frame[110:198,419:510] = (235,165,90)
    frame[147:160,452:477] = 12
    monkeypatch.setattr(reader, "read_text", lambda *a, **kw: [
        {"text":"두건 쓴 자","x": 300,"y": 120,"w": 50,"h": 14},
        {"text":"거점","x": 452,"y": 146,"w": 24,"h": 14}])
    options = reader.hub(frame, "hideout")
    assert [t.name for t in options.targets] == ["waypoint"]


def test_edge_on_portal_requires_matching_hub_destination_before_offering_safe_caption(monkeypatch):
    import cv2
    from play_runtime.vision_score_scene import Reader,options
    reader=Reader()
    im=np.zeros((576,960,3),np.uint8)
    cv2.ellipse(im,(596,490),(15,48),-5,0,360,(249,185,90),9)
    def caption(f,box,scale):
        return [dict(x=604-box[0]-12,y=424-box[1]-4,w=24,h=8,text="실험 해안")]
    monkeypatch.setattr(reader,"region",caption)
    reader.return_label="다른 지도"
    assert not reader.hub(im,"hideout").targets
    reader.return_label="실험 해안"
    scene=reader.hub(im,"hideout")
    assert scene.targets==(Target("ring",(604,424)),)
    assert not reader.hub(im,"town").targets
    assert not any(p.point==(596,490) for p in options(scene,()))
    im[:]=0
    assert not reader.hub(im,"hideout").targets
    cv2.line(im,(590,440),(610,536),(247,192,112),10)
    assert reader.hub(im,"hideout").targets==(Target("ring",(604,424)),)
    reader.return_label="다른 지도"
    assert not reader.hub(im,"hideout").targets


def test_dodge_direction_is_an_ai_choice_and_is_not_attack_evidence():
    from play_runtime.vision_score_scene import aim_relation
    from play_runtime.vision_actions import _resolve_point
    scene=Scene("field",bars=((480,176,50),))
    choices=options(scene,("dodge",))
    rolls=[c for c in choices if c.keys==("dodge",)]
    assert len(set(p.point for p in rolls))>=8
    frame=np.zeros((576,960,3),np.uint8)
    for c in rolls:
        x,y=c.point
        assert not aim_relation(c,scene.bars)
        prediction={"keys":["dodge"],"confidence":.25,"cursor":[x/960,y/576]}
        assert _resolve_point(prediction,{"client":(0,0,960,576)},frame,sampled=c)[0]=={"x":x,"y":y}


def test_ring_requires_hollow_portal_not_a_glowing_spot():
    import cv2
    from play_runtime.vision_score_scene import rings
    image = np.zeros((576,960,3), np.uint8)
    cv2.circle(image, (360,250), 48, (247,195,104), -1)
    assert not rings(image)
    cv2.ellipse(image, (520,210), (44,56), 0,0,360, (247,195,104), 11)
    assert len(rings(image)) == 1
    assert abs(rings(image)[0][0] - 520) <= 5


def test_private_stash_caption_allows_glyph_edge_variation_but_never_guild(monkeypatch):
    from play_runtime.vision_score_scene import Reader
    frame=np.full((576,960,3),17,np.uint8)
    frame[300:311,393:418:2]=190
    r=Reader()
    def text(frame,box,scale):
        return [{"text":"보관함" if scale==2. else "보관힘"}]
    monkeypatch.setattr(r,"region",text)
    assert list(r._landmark_targets(frame))==[Target("stash",(405,305))]
    monkeypatch.setattr(r,"region",lambda *a:[{"text":"길드 보관함"}])
    assert not list(r._landmark_targets(frame))
    monkeypatch.setattr(r,"region",lambda *a:[{"text":"길드"},{"text":"보관함"}])
    assert not list(r._landmark_targets(frame))


def test_landmark_targets_excludes_split_guild_and_relic_stash_prefixes(monkeypatch):
    from play_runtime.vision_score_scene import Reader
    frame = np.full((576, 960, 3), 17, np.uint8)
    frame[300:311, 393:418:2] = 190
    r = Reader()
    for prefix in ("길드 보관함", "기드보관함", "유물 보관함"):
        def split_ocr(_f, box, scale, pref=prefix):
            if box[2] - box[0] <= 55:
                return [{"text": "보관함"}]
            assert box[0] <= 405 - 64 and int(box[2]) <= 405 + 26 // 2 + 4
            return [{"text": pref}]
        monkeypatch.setattr(r, "region", split_ocr)
        assert not list(r._landmark_targets(frame))
    monkeypatch.setattr(r, "region", lambda _f, box, _s: [{"text": "보관함"}])
    assert list(r._landmark_targets(frame)) == [Target("stash", (405, 305))]


def test_landmark_targets_ignores_adjacent_guild_stash_on_the_right(monkeypatch):
    from play_runtime.vision_score_scene import Reader
    frame = np.full((576, 960, 3), 17, np.uint8)
    frame[300:311, 393:418:2] = 190
    r = Reader()

    def region(_f, box, _s):
        if box[0] < 380 and int(box[2]) > 421:
            return [{"text": "보관함"}, {"text": "길드 보관함"}]
        return [{"text": "보관함"}]

    monkeypatch.setattr(r, "region", region)
    assert list(r._landmark_targets(frame)) == [Target("stash", (405, 305))]


def test_device_caption_is_read_locally_without_scanning_names_or_map_text(monkeypatch):
    from play_runtime.vision_score_scene import Reader
    frame = np.full((576,960,3), 21, np.uint8)
    frame[90:98,245:275:2] = 185
    frame[260:264,330:352] = 210
    reader = Reader()
    def read(image, scale):
        assert image.shape == (20,50,3)
        return [{"text":"지도 장치"}]
    monkeypatch.setattr(reader,"read_text",read)
    assert reader.hub(frame,"hideout").targets == (Target("device",(259,94)),)
    monkeypatch.setattr(reader,"read_text",lambda *a:[{"text":"길드 보관함"}])
    assert reader.hub(frame,"hideout").targets == ()


def test_portal_eye_is_not_lost_when_outer_halo_merges_with_ice():
    import cv2
    from play_runtime.vision_score_scene import rings
    image = np.zeros((576,960,3),np.uint8)
    cv2.rectangle(image,(230,240),(467,372),(233,201,135),-1)
    cv2.ellipse(image,(500,214),(38,46),17,0,360,(253,230,128),12)
    detected = rings(image)
    assert len(detected) == 1 and abs(detected[0][0]-500) <= 3
    image[:] = 0
    cv2.ellipse(image,(500,214),(38,46),17,0,360,(201,198,194),12)
    assert not rings(image)


def test_globe_and_lower_item_tray_do_not_become_atlas_nodes():
    from play_runtime.vision_score_scene import Reader
    from play_runtime.vision_atlas_mapping import AtlasObservation, AtlasNodeCandidate
    im = np.zeros((576,960,3), np.uint8)
    pts=[(79,493), (561,488), (410,188)]
    obs=AtlasObservation("hideout",atlas_ui_open=True,
                         atlas_nodes=tuple(AtlasNodeCandidate(str(x),x/960,y/576) for x,y in pts))
    assert Reader().atlas(im,obs,None).targets == (Target("node",(410,188)),)


def test_activate_requires_the_label_and_gold_background_at_its_real_position():
    from play_runtime.vision_score_scene import activation_point,_TRAVEL
    for x,y in [(410,429),(401,389)]:
        frame = np.zeros((576,960,3),np.uint8)
        frame[y-10:y+10,x-24:x+24] = (20,43,53)
        assert activation_point(frame,(398,y-97)) is None
        region = frame[y-6:y+6,x-9:x+9]
        region[_TRAVEL>0] = (114,211,225)
        assert activation_point(frame,(398,y-97)) == (x,y)
        frame[:] = frame[:,:,2,None]
        assert activation_point(frame,(398,y-97)) is None


def test_policy_sampling_is_not_demo_confidence_and_cannot_override_safety():
    from play_runtime.vision_actions import _resolve_point
    frame = np.zeros((576,960,3), np.uint8)
    shot = {"client": (0,0,960,576)}
    scene = Scene("field",bars=((480,151,45),))
    choice = next(item for item in options(scene, ("mouse_right",)) if item.keys)
    x, y = choice.point
    pred = {"keys": list(choice.keys), "confidence": .03, "cursor": [x/960,y/576]}
    assert _resolve_point(pred,shot,frame)[1] == "low_confidence"
    assert _resolve_point(pred,shot,frame, sampled=choice)[0] == {"x":x,"y":y}
    pred["cursor"] = [.85,.33]
    assert _resolve_point(pred,shot,frame, sampled=choice)[0] is None
    pred["cursor"] = [x/960,y/576]
    pred["keys"] = ["skill_2"]
    assert _resolve_point(pred,shot,frame, sampled=choice)[0] is None


def test_unsafe_field_only_blocks_pause_and_keeps_chat_close_only():
    from play_runtime.vision_score_scene import Reader, Target, options
    frame = np.zeros((576, 960, 3), np.uint8)
    assert Reader().read(frame, "combat", "일시정지 메뉴 또는 대화창", None, False, False) is not None
    chat_sc = Reader().read(frame, "combat", "채팅 입력창", None, False, False)
    assert chat_sc is not None and "chat_open" in chat_sc.signals
    assert Target("close", (480, 120)) in chat_sc.targets
    opts = options(chat_sc, {"move_up": "move_up", "skill_2": "Ice_Shot"})
    assert all(o.kind not in ("play", "panel") for o in opts)
    assert any(o.kind == "click" and o.label == "close" and o.point == (480, 120) for o in opts)


@pytest.mark.parametrize("detail", ["생명력 확인 실패", "HUD 미감지", "메뉴 또는 패널"])
def test_non_pause_field_remains_observable_scene(detail):
    from play_runtime.vision_score_scene import Reader
    frame = np.zeros((576,960,3), np.uint8)
    scene = Reader().read(frame, "combat", detail, None, False, False)
    assert scene is not None and scene.screen == "field"


def test_zero_hp_with_verified_death_and_revive_text_survives_numeric_ocr_failure(monkeypatch):
    from play_runtime import vision_score_scene as mod
    reader = mod.Reader()
    frame = np.zeros((576,960,3), np.uint8)
    frame[388:397,451:520,2] = 195
    rows = [{"text":"사망했습니다", "x":25,"y":10,"w":91,"h":18},
            {"text":"개그표언黛이서부활", "x":48,"y":50,"w":66,"h":8}]
    monkeypatch.setattr(reader, "read_text",lambda *a: rows)
    monkeypatch.setattr(mod.vision_io_core, "estimate_hp_mp_ratio_bgr",lambda f:(0.,.4))
    found = reader.read(frame,"combat","생명력 확인 실패",None,False,False)
    assert found.screen == "death" and found.targets == (Target("revive",(491,429)),)
    chat_death = reader.read(frame,"combat","채팅 입력창",None,False,False)
    assert chat_death is not None and "chat_open" in chat_death.signals
    rows.pop()
    assert reader.read(frame,"combat","생명력 확인 실패",None,False,False).screen == "field"
    monkeypatch.setattr(mod.vision_io_core, "estimate_hp_mp_ratio_bgr",lambda f:(.01,.4))
    assert reader.read(frame,"combat","사망 화면",None,False,False).screen == "field"


def test_ambiguous_header_needs_numeric_zero_and_both_death_controls(monkeypatch):
    from play_runtime import vision_score_scene as mod
    reader=mod.Reader()
    f=np.zeros((576,960,3),np.uint8)
    f[388:397,451:520,2]=195
    reader.bind(f,f)
    hp=[{"text":"생명력"},{"text":"0/1,426"}]
    modal=[{"text":"사망했습니다","x":25,"y":10,"w":91,"h":18},
           {"text":"체크포인트에서 부활","x":48,"y":50,"w":66,"h":8}]
    monkeypatch.setattr(reader,"region",lambda frame,box,scale:hp if box[0]==15 else modal)
    monkeypatch.setattr(mod.vision_io_core,"estimate_hp_mp_ratio_bgr",lambda f:(0.,.9))
    def verify():
        return reader.read(f,"combat","메뉴 또는 패널",None,True,False)
    assert verify().targets==(Target("revive",(491,429)),)
    chat_v = reader.read(f,"combat","채팅 입력창",None,True,False)
    assert chat_v is not None and "chat_open" in chat_v.signals
    monkeypatch.setattr(mod.vision_io_core,"estimate_hp_mp_ratio_bgr",lambda f:(.05,.9))
    assert verify().screen == "field"
    monkeypatch.setattr(mod.vision_io_core,"estimate_hp_mp_ratio_bgr",lambda f:(0.,.9))
    modal.pop()
    assert verify().screen == "field"


def test_original_client_region_is_used_for_ocr_and_is_bound_to_same_frame(monkeypatch):
    from play_runtime.vision_score_scene import Reader
    from play_runtime import demo_recording
    reader = Reader()
    raw = np.zeros((1398,2578,3),np.uint8)
    raw[38:1389,9:2569] = 67
    shot = dict(cropWidth=2578,cropHeight=1398,cropX=-9,cropY=-9,cursorX=0,cursorY=30)
    rect = (0,29,2560,1351)
    original = demo_recording.client_view(shot, raw, rect)
    assert original.shape == (1351,2560,3)
    assert original.min() == 67 and np.shares_memory(raw,original)
    frame = np.zeros((576,960,3), np.uint8)
    sizes = []
    def read(patch,scale):
        sizes.append(patch.shape[:2])
        return [{"x":40,"w":160,"y":117,"h":20,"text":"부활"}]
    monkeypatch.setattr(reader, "read_text",read)
    reader.bind(frame, original)
    result = reader.region(frame,(410,375,560,455),4.)
    assert sizes[-1] == (187,400)
    assert abs(result[0]["y"] - 50) <= 1
    reader.region(frame.copy(),(410,375,560,455),4.)
    assert sizes[-1] == (80,150)
    with pytest.raises(demo_recording._End):
        demo_recording.client_view(shot,raw[:-1],rect)


def test_reader_warmup_does_not_require_or_publish_a_live_frame(monkeypatch):
    from play_runtime.vision_score_scene import Reader
    calls = []
    reader = Reader()
    monkeypatch.setattr(reader, "read_text", lambda image, scale: calls.append(image.max()))
    reader.warmup()
    assert calls == [0]
    assert reader.frame is None and reader.original is None


def test_local_caption_on_blue_floor_is_offered_only_when_verified(monkeypatch):
    from play_runtime.vision_score_scene import Reader
    reader = Reader()
    shot = np.zeros((576,960,3),np.uint8)
    shot[141:218,302:390] = (249,163,91)
    shot[174:187,330:355] = 15
    def read(patch, scale):
        return [{"text":"거점"}] if patch.shape[1] == 40 else []
    monkeypatch.setattr(reader, "read_text", read)
    scene = reader.hub(shot,"town")
    assert len(scene.targets) == 1 and scene.targets[0].name == "waypoint"
    assert abs(scene.targets[0].point[0]-342) < 3
    monkeypatch.setattr(reader, "read_text", lambda *args: [])
    assert reader.hub(shot,"town").targets == ()


def test_waypoint_sidebar_can_only_hover_until_verified_hideout(monkeypatch):
    import cv2
    from play_runtime.vision_score_scene import Reader
    from play_runtime import vision_atlas_mapping as atlas
    reader = Reader()
    frame = np.zeros((576,960,3),np.uint8)
    for y in (170,201,232,263):
        cv2.circle(frame,(935,y),11,(147,178,201),2)
    monkeypatch.setattr(reader,"read_text",lambda *args: [])
    proposed = options(reader.waypoint(frame, None), ())
    assert {a.kind for a in proposed} == {"wait","hover"}
    monkeypatch.setattr(reader,"read_text",lambda *args: [{"text":"클릭하여 은신처로 이동"}])
    proposed = options(reader.waypoint(frame, (935,170)), ())
    assert any(a.kind == "click" and a.label == "hideout" for a in proposed)
    for text in ("클릭하면 길드 은신처로 이동합니다", "클릭하면 길드은신처로 이동합니다.",
                 "Click to travel to your Guild Hideout", "클릭하면 길드 은신처를 선택합니다.",
                 "클릭하면 영혼의 우물로 이동합니다.", "은신처"):
        monkeypatch.setattr(reader,"read_text",lambda *a: [{"text":text}])
        assert not any(a.kind == "click" for a in options(reader.waypoint(frame,(935,170)),()))
    monkeypatch.setattr(atlas,"_detect_inventory_panel_header",lambda *args,**kwargs: True)
    assert reader.waypoint(frame,(935,170)) is None


def test_hideout_waypoint_is_not_an_atlas_even_with_matching_top_chrome(monkeypatch):
    from play_runtime.vision_score_scene import Reader
    from play_runtime import vision_atlas_mapping as atlas
    frame = np.ones((576,960,3),np.uint8)
    reader = Reader()
    monkeypatch.setattr(atlas,"_detect_atlas_top_chrome",lambda *args:True)
    monkeypatch.setattr(reader,"read_text",lambda *args: [{"text":"순간이동"}])
    scene = reader.read(frame,"hideout","메뉴 또는 패널",None,False,False)
    assert scene.screen == "waypoint" and not scene.signals
    monkeypatch.setattr(reader,"read_text",lambda *args: [])
    assert reader.read(frame,"hideout","메뉴 또는 패널",None,False,False) is None


def test_waypoint_caption_does_not_include_the_icon_in_text(monkeypatch):
    import cv2
    from play_runtime.vision_score_scene import Reader
    r = Reader()
    frame = np.zeros((576,960,3),np.uint8)
    cv2.circle(frame,(941,187),11,(147,178,201),2)
    def read(image,scale):
        return [{"text": "클릭하면 은신처로 이동합니다" + (" 十" if image.any() else "")}]
    monkeypatch.setattr(r, "read_text", read)
    assert any(t.name == "hideout" for t in r.waypoint(frame,(941,187)).targets)


def test_life_text_beats_orb_area_and_single_ocr_failure_is_not_healing(monkeypatch):
    from play_runtime.vision_score_scene import Reader
    f = np.zeros((576,960,3),np.uint8)
    r=Reader()
    lines=["생명력","300/1,426"]
    monkeypatch.setattr(r,"region",lambda *a:[{"text":s} for s in lines])
    assert r.life_ratio(f,.043) == pytest.approx(300/1426)
    for bad in ("마나 303/710","생명력 1820/1426","생명력 9/14","생명력 300,fl국26","생명력 300/126"):
        lines[:]=[bad]
        assert r.life_ratio(f,.51) == pytest.approx(300/1426)
    lines[:]=["생명력 1,426/1,426"]
    assert r.life_ratio(f,.971)==1.
    lines[:]=["생명력 300/1,426"]
    assert r.life_ratio(f,.043)==pytest.approx(300/1426)


def test_only_a_current_life_reading_confirms_the_combat_threshold(monkeypatch):
    from play_runtime import vision_score_scene as sc
    reader = sc.Reader()
    frame = np.zeros((576,960,3),np.uint8)
    reader.bind(frame,frame,1.)
    lines = [{"text":"생명력 300/1,426"}]
    monkeypatch.setattr(reader,"region",lambda *args:lines)
    monkeypatch.setattr(reader,"field",lambda *args:sc.Scene("field"))
    monkeypatch.setattr(sc.vision_io_core,"estimate_hp_mp_ratio_bgr",lambda _: (.22,.67))
    fresh = reader.read(frame,"combat","",None,False,False)
    assert "life_confirmed" in fresh.signals
    lines.clear()
    cached = reader.read(frame,"combat","",None,False,False)
    assert cached.life == fresh.life and "life_confirmed" not in cached.signals
    reader.close()


def test_atlas_requires_compatible_tier_and_never_aims_behind_a_travel_only_panel(monkeypatch):
    from play_runtime import vision_score_scene as sc
    from play_runtime.vision_atlas_mapping import AtlasObservation,AtlasNodeCandidate
    reader=sc.Reader()
    f=np.full((576,960,3),42,np.uint8)
    f[9:22,594:607]=(18,33,199)
    reader.bind(f,f)
    node=AtlasNodeCandidate("n",.48,.36)
    generic=AtlasObservation(zone_kind="hideout",atlas_ui_open=True,atlas_nodes=(node,),inventory_open=False)
    monkeypatch.setattr(sc,"activation_point",lambda *_:(425,290))
    monkeypatch.setattr(reader,"region",lambda *args:[{"text":"이동"}])
    special=reader.atlas(f,generic,None)
    assert "travel_only" in special.signals and {t.name for t in special.targets}=={"close"}
    monkeypatch.setattr(sc,"activation_point",lambda *_:None)
    assert "node" in {t.name for t in reader.atlas(f,generic,None).targets}
    panel=AtlasObservation(zone_kind="hideout",atlas_ui_open=True,atlas_node_selected=True,
                           waystone_slot_point=(.43,.55),inventory_open=True,unidentified_slots=((.72,.68),))
    monkeypatch.setattr(sc,"stamped_cells",lambda *_:((691,392),))
    monkeypatch.setattr(reader,"item_tier",lambda *_:1)
    monkeypatch.setattr(reader,"region",lambda *args:[{"text":"입장 조건 경로석 (6등급) 이상"}])
    blocked=reader.atlas(f,panel,(691,392))
    assert "tier_incompatible" in blocked.signals and {t.name for t in blocked.targets}=={"close"}
    monkeypatch.setattr(reader,"region",lambda *args:[{"text":"몬스터 레벨 65"}])
    assert "stone" in {t.name for t in reader.atlas(f,panel,(691,392)).targets}


def test_loading_atlas_does_not_offer_the_close_button_before_terrain_arrives():
    from play_runtime.vision_score_scene import Reader
    from play_runtime.vision_atlas_mapping import AtlasObservation
    im=np.zeros((576,960,3),np.uint8)
    im[9:22,594:607]=(18,33,199)
    reader=Reader()
    reader.bind(im,im)
    obs=AtlasObservation(zone_kind="hideout",atlas_ui_open=True,inventory_open=False)
    assert reader.atlas(im,obs,None) is None
    im[125:340,280:560]=(41,60,76)
    assert reader.atlas(im,obs,None).targets==(Target("close",(600,15)),)


def test_waypoint_close_is_a_choice_only_when_red_x_is_present():
    from play_runtime.vision_score_scene import Reader
    r = Reader()
    frame = np.zeros((576,960,3), np.uint8)
    assert not any(c.label == "close" for c in options(r.waypoint(frame,None),()))
    frame[9:22,594:607] = (18,33,199)
    offered = options(r.waypoint(frame,None),())
    assert any(c.kind == "click" and c.label == "close" and c.point == (600,15) for c in offered)
    assert any(c.kind == "wait" for c in offered)


def test_moving_attack_uses_observed_target_and_ignores_unconfirmed_motion():
    scene = Scene("field",bars=((640,261,42),),motion=((700,288),(930,178),(840,447)))
    choices = options(scene,("move_left","move_up","mouse_right"))
    combos = [c for c in choices if set(c.keys) == {"mouse_right","move_left"}]
    assert any(item.point == (640,285) for item in combos)
    assert {item.point for item in combos} == {(640,285)}
    assert all(item.point not in scene.motion for item in choices)


def test_town_waypoint_does_not_run_full_screen_ocr_or_override_inventory_guard(monkeypatch):
    from play_runtime import vision_score_scene as mod
    from play_runtime import vision_atlas_mapping as atlas
    frame = np.zeros((576,960,3),np.uint8)
    r = mod.Reader()
    monkeypatch.setattr(mod,"_waypoint",lambda *a:None)
    monkeypatch.setattr(r,"read_text",lambda *a: pytest.fail("whole scene was scanned"))
    assert not r.hub(frame,"town").targets
    monkeypatch.setattr(mod,"_waypoint",lambda *a:(765,164))
    assert not any(a.label == "waypoint" for a in options(Scene("town",(Target("waypoint",(765,164)),)),()))
    scene = r.read(frame,"town","",None,False,False)
    assert any(a.label == "waypoint" for a in options(scene,()))
    monkeypatch.setattr(atlas,"_detect_inventory_panel_header",lambda *a,**kw: True)
    assert r.read(frame,"town","",None,False,False) is None


@pytest.mark.parametrize("distance,icon",[(282,24),(282,47),(350,24)])
def test_lower_map_stash_is_measured_but_never_becomes_a_click_coordinate(distance,icon):
    from play_runtime.vision_score_scene import landmark_offset,_TEXT,options
    frame=np.zeros((1351,2560,3),np.uint8)
    cy,cx=round(1351*.485),1280
    frame[cy-3:cy+3,cx-3:cx+3]=(0,160,220)
    glyph=_TEXT["stash"]
    x,y=cx+31,cy+distance
    frame[y:y+glyph.shape[0],x:x+glyph.shape[1]]=glyph[:,:,None]
    assert landmark_offset(frame,"stash") is None
    frame[y+icon:y+icon+7,x+12:x+20]=(97,124,153)
    point=landmark_offset(frame,"stash")
    assert point==(46,distance+5)
    assert not any(c.point for c in options(Scene("hideout",offset=point),("move_left",)))


def test_tab_observation_is_not_a_click_target_and_needs_center_and_icon():
    from play_runtime.vision_score_scene import landmark_offset, _TEXT, options
    frame = np.zeros((1351,2560,3), np.uint8)
    cy, cx = round(1351*.485),1280
    glyph = _TEXT["waypoint"]
    x,y = cx+150,cy-88
    frame[y:y+glyph.shape[0],x:x+glyph.shape[1]] = glyph[:,:,None]
    assert landmark_offset(frame,"waypoint") is None
    frame[cy-3:cy+3,cx-3:cx+3] = (0,160,220)
    assert landmark_offset(frame,"waypoint") is None
    frame[y+24:y+31,x+12:x+20] = (250,116,70)
    offset = landmark_offset(frame,"waypoint")
    assert offset and 150 < offset[0] < 180 and -87 < offset[1] < -56
    assert not any(o.point for o in options(Scene("town",offset=offset),("move_left",)))
    assert landmark_offset(frame,"device") is None


def _draw_workbench_modal(frame, x, y, w=264, h=110):
    import cv2
    sx, sy = frame.shape[1] / 960., frame.shape[0] / 576.
    hdr_h = max(24, round(32 * sy))
    frame[y:y + h, x:x + w] = 28
    frame[y:y + hdr_h, x:x + w] = (68, 108, 130)
    frame[y + hdr_h, x:x + w] = (95, 135, 155)
    frame[y + h - 1, x:x + w] = (145, 165, 175)
    cx, cy = x + w - max(16, round(20 * sx)), y + hdr_h // 2
    cv2.circle(frame, (cx, cy), max(6, round(8 * sx)), (40, 40, 185), -1)
    return cx, cy


def test_workbench_modal_not_blocked_as_pause_menu_and_exposes_close_target(monkeypatch, tmp_path):
    from play_runtime import demo_recording as demo
    from play_runtime.vision_score_scene import ACTION_DIM, STATE_DIM, Reader, action_groups, features, options
    from play_runtime.vision_score_policy import InterfaceValue, ScorePolicy
    from play_runtime.vision_waystone_supply import WaystoneSupply, observe_supply_scene
    import play_runtime.vision_score_scene as vss

    centered = np.zeros((576, 960, 3), np.uint8)
    cx, cy = _draw_workbench_modal(centered, 348, 188)

    class _StubReader(Reader):
        def read_text(self, image, scale=1., detail=False):
            sx = max(1., image.shape[1] / 258.)
            return [{"text": "분해 작업대", "x": 80, "y": 8, "w": round(64 * sx), "h": round(14 * sx)}]

    stub = _StubReader()
    monkeypatch.setattr(vss, "_WORKBENCH_READER", stub, raising=False)

    assert not demo._pause_menu(centered)
    stub.bind(centered, centered, None)
    scene = stub.read(centered, "hideout", "", None, False, False, private_hub=True)
    assert scene is not None and scene.screen == "hideout"
    assert "workbench_modal" in scene.signals
    assert [t.name for t in scene.targets] == ["close"]
    assert max(abs(scene.targets[0].point[0] - cx), abs(scene.targets[0].point[1] - cy)) <= 2
    bounds = ("move_up", "move_down", "move_left", "move_right")
    opts = options(scene, bounds)
    assert [o.label for o in opts if o.kind == "click"] == ["close", "close"]
    assert sum(1 for o in opts if o.kind == "play") == 8

    x, v = features(centered, scene, opts, [0.] * 96, None)
    policy = ScorePolicy(tmp_path, STATE_DIM, ACTION_DIM, group_by=action_groups, seed=1)
    iv = InterfaceValue(None)
    labels = ["close"]
    names = ["wait" if o.kind == "wait" else (f"{o.kind}/{o.label}" if o.label else "+".join(o.keys)) for o in opts]
    close_idx = next(i for i, o in enumerate(opts) if o.label == "close")
    wait_idx = next(i for i, o in enumerate(opts) if o.kind == "wait")
    for step in range(4):
        iv.observe({"screen": "hideout", "signals": ["workbench_modal"], "labels": labels,
                    "source": "score_policy", "ack": True, "session": 1, "captured": float(step),
                    "action": "click/close", "event": "decision"})
        iv.observe({"screen": "hideout", "signals": ["workbench_modal"], "labels": labels,
                    "source": "score_policy", "ack": True, "session": 1, "captured": float(step),
                    "action": "click/close", "event": "result", "scores": {"delay": .8}})
        iv.observe({"screen": "hideout", "signals": ["workbench_modal"], "labels": labels,
                    "source": "score_policy", "ack": True, "session": 1, "captured": 10. + step,
                    "action": "wait", "event": "decision"})
        iv.observe({"screen": "hideout", "signals": ["workbench_modal"], "labels": labels,
                    "source": "score_policy", "ack": True, "session": 1, "captured": 10. + step,
                    "action": "wait", "event": "result", "scores": {"delay": -.2}})
        policy.update(x, v[close_idx], .8, x, v)
        policy.update(x, v[wait_idx], -.2, x, v)
    adv, cw = iv.estimate("hideout", ("workbench_modal",), labels, names)
    probs = policy.probabilities(x, v, advantage=adv, context_weight=cw)
    p_close = sum(probs[i] for i, o in enumerate(opts) if o.label == "close")
    p_wait = sum(probs[i] for i, o in enumerate(opts) if o.kind == "wait")
    p_play = sum(probs[i] for i, o in enumerate(opts) if o.kind == "play")
    assert p_close > .7 and p_close > p_wait and p_close > p_play

    supply = WaystoneSupply(tmp_path)
    supply.observe("HideoutShrine:1", "atlas", 1., slot_empty=True)
    kept = observe_supply_scene(supply, stub, centered, scene, None, "", True, "HideoutShrine:1", 2.)
    assert kept == scene

    scaled_2560 = np.zeros((1351, 2560, 3), np.uint8)
    _draw_workbench_modal(scaled_2560, round(470 * 2560 / 960), round(245 * 1351 / 576),
                          w=round(264 * 2560 / 960), h=round(110 * 1351 / 576))
    import cv2
    downscaled = cv2.resize(scaled_2560, (960, 576), interpolation=cv2.INTER_AREA)
    assert not demo._pause_menu(downscaled)
    stub.bind(downscaled, scaled_2560, None)
    scaled_scene = stub.read(downscaled, "hideout", "", None, False, False, private_hub=True)
    assert scaled_scene is not None and [t.name for t in scaled_scene.targets] == ["close"]

    bg_with_pause = np.full((576, 960, 3), 20, dtype=np.uint8)
    _draw_workbench_modal(bg_with_pause, 470, 245)
    for y0 in (135, 162, 189, 216, 243, 270):
        bg_with_pause[y0:y0 + 16, 408:552] = 55
        bg_with_pause[y0, 408:552] = 150
        bg_with_pause[y0 + 16, 408:552] = 150
    assert demo._pause_menu(bg_with_pause)

    bg_with_dialog = np.zeros((576, 960, 3), np.uint8)
    _draw_workbench_modal(bg_with_dialog, 470, 245)
    bg_with_dialog[118:322, 408:552] = 25
    bg_with_dialog[[148, 288], 408:552] = 130
    bg_with_dialog[183:203, 428:528:3] = 170
    assert not demo._pause_menu(bg_with_dialog)

    split_modal = np.zeros((576, 960, 3), np.uint8)
    scx, scy = _draw_workbench_modal(split_modal, 325, 187)
    cv2.line(split_modal, (scx - 6, scy - 6), (scx + 6, scy + 6), (118, 154, 181), 2)
    cv2.line(split_modal, (scx - 6, scy + 6), (scx + 6, scy - 6), (118, 154, 181), 2)
    split_modal[scy - 7:scy - 3, scx - 7:scx + 8] = (118, 154, 181)
    assert not demo._pause_menu(split_modal)
    stub.bind(split_modal, split_modal, None)
    split_scene = stub.read(split_modal, "hideout", "", None, False, False, private_hub=True)
    assert split_scene is not None and [t.name for t in split_scene.targets] == ["close"]

    left_modal = np.zeros((576, 960, 3), np.uint8)
    lcx, lcy = _draw_workbench_modal(left_modal, 106, 187)
    assert 340 <= lcx <= 360
    stub.bind(left_modal, left_modal, None)
    left_scene = stub.read(left_modal, "hideout", "", None, False, False, private_hub=True)
    assert left_scene is not None and [t.name for t in left_scene.targets] == ["close"]
    assert max(abs(left_scene.targets[0].point[0] - lcx), abs(left_scene.targets[0].point[1] - lcy)) <= 2

    minimap_pin = np.full((576, 960, 3), 75, np.uint8)
    cv2.circle(minimap_pin, (515, 320), 6, (30, 30, 185), -1)
    class _PinReader(Reader):
        def read_text(self, image, scale=1., detail=False):
            return [{"text": "분해 작업대", "x": 120, "y": 10, "w": 20, "h": 6}]
    pin_stub = _PinReader()
    pin_stub.bind(minimap_pin, minimap_pin, None)
    assert vss.workbench_modal_close(minimap_pin, pin_stub) is None

    pin_with_dark_bg = np.zeros((576, 960, 3), np.uint8)
    pin_with_dark_bg[290:380, 300:540] = 24
    pin_with_dark_bg[308:328, 300:540] = (68, 108, 130)
    cv2.circle(pin_with_dark_bg, (515, 320), 6, (30, 30, 185), -1)
    assert vss.workbench_modal_close(pin_with_dark_bg, pin_stub) is None

    crowd_modal = np.zeros((576, 960, 3), np.uint8)
    cmx, cmy = _draw_workbench_modal(crowd_modal, 325, 187)
    assert vss.workbench_modal_close(crowd_modal, None) == (cmx, cmy)

    noisy_modal = np.zeros((576, 960, 3), np.uint8)
    nx, ny = _draw_workbench_modal(noisy_modal, 348, 188)
    class _NoisyTitleReader(Reader):
        def read_text(self, image, scale=1., detail=False):
            return [{"text": "7", "x": 85, "y": 10, "w": 7, "h": 11},
                    {"text": "문해 작업대", "x": 130, "y": 5, "w": 56, "h": 18}]
    noisy_stub = _NoisyTitleReader()
    monkeypatch.setattr(vss, "_WORKBENCH_READER", noisy_stub, raising=False)
    assert vss.workbench_modal_close(noisy_modal, noisy_stub) == (nx, ny)
    assert not demo._pause_menu(noisy_modal)

    class _SplitTitleReader(Reader):
        def read_text(self, image, scale=1., detail=False):
            return [{"text": "7", "x": 40, "y": 10, "w": 7, "h": 11},
                    {"text": "제련 장인의", "x": 90, "y": 8, "w": 42, "h": 14},
                    {"text": "작업대", "x": 135, "y": 9, "w": 26, "h": 13}]
    split_title_stub = _SplitTitleReader()
    assert vss.workbench_modal_close(noisy_modal, split_title_stub) == (nx, ny)


def test_workbench_modal_linear_resize_fallback_recovers_when_wide_4x_ocr_garbles(monkeypatch):
    from play_runtime import demo_recording as demo
    import play_runtime.vision_score_scene as vss
    from play_runtime.vision_score_scene import Reader

    modal = np.zeros((576, 960, 3), np.uint8)
    mx, my = _draw_workbench_modal(modal, 348, 188)

    class _LinearGarbleReader(Reader):
        def region(self, frame, box, scale=1.):
            if scale == 4. and (box[2] - box[0]) >= 220:
                return [{"text": "분하작업:ll 고수,", "x": 158, "y": 16, "w": 72, "h": 10}]
            return [{"text": "문하 작업대", "x": 78, "y": 10, "w": 45, "h": 10}]

    stub = _LinearGarbleReader()
    monkeypatch.setattr(vss, "_WORKBENCH_READER", stub, raising=False)
    assert vss.workbench_modal_close(modal, None) == (mx, my)
    assert not demo._pause_menu(modal)
    stub.bind(modal, modal, None)
    scene = stub.read(modal, "hideout", "", None, False, False, private_hub=True)
    assert scene is not None and "workbench_modal" in scene.signals
    assert [t.name for t in scene.targets] == ["close"]

    class _LinearSplitGarbleReader(Reader):
        def region(self, frame, box, scale=1.):
            if scale == 4. and (box[2] - box[0]) >= 220:
                return [{"text": "분하작업:ll 고수,", "x": 158, "y": 16, 'w': 72, 'h': 10}]
            return [{"text": "문하", "x": 78, "y": 10, "w": 18, "h": 10},
                    {"text": "작업대", "x": 98, "y": 10, "w": 24, "h": 10}]

    monkeypatch.setattr(vss, "_WORKBENCH_READER", _LinearSplitGarbleReader(), raising=False)
    assert vss.workbench_modal_close(modal, None) == (mx, my)
    assert not demo._pause_menu(modal)

    dialog = np.zeros((576, 960, 3), np.uint8)
    dmx, dmy = _draw_workbench_modal(dialog, 348, 188)
    class _NpcDialogReader(Reader):
        def region(self, frame, box, scale=1.):
            return [{"text": "도리아니", "x": 90, "y": 10, "w": 40, "h": 12}]
    monkeypatch.setattr(vss, "_WORKBENCH_READER", _NpcDialogReader(), raising=False)
    assert vss.workbench_modal_close(dialog, None) == (dmx, dmy)
    assert not demo._pause_menu(dialog)


def test_artificer_workbench_gold_filigree_garbled_title_recovers_and_never_false_triggers_on_esc(monkeypatch):
    import cv2
    from pathlib import Path
    from play_runtime import demo_recording as demo
    import play_runtime.vision_score_scene as vss
    from play_runtime.vision_score_scene import Reader

    modal = np.zeros((576, 960, 3), np.uint8)
    mx, my = _draw_workbench_modal(modal, 348, 188)

    for garbled in (
        "*특제던-장인의 작쳠[1墨",
        "(체련 장인의 작업e까\\",
        "상인의 작업하 하)구",
        "(되련 장인의 작업e까\\",
    ):
        class _ArtificerGarbleReader(Reader):
            def region(self, frame, box, scale=1.):
                return [{"text": garbled, "x": 40, "y": 8, "w": 86, "h": 15}]

        stub = _ArtificerGarbleReader()
        monkeypatch.setattr(vss, "_WORKBENCH_READER", stub, raising=False)
        assert vss.workbench_modal_close(modal, None) == (mx, my)
        assert not demo._pause_menu(modal)
        stub.bind(modal, modal, None)
        scene = stub.read(modal, "hideout", "", None, False, False, private_hub=True)
        assert scene is not None and "workbench_modal" in scene.signals
        assert [t.name for t in scene.targets] == ["close"]

    tall_fg_dlg = np.zeros((576, 960, 3), np.uint8)
    _draw_workbench_modal(tall_fg_dlg, 348, 84, h=280)
    tall_fg_dlg[150:310, 408:552] = 25
    tall_fg_dlg[[150, 310], 408:552] = 130
    tall_fg_dlg[200:215, 428:528:3] = 175
    assert not demo._pause_menu(tall_fg_dlg)

    fg2_42px_2btn = np.zeros((576, 960, 3), np.uint8)
    _draw_workbench_modal(fg2_42px_2btn, 348, 188)
    fg2_42px_2btn[198:304, 408:552] = 25
    fg2_42px_2btn[[198, 304], 408:552] = 130
    cv2.rectangle(fg2_42px_2btn, (416, 268), (470, 292), (120, 120, 120), 1)
    cv2.rectangle(fg2_42px_2btn, (490, 268), (544, 292), (120, 120, 120), 1)
    assert not demo._pause_menu(fg2_42px_2btn)

    dis_desc_57 = np.zeros((576, 960, 3), np.uint8)
    _draw_workbench_modal(dis_desc_57, 290, 192, h=155)
    dis_desc_57[209:267, 300:580] = 25
    dis_desc_57[[209, 267], 300:580] = 95
    dis_desc_57[224:248, 380:540:5] = 155
    assert vss.workbench_modal_close(dis_desc_57, None) is not None
    assert not demo._pause_menu(dis_desc_57)

    dis_real = Path(r"C:\Users\NX3GAMES\AppData\Local\Temp\poe2_disassembly_2560.png")
    if dis_real.exists():
        raw_d = cv2.imread(str(dis_real))
        frm_d = cv2.resize(raw_d, (960, 576), interpolation=cv2.INTER_LINEAR)
        rd_d = Reader()
        rd_d.bind(frm_d, raw_d, None)
        assert vss.workbench_modal_close(frm_d, rd_d) is not None
        assert not demo._pause_menu(frm_d)
        sc_d = rd_d.read(frm_d, "hideout", "", None, False, False, private_hub=True)
        assert sc_d is not None and "workbench_modal" in sc_d.signals
        assert [t.name for t in sc_d.targets] == ["close"]

    fg2_split62 = np.zeros((576, 960, 3), np.uint8)
    _draw_workbench_modal(fg2_split62, 348, 188)
    fg2_split62[198:296, 408:552] = 25
    fg2_split62[[198, 296], 408:552] = 130
    fg2_split62[220:232, 430:525:3] = 95
    cv2.rectangle(fg2_split62, (416, 261), (470, 285), (120, 120, 120), 1)
    cv2.rectangle(fg2_split62, (490, 261), (544, 285), (120, 120, 120), 1)
    assert not demo._pause_menu(fg2_split62)

    esc_menu = np.zeros((576, 960, 3), np.uint8)
    for idx in range(6):
        top = 132 + idx * 30
        esc_menu[top:top + 20, 412:548] = 85
        esc_menu[top + 2:top + 18, 414:546] = 28
    assert demo._pause_menu(esc_menu)
    assert vss.workbench_modal_close(esc_menu, None) is None

    monkeypatch.undo()
    watch = Path(r"C:\Users\NX3GAMES\AppData\Local\Temp\poe2-v478-watch")
    pause_img = watch / "v478_pause_chk.jpg"
    if pause_img.exists():
        raw_p = cv2.imread(str(pause_img))
        for interp in (cv2.INTER_AREA, cv2.INTER_LINEAR):
            frm_p = cv2.resize(raw_p, (960, 576), interpolation=interp)
            assert vss.workbench_modal_close(frm_p, None) is not None
            assert not demo._pause_menu(frm_p)
            rd = Reader()
            rd.bind(frm_p, raw_p, None)
            pt_b = vss.workbench_modal_close(frm_p, rd)
            assert pt_b is not None and abs(pt_b[0] - 598) <= 6 and abs(pt_b[1] - 97) <= 6
            sc_b = rd.read(frm_p, "hideout", "", None, False, False, private_hub=True)
            assert sc_b is not None and "workbench_modal" in sc_b.signals
            assert [t.name for t in sc_b.targets] == ["close"]
        fp_l = cv2.resize(raw_p, (960, 576), interpolation=cv2.INTER_LINEAR)
        sh = np.zeros_like(fp_l)
        sh[30:] = fp_l[:-30]
        pt_sh = vss.workbench_modal_close(sh, None)
        assert pt_sh is not None and abs(pt_sh[1] - 126) <= 6
        assert not demo._pause_menu(sh)
    for neg in (
        watch / "v478_w0.jpg",
        watch / "v478_w1.jpg",
        Path(r"C:\Users\NX3GAMES\AppData\Local\Temp\poe2-v477-rec\v477_r0.jpg"),
    ):
        if neg.exists():
            frm_n = cv2.resize(cv2.imread(str(neg)), (960, 576), interpolation=cv2.INTER_AREA)
            assert vss.workbench_modal_close(frm_n, None) is None


def test_landmark_targets_recovers_space_split_device_nameplate(monkeypatch):
    from play_runtime.vision_score_scene import Reader

    frame = np.full((576, 960, 3), 21, np.uint8)
    frame[46:54, 314:327:2] = 190
    frame[46:54, 331:344:2] = 190
    reader = Reader()
    monkeypatch.setattr(reader, "read_text", lambda image, scale=1.: [{"text": "지도 장치" if scale == 3. else "지도 장차"}])
    targets = list(reader._landmark_targets(frame))
    assert len(targets) == 1 and targets[0].name == "device"
    assert abs(targets[0].point[0] - 329) <= 2 and abs(targets[0].point[1] - 50) <= 2


def test_landmark_targets_finds_split_device_despite_preceding_noise_blob(monkeypatch):
    from play_runtime.vision_score_scene import Reader

    frame = np.full((576, 960, 3), 21, np.uint8)
    frame[46:54, 294:307:2] = 190
    frame[46:54, 314:327:2] = 190
    frame[46:54, 333:346:2] = 190
    reader = Reader()
    def mock_region(_f, box, scale):
        cx = (box[0] + box[2]) / 2.
        if abs(cx - 330) <= 4:
            return [{"text": "지도 장치"}]
        return [{"text": "수니지도"}]
    monkeypatch.setattr(reader, "region", mock_region)
    targets = list(reader._landmark_targets(frame))
    assert [t.name for t in targets] == ["device"]
    assert abs(targets[0].point[0] - 330) <= 2 and abs(targets[0].point[1] - 50) <= 2


def test_atlas_tree_tooltip_not_blocked_as_pause_menu_while_six_button_esc_still_blocks():
    import cv2
    from play_runtime import demo_recording as demo
    from play_runtime import vision_session

    frame = np.zeros((576, 960, 3), np.uint8)
    frame[4:38, 360:600] = (55, 75, 95)
    frame[10:28, 445:515] = (145, 165, 185)
    cv2.circle(frame, (600, 16), 7, (40, 40, 185), -1)
    frame[140:280, 408:552] = 24
    frame[139, 408:552] = 145
    frame[170, 408:552] = 140
    frame[280, 408:552] = 155

    assert not demo._pause_menu(frame)
    assert vision_session._score_frame_safety(frame) == ""

    esc_over_atlas = frame.copy()
    esc_over_atlas[118:322, 408:552] = 16
    for top in range(128, 298, 28):
        esc_over_atlas[top:top + 20, 408:552] = 44
        esc_over_atlas[[top, top + 19], 408:552] = (70, 110, 145)
    from play_runtime.vision_score_scene import Reader, options
    assert demo._pause_menu(esc_over_atlas)
    assert demo._esc_pause_menu(esc_over_atlas)
    assert demo._pause_menu_info(esc_over_atlas) == (True, None)
    assert vision_session._score_frame_safety(esc_over_atlas) == ""
    esc_sc = Reader().read(esc_over_atlas, "hideout", "", None, False, False, private_hub=True)
    assert esc_sc is not None and "esc_pause" in esc_sc.signals and "pause_dismiss" not in esc_sc.signals
    assert esc_sc.targets == ()
    esc_opts = options(esc_sc, {"move_up": "move_up"})
    assert [o.kind for o in esc_opts] == ["wait"]

    for dimmed in (True, False):
        dlg_over_atlas = np.zeros((576, 960, 3), np.uint8)
        dlg_over_atlas[4:38, 360:600] = (55, 75, 95)
        dlg_over_atlas[10:28, 445:515] = (145, 165, 185)
        cv2.circle(dlg_over_atlas, (600, 16), 7, (40, 40, 185), -1)
        if dimmed:
            dlg_over_atlas[118:322, 408:552] = 25
        else:
            dlg_over_atlas[118:148, 408:552] = 90
            dlg_over_atlas[148:289, 408:552] = 25
            dlg_over_atlas[289:322, 408:552] = 90
        dlg_over_atlas[[148, 288], 408:552] = 130
        dlg_over_atlas[183:203, 428:528:3] = 170
        assert not demo._pause_menu(dlg_over_atlas)
        assert vision_session._score_frame_safety(dlg_over_atlas) == ""

    btn_dlg_over_atlas = np.zeros((576, 960, 3), np.uint8)
    btn_dlg_over_atlas[4:38, 360:600] = (55, 75, 95)
    btn_dlg_over_atlas[10:28, 445:515] = (145, 165, 185)
    cv2.circle(btn_dlg_over_atlas, (600, 16), 7, (40, 40, 185), -1)
    btn_dlg_over_atlas[140:280, 408:552] = 24
    btn_dlg_over_atlas[139, 408:552] = 145
    btn_dlg_over_atlas[170, 408:552] = 140
    btn_dlg_over_atlas[252:270, 420:540] = 52
    btn_dlg_over_atlas[[252, 270], 420:540] = 145
    btn_dlg_over_atlas[280, 408:552] = 155
    assert not demo._pause_menu(btn_dlg_over_atlas)
    assert vision_session._score_frame_safety(btn_dlg_over_atlas) == ""


def test_atlas_split_two_button_dialog_blocks_and_korean_tooltips_pass():
    import os
    from pathlib import Path
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    from play_runtime import demo_recording as demo
    from play_runtime import vision_session

    two_btn_dlg = np.zeros((576, 960, 3), np.uint8)
    two_btn_dlg[4:38, 360:600] = (55, 75, 95)
    two_btn_dlg[10:28, 445:515] = (145, 165, 185)
    cv2.circle(two_btn_dlg, (600, 16), 7, (40, 40, 185), -1)
    two_btn_dlg[140:280, 408:552] = 24
    two_btn_dlg[139, 408:552] = 145
    two_btn_dlg[170, 408:552] = 140
    two_btn_dlg[280, 408:552] = 155
    for x0, x1 in ((420, 460), (500, 540)):
        two_btn_dlg[249:268, x0:x1] = 26
        two_btn_dlg[[249, 268], x0:x1] = 135
        two_btn_dlg[249:269, [x0, x1 - 1]] = 135
    font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 11)
    pil_dlg = Image.fromarray(two_btn_dlg)
    draw_dlg = ImageDraw.Draw(pil_dlg)
    draw_dlg.text((414, 185), "아이템을 파괴하시겠습니까?", fill=(220, 220, 220), font=font)
    draw_dlg.text((429, 252), "확인", fill=(220, 220, 220), font=font)
    draw_dlg.text((509, 252), "취소", fill=(220, 220, 220), font=font)
    two_btn_dlg = np.array(pil_dlg)
    from play_runtime.vision_score_scene import Reader, options
    assert demo._pause_menu(two_btn_dlg)
    assert vision_session._score_frame_safety(two_btn_dlg) == ""
    two_sc = Reader().read(two_btn_dlg, "hideout", "", None, False, False, private_hub=True)
    assert two_sc is not None and "pause_dismiss" in two_sc.signals
    assert len(two_sc.targets) == 1 and two_sc.targets[0].name == "close"
    assert 500 <= two_sc.targets[0].point[0] <= 540 and 249 <= two_sc.targets[0].point[1] <= 269
    two_opts = options(two_sc, {"move_up": "move_up"})
    assert any(o.label == "close" for o in two_opts) and all(o.label == "close" and o.point[0] >= 500 for o in two_opts if o.kind != "wait")

    low_contrast_2btn = np.zeros((576, 960, 3), np.uint8)
    low_contrast_2btn[4:38, 360:600] = (55, 75, 95)
    low_contrast_2btn[10:28, 445:515] = (145, 165, 185)
    cv2.circle(low_contrast_2btn, (600, 16), 7, (40, 40, 185), -1)
    low_contrast_2btn[140:280, 408:552] = 24
    low_contrast_2btn[139, 408:552] = 145
    low_contrast_2btn[170, 408:552] = 140
    low_contrast_2btn[280, 408:552] = 155
    for x0, x1 in ((420, 460), (500, 540)):
        low_contrast_2btn[249:268, x0:x1] = 26
        low_contrast_2btn[[249, 268], x0:x1] = 82
        low_contrast_2btn[249:269, [x0, x1 - 1]] = 82
    assert not demo._pause_menu(low_contrast_2btn)
    assert vision_session._score_frame_safety(low_contrast_2btn) == ""

    ocr_confirm_dlg = np.zeros((576, 960, 3), np.uint8)
    ocr_confirm_dlg[4:38, 360:600] = (55, 75, 95)
    ocr_confirm_dlg[10:28, 445:515] = (145, 165, 185)
    cv2.circle(ocr_confirm_dlg, (600, 16), 7, (40, 40, 185), -1)
    ocr_confirm_dlg[140:280, 408:552] = 24
    ocr_confirm_dlg[139, 408:552] = 145
    ocr_confirm_dlg[170, 408:552] = 140
    ocr_confirm_dlg[280, 408:552] = 155
    ocr_confirm_dlg[249:268, 445:515] = 26
    ocr_confirm_dlg[[249, 268], 445:515] = 135
    ocr_confirm_dlg[249:269, [445, 514]] = 135
    pil_ocr_dlg = Image.fromarray(ocr_confirm_dlg)
    draw_ocr_dlg = ImageDraw.Draw(pil_ocr_dlg)
    draw_ocr_dlg.text((435, 146), "패시브 환불", fill=(230, 210, 160), font=font)
    draw_ocr_dlg.text((418, 195), "초기화하시겠습니까?", fill=(215, 215, 215), font=font)
    draw_ocr_dlg.text((466, 252), "취소", fill=(220, 220, 220), font=font)
    ocr_confirm_dlg = np.array(pil_ocr_dlg)
    assert demo._pause_menu(ocr_confirm_dlg)
    assert vision_session._score_frame_safety(ocr_confirm_dlg) == ""
    ocr_sc = Reader().read(ocr_confirm_dlg, "hideout", "", None, False, False, private_hub=True)
    assert ocr_sc is not None and "pause_dismiss" in ocr_sc.signals
    assert len(ocr_sc.targets) == 1 and ocr_sc.targets[0].name == "close"
    assert 445 <= ocr_sc.targets[0].point[0] <= 515 and 249 <= ocr_sc.targets[0].point[1] <= 269

    small_modal = np.zeros((576, 960, 3), np.uint8)
    small_modal[4:38, 360:600] = (55, 75, 95)
    small_modal[10:28, 445:515] = (145, 165, 185)
    cv2.circle(small_modal, (600, 16), 7, (40, 40, 185), -1)
    small_modal[150:215, 408:552] = 24
    small_modal[149, 408:552] = 145
    small_modal[215, 408:552] = 155
    assert not demo._pause_menu(small_modal)
    assert vision_session._score_frame_safety(small_modal) == ""

    for box_h in (72, 130):
        ko_tip = np.zeros((576, 960, 3), np.uint8)
        ko_tip[4:38, 360:600] = (55, 75, 95)
        ko_tip[10:28, 445:515] = (145, 165, 185)
        cv2.circle(ko_tip, (600, 16), 7, (40, 40, 185), -1)
        ko_tip[140:140 + box_h, 408:552] = 24
        ko_tip[139, 408:552] = 145
        ko_tip[140 + box_h, 408:552] = 155
        pil_tip = Image.fromarray(ko_tip)
        draw_tip = ImageDraw.Draw(pil_tip)
        draw_tip.text((424, 145), "미할당 노드", fill=(230, 210, 160), font=font)
        draw_tip.text((412, 140 + box_h - 22), "클릭하여 이 패시브 스킬 할당 가능", fill=(215, 215, 215), font=font)
        ko_tip = np.array(pil_tip)
        assert float((ko_tip[140 + box_h - 22:140 + box_h, 408:552].max(axis=2) > 90).mean()) > 0.05
        assert not demo._pause_menu(ko_tip)
        assert vision_session._score_frame_safety(ko_tip) == ""

    stall_path = Path(os.environ.get("TEMP", "")) / "poe2_v11468_stall.jpg"
    if stall_path.is_file():
        stall = cv2.resize(cv2.imread(str(stall_path)), (960, 576))
        assert not demo._pause_menu(stall)
        assert vision_session._score_frame_safety(stall) == ""
        stall_2a = stall.copy()
        stall_2a[148:289, 408:552] = 25
        stall_2a[[148, 288], 408:552] = 130
        stall_2a[183:203, 428:528:3] = 170
        assert not demo._pause_menu(stall_2a)
        assert vision_session._score_frame_safety(stall_2a) == ""

    bg_leak_dlg = np.zeros((576, 960, 3), np.uint8)
    bg_leak_dlg[4:38, 360:600] = (55, 75, 95)
    bg_leak_dlg[10:28, 445:515] = (145, 165, 185)
    cv2.circle(bg_leak_dlg, (600, 16), 7, (40, 40, 185), -1)
    bg_leak_dlg[118:148, 408:552] = 90
    bg_leak_dlg[148:289, 408:552] = 25
    bg_leak_dlg[289:322, 408:552] = 90
    bg_leak_dlg[[148, 288], 408:552] = 130
    pil_bg_leak = Image.fromarray(bg_leak_dlg)
    draw_bg_leak = ImageDraw.Draw(pil_bg_leak)
    draw_bg_leak.text((556, 175), "이 스킬은", fill=(230, 230, 230), font=font)
    draw_bg_leak.text((556, 195), "미할당 패시브", fill=(230, 230, 230), font=font)
    draw_bg_leak.text((556, 215), "효과 (기원)", fill=(230, 230, 230), font=font)
    bg_leak_dlg = np.array(pil_bg_leak)
    assert not demo._pause_menu(bg_leak_dlg)
    assert vision_session._score_frame_safety(bg_leak_dlg) == ""

    unidentified_tip = np.zeros((576, 960, 3), np.uint8)
    unidentified_tip[4:38, 360:600] = (55, 75, 95)
    unidentified_tip[10:28, 445:515] = (145, 165, 185)
    cv2.circle(unidentified_tip, (600, 16), 7, (40, 40, 185), -1)
    unidentified_tip[140:250, 408:552] = 24
    unidentified_tip[139, 408:552] = 145
    unidentified_tip[250, 408:552] = 155
    pil_uid = Image.fromarray(unidentified_tip)
    draw_uid = ImageDraw.Draw(pil_uid)
    draw_uid.text((430, 148), "미확인 노드", fill=(230, 210, 160), font=font)
    unidentified_tip = np.array(pil_uid)
    assert not demo._pause_menu(unidentified_tip)
    assert vision_session._score_frame_safety(unidentified_tip) == ""


def test_atlas_ocr_failure_allows_non_forbidden_boxes_by_default(monkeypatch):
    import cv2
    from play_runtime import demo_recording as demo
    from play_runtime import vision_score_scene, vision_session

    dlg = np.zeros((576, 960, 3), np.uint8)
    dlg[4:38, 360:600] = (55, 75, 95)
    dlg[10:28, 445:515] = (145, 165, 185)
    cv2.circle(dlg, (600, 16), 7, (40, 40, 185), -1)
    dlg[140:280, 408:552] = 24
    dlg[139, 408:552] = 145
    dlg[170, 408:552] = 140
    dlg[280, 408:552] = 155

    monkeypatch.setattr(demo, "_ATLAS_OCR_READER", None)
    def broken_init(self):
        raise RuntimeError("ocr init boom")
    monkeypatch.setattr(vision_score_scene.Reader, "__init__", broken_init)
    assert not demo._pause_menu(dlg)
    assert vision_session._score_frame_safety(dlg) == ""

    class BrokenRegionReader:
        def region(self, *args, **kwargs):
            raise RuntimeError("ocr region boom")

    monkeypatch.setattr(demo, "_ATLAS_OCR_READER", BrokenRegionReader())
    assert not demo._pause_menu(dlg)
    assert vision_session._score_frame_safety(dlg) == ""

    class EmptyRegionReader:
        def region(self, *args, **kwargs):
            return []

    nonblank_dlg = dlg.copy()
    nonblank_dlg[190:202, 430:530:3] = 170
    monkeypatch.setattr(demo, "_ATLAS_OCR_READER", EmptyRegionReader())
    assert not demo._pause_menu(nonblank_dlg)
    assert vision_session._score_frame_safety(nonblank_dlg) == ""


def test_atlas_narrow_dialog_allows_blank_and_tooltips_while_blocking_forbidden_confirm(monkeypatch):
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    from play_runtime import demo_recording as demo
    from play_runtime import vision_session

    font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 11)
    live_bg = np.zeros((576, 960, 3), np.uint8)
    live_bg[4:38, 360:600] = (55, 75, 95)
    live_bg[10:28, 445:515] = (145, 165, 185)
    cv2.circle(live_bg, (600, 16), 7, (40, 40, 185), -1)
    live_bg[118:126, 370:590] = 85
    live_bg[126:195, 378:580] = 14
    live_bg[126:195, 580:600] = 85
    live_bg[195:322, 370:600] = 85

    narrow_2a = live_bg.copy()
    narrow_2a[148:289, 408:552] = 25
    narrow_2a[[148, 288], 408:552] = 130
    assert not demo._pause_menu(narrow_2a)
    assert vision_session._score_frame_safety(narrow_2a) == ""

    for x0, x1, box_h in ((408, 552, 72), (405, 555, 130)):
        tip = live_bg.copy()
        tip[140:140 + box_h, x0:x1] = 24
        tip[139, x0:x1] = 145
        tip[140 + box_h, x0:x1] = 155
        pil_tip = Image.fromarray(tip)
        draw_tip = ImageDraw.Draw(pil_tip)
        draw_tip.text((x0 + 10, 146), "미할당 노드", fill=(230, 210, 160), font=font)
        draw_tip.text((x0 + 8, 140 + box_h - 22), "아틀라스 경로석 확률 증가", fill=(215, 215, 215), font=font)
        tip = np.array(pil_tip)
        assert not demo._pause_menu(tip)
        assert vision_session._score_frame_safety(tip) == ""


def test_device_target_avoids_overlapping_portal_ring_ellipse(monkeypatch):
    import cv2
    from play_runtime import vision_score_scene
    from play_runtime.vision_score_scene import Reader, _portal_ellipses

    frame = np.zeros((576, 960, 3), np.uint8)
    frame[181:195, 344:376] = 15
    frame[184:192, 348:372] = 220
    cv2.ellipse(frame, (360, 192), (32, 46), 0, 0, 360, (255, 165, 25), 9)

    ellipses, _, _ = _portal_ellipses(frame)
    assert len(ellipses) == 1

    reader = Reader()
    def fake_region(_frame, box, _scale):
        bx0, by0, bx1, by1 = box
        if bx0 <= 360 <= bx1 and by0 <= 188 <= by1:
            return [{"text": "지도 장치"}]
        return []
    monkeypatch.setattr(reader, "region", fake_region)
    targets = [t for t in reader._landmark_targets(frame) if t.name == "device"]
    assert len(targets) == 1
    dx, dy = targets[0].point
    assert 65 <= dx < 895 and 60 <= dy < 435
    rx, ry, rw, rh, _ = ellipses[0]
    assert ((dx - rx) / (rw * 0.5 + 14.0)) ** 2 + ((dy - ry) / (rh * 0.5 + 14.0)) ** 2 > 1.0


def test_bag_tiers_retains_verified_stone_and_skips_beyond_six_seconds(monkeypatch):
    import time
    from play_runtime.vision_score_scene import Reader, Target

    reader = Reader()
    reader.desired_tier = 1
    frame = np.zeros((576, 960, 3), np.uint8)
    frame[342:361, 693:711] = (40, 80, 140)
    frame[342:361, 723:741] = (70, 50, 40)
    now = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(reader, "item_tier", lambda _f, pt: 1 if abs(pt[0] - 700) < 8 else 0)
    monkeypatch.setattr(reader, "_has_non_waystone_tooltip", lambda _f, pt: abs(pt[0] - 730) < 8)

    points = ((700, 350), (730, 350))
    res1 = reader._bag_candidates(frame, points, (700, 350), points)
    assert res1 == [Target("stone", (700, 350)), Target("unread", (730, 350))]

    res2 = reader._bag_candidates(frame, points, (730, 350), points)
    assert res2 == [Target("stone", (700, 350))]

    now[0] = 132.0
    res3 = reader._bag_candidates(frame, points, (200, 200), points)
    assert res3 == [Target("stone", (700, 350))]

    frame_changed = frame.copy()
    frame_changed[342:361, 693:711] = (15, 25, 35)
    res4 = reader._bag_candidates(frame_changed, points, (200, 200), points)
    assert res4 == [Target("unread", (700, 350))]


def test_field_read_tracks_inventory_closed_and_exposes_upper_right_portal_ring(monkeypatch):
    from play_runtime import vision_atlas_mapping, vision_score_scene
    from play_runtime.vision_score_scene import Reader, Scene, Target, options

    frame = np.zeros((576, 960, 3), np.uint8)
    reader = Reader()
    monkeypatch.setattr(reader, "field", lambda *a: Scene("field", (Target("ring", (730, 80)),)))
    monkeypatch.setattr(vision_score_scene, "overhead_bars", lambda *a: ())
    monkeypatch.setattr(vision_score_scene, "frontier_offsets", lambda *a: ())
    monkeypatch.setattr(vision_score_scene.vision_io_core, "estimate_hp_mp_ratio_bgr", lambda *a: (1.0, 1.0))

    monkeypatch.setattr(vision_atlas_mapping, "_detect_inventory_panel_header", lambda *a, **kw: False)
    closed_scene = reader.read(frame, "combat", "", None, False, False)
    assert closed_scene.inventory_closed is True
    assert any(o.label == "ring" for o in options(closed_scene, ()))

    monkeypatch.setattr(vision_atlas_mapping, "_detect_inventory_panel_header", lambda *a, **kw: True)
    open_scene = reader.read(frame, "combat", "", None, False, False)
    assert open_scene.inventory_closed is False
    assert not any(o.label == "ring" for o in options(open_scene, ()))


def test_field_tooltip_over_inventory_header_stays_closed_false_and_danger_zone_blocks_loot(monkeypatch):
    from play_runtime import vision_atlas_mapping, vision_score_scene
    from play_runtime.vision_score_scene import Reader, Scene, Target, _safe_device_point, options

    inv_frame = np.zeros((576, 960, 3), np.uint8)
    inv_frame[315:465, 650:952] = 16
    for row_y in range(332, 460, 26):
        inv_frame[row_y, 655:945] = 95
    for col_x in range(660, 945, 25):
        inv_frame[320:460, col_x] = 90

    dark_stairs = np.zeros((576, 960, 3), np.uint8)
    dark_stairs[315:465, 650:952] = 16
    for row_y in range(332, 460, 26):
        dark_stairs[row_y, 655:945] = 95

    reader = Reader()
    monkeypatch.setattr(vision_atlas_mapping, "_detect_inventory_panel_header", lambda *a, **kw: False)
    monkeypatch.setattr(reader, "field", lambda *a: Scene("field", (Target("ring", (750, 180)), Target("loot", (760, 220)))))
    monkeypatch.setattr(vision_score_scene, "overhead_bars", lambda *a: ())
    monkeypatch.setattr(vision_score_scene, "frontier_offsets", lambda *a: ())
    monkeypatch.setattr(vision_score_scene.vision_io_core, "estimate_hp_mp_ratio_bgr", lambda *a: (1.0, 1.0))

    occluded_open = reader.read(inv_frame, "combat", "", None, False, False)
    assert occluded_open.inventory_closed is False
    occluded_opts = options(occluded_open, ())
    assert not any(o.label in ("ring", "loot") for o in occluded_opts)

    stairs_closed = reader.read(dark_stairs, "combat", "", None, False, False)
    assert stairs_closed.inventory_closed is True

    closed_field = Scene("field", (Target("ring", (750, 180)), Target("loot", (760, 220))), inventory_closed=True)
    closed_opts = options(closed_field, ())
    assert any(o.label == "ring" and o.point == (750, 180) for o in closed_opts)
    assert not any(o.label == "loot" for o in closed_opts)

    split_ellipses = ((360, 190, 64.0, 92.0, 0.0), (760, 220, 64.0, 92.0, 0.0))
    blue = np.zeros((576, 960), bool)
    safe_pt = _safe_device_point(360, 188, split_ellipses, blue)
    assert safe_pt is not None and np.hypot(safe_pt[0] - 360, safe_pt[1] - 188) <= 90.0


def test_bag_tiers_layout_key_none_does_not_leak_cached_stone(monkeypatch):
    from play_runtime.vision_score_scene import Reader, Target

    reader = Reader()
    reader.desired_tier = 1
    frame = np.zeros((576, 960, 3), np.uint8)
    frame[342:361, 693:711] = (40, 80, 140)
    monkeypatch.setattr(reader, "item_tier", lambda _f, _pt: 1)

    points = ((700, 350),)
    assert reader._bag_candidates(frame, points, (700, 350), points) == [Target("stone", (700, 350))]
    assert reader._bag_candidates(frame, points, (200, 200), None) == [Target("unread", (700, 350))]


def test_safe_device_point_returns_none_when_all_candidates_inside_portals(monkeypatch):
    from play_runtime import vision_score_scene
    from play_runtime.vision_score_scene import Reader, _safe_device_point

    full_cover = ((360, 220, 220.0, 220.0, 0.0),)
    blue = np.zeros((576, 960), bool)
    assert _safe_device_point(360, 188, full_cover, blue) is None

    frame = np.zeros((576, 960, 3), np.uint8)
    frame[181:195, 344:376] = 15
    frame[184:192, 348:372] = 220
    reader = Reader()
    monkeypatch.setattr(vision_score_scene, "_portal_ellipses", lambda _f: (full_cover, blue, blue.astype(np.uint8)))
    monkeypatch.setattr(reader, "region", lambda _f, box, _s: [{"text": "지도 장치"}] if box[0] <= 360 <= box[2] else [])
    assert [t for t in reader._landmark_targets(frame) if t.name == "device"] == []


def test_clipped_bottom_portal_avoids_dark_void_and_is_not_emitted_as_ring(monkeypatch):
    import cv2
    from play_runtime.vision_score_scene import Reader, rings

    frame = np.full((576, 960, 3), 85, np.uint8)
    frame[452:576, :] = 25
    frame[380:452, 118:207] = 10
    cv2.ellipse(frame, (162, 438), (44, 58), 0, 180, 360, (255, 220, 40), 8)
    frame[452:576, :] = 25
    frame[415:429, 146:178] = 15
    frame[418:426, 150:174] = 220

    assert rings(frame) == []

    reader = Reader()
    monkeypatch.setattr(reader, "region", lambda _f, box, _s: [{"text": "지도 장치"}] if box[0] <= 162 <= box[2] else [])
    devices = [t for t in reader._landmark_targets(frame) if t.name == "device"]
    assert len(devices) == 1
    px, py = devices[0].point
    assert not (118 <= px <= 207 and 372 <= py <= 455)

    dark_frame = np.full((576, 960, 3), 10, np.uint8)
    dark_frame[452:576, :] = 25
    cv2.ellipse(dark_frame, (162, 438), (44, 58), 0, 180, 360, (255, 220, 40), 8)
    cv2.ellipse(dark_frame, (162, 438), (110, 120), 0, 180, 360, (255, 220, 40), 8)
    dark_frame[452:576, :] = 25
    dark_frame[415:429, 146:178] = 15
    dark_frame[418:426, 150:174] = 220
    assert [t for t in reader._landmark_targets(dark_frame) if t.name == "device"] == []

    from play_runtime.vision_score_scene import _dark_portal_void
    corner_noise_frame = np.full((576, 960, 3), 12, np.uint8)
    noise_blue = np.zeros((576, 960), bool)
    noise_blue[405:408, 148:150] = True
    assert _dark_portal_void(162, 422, noise_blue, corner_noise_frame) is False


def test_hideout_avoids_blade_and_broken_hole_portals_while_keeping_device_clickable(monkeypatch):
    import cv2
    from play_runtime.vision_score_scene import Reader, rings

    frame = np.full((576, 960, 3), 55, np.uint8)
    cv2.ellipse(frame, (247, 214), (24, 36), 0, 0, 360, (255, 220, 40), 7)
    cv2.line(frame, (183, 120), (183, 212), (255, 220, 40), 14)
    cv2.ellipse(frame, (345, 145), (30, 44), 0, 25, 320, (255, 220, 40), 9)
    frame[138:152, 329:361] = 15
    frame[141:149, 333:357] = 220
    frame[178:192, 262:294] = 15
    frame[181:189, 266:290] = 220

    detected_rings = rings(frame)
    assert len(detected_rings) == 1 and abs(detected_rings[0][0] - 247) <= 4

    reader = Reader()
    monkeypatch.setattr(reader, "region", lambda _f, box, _s: [{"text": "지도 장치"}]
                        if (box[0] <= 345 <= box[2] and box[1] <= 145 <= box[3]) else [])
    shifted = [t for t in reader._landmark_targets(frame) if t.name == "device"]
    for t in shifted:
        assert abs(t.point[0] - 345) >= 24 or abs(t.point[1] - 145) >= 36

    monkeypatch.setattr(reader, "region", lambda _f, box, _s: [{"text": "지도 장치"}]
                        if (box[0] <= 278 <= box[2] and box[1] <= 185 <= box[3]) else [])
    center_devices = [t for t in reader._landmark_targets(frame) if t.name == "device"]
    assert len(center_devices) == 1

    from play_runtime.vision_score_scene import _portal_avoid_ellipses
    decor_frame = np.full((576, 960, 3), 55, np.uint8)
    cv2.rectangle(decor_frame, (360, 100), (550, 290), (255, 220, 40), 10)
    b, _, r = cv2.split(decor_frame)
    d_blue = (b.astype(np.int16) - r > 28) & (b > 183)
    d_mask = d_blue.astype(np.uint8)
    assert _portal_avoid_ellipses(decor_frame, (), d_blue, d_mask) == ()


def test_boss_visible_unlocks_8way_attack_options_without_leaking_empty_field():
    from play_runtime.vision_score_scene import options

    controls = {
        "move_up": "move_up",
        "mouse_right": "Ice_Shot",
        "skill_6": "Snipe",
        "mouse_left": "Freezing_Mark",
        "skill_7": "weapon_q",
    }
    empty_field = Scene("field", (), life=1.0)
    empty_opts = options(empty_field, controls)
    assert not any(
        k in ("mouse_left", "mouse_right", "skill_6", "skill_7")
        for o in empty_opts for k in o.keys
    )

    boss_field = Scene("field", (), life=1.0, signals=("boss_visible",))
    boss_opts = options(boss_field, controls)
    ice_pts = {o.point for o in boss_opts if "mouse_right" in o.keys}
    snipe_pts = {o.point for o in boss_opts if "skill_6" in o.keys}
    mark_pts = {o.point for o in boss_opts if "mouse_left" in o.keys}
    wq_pts = {o.point for o in boss_opts if "skill_7" in o.keys}
    assert len(ice_pts) == 8 and len(snipe_pts) == 8 and len(mark_pts) == 8 and len(wq_pts) == 8
    assert all(12 <= px <= 947 and 12 <= py <= 563 for px, py in ice_pts)


def test_field_detects_arena_and_ladder_labels_without_false_positives(monkeypatch):
    from play_runtime.vision_score_scene import Reader

    for label in ("투기장", "아레나"):
        frame = np.full((576, 960, 3), 85, np.uint8)
        frame[212:229, 403:437] = 15
        frame[216:224, 408:432] = 220
        frame[212:229, 803:837] = 15
        frame[216:224, 808:832] = 220
        reader = Reader()
        monkeypatch.setattr(
            reader, "region",
            lambda _f, box, _s, lbl=label: (
                [{"text": lbl}] if box[0] <= 420 <= box[2] and box[1] <= 220 <= box[3]
                else [{"text": lbl}] if box[0] <= 820 <= box[2]
                else []
            ),
        )
        scene = reader.field(frame, True, False)
        ladders = [t for t in scene.targets if t.name == "ladder"]
        assert len(ladders) == 1
        assert abs(ladders[0].point[0] - 420) <= 6 and abs(ladders[0].point[1] - 220) <= 6

        monkeypatch.setattr(reader, "region", lambda _f, box, _s: [{"text": "거수 브라쿠스 처치"}])
        assert [t for t in reader.field(frame, True, False).targets if t.name == "ladder"] == []

    split_frame = np.full((576, 960, 3), 85, np.uint8)
    split_frame[332:349, 760:802] = 15
    split_frame[336:344, 765:774] = 220
    split_frame[336:344, 779:796] = 220
    for dy in (80, 140):
        for dx in (90, 135):
            split_frame[dy - 8:dy + 9, dx:dx + 34] = 15
            split_frame[dy - 4:dy + 4, dx + 5:dx + 29] = 220
    calls = []
    reader2 = Reader()
    def spy_region(_f, box, _s):
        calls.append(box)
        if box[0] <= 780 <= box[2] and box[1] <= 340 <= box[3]:
            return [{"text": "투 기장"}]
        return [{"text": "기타"}]
    monkeypatch.setattr(reader2, "region", spy_region)
    split_targets = [t for t in reader2.field(split_frame, True, False).targets if t.name == "ladder"]
    assert len(calls) <= 3
    assert any(abs(t.point[0] - 780) <= 10 and abs(t.point[1] - 340) <= 6 for t in split_targets)


def test_field_ladder_prefers_wide_split_pair_over_16_19px_fragment_and_pads_wide_ocr_box(monkeypatch):
    from play_runtime.vision_score_scene import Reader

    frame = np.full((576, 960, 3), 85, np.uint8)
    frame[332:349, 754:806] = 15
    frame[336:344, 759:776] = 220
    frame[336:344, 782:799] = 220
    calls = []
    reader = Reader()

    def spy_region(_f, box, _s):
        calls.append(box)
        if box[0] <= 759 and box[2] >= 799 and box[1] <= 340 <= box[3]:
            return [{"text": "투기장"}]
        return []

    monkeypatch.setattr(reader, "region", spy_region)
    ladders = [t for t in reader.field(frame, True, False).targets if t.name == "ladder"]
    assert len(ladders) == 1
    assert abs(ladders[0].point[0] - 779) <= 2
    assert any(b[2] - b[0] >= 60 and b[0] <= 748 and b[2] >= 810 for b in calls)


def test_wide_occluded_return_portal_detected_in_field_and_rejects_cyan_gem_beam(monkeypatch):
    import cv2
    from pathlib import Path
    from play_runtime.vision_score_scene import Reader, rings

    frame = np.full((576, 960, 3), 55, np.uint8)
    cv2.ellipse(frame, (511, 161), (40, 52), 0, 200, 500, (250, 205, 95), 9)
    frame[180:225, 495:528] = 55
    frame[93:105, 490:534] = 15
    frame[96:102, 496:528:2] = 220

    assert rings(frame) == []
    reader = Reader()
    monkeypatch.setattr(reader, "region", lambda _f, box, _s: (
        [{"text": "성소 은신처", "x": 512 - box[0] - 19, "y": 99 - box[1] - 4, "w": 38, "h": 8}]
        if box[0] <= 512 <= box[2] and box[1] <= 99 <= box[3] else []
    ))
    field_rings = [t for t in reader.field(frame, True, False).targets if t.name == "ring"]
    assert len(field_rings) == 1
    assert abs(field_rings[0].point[0] - 512) <= 4 and abs(field_rings[0].point[1] - 99) <= 4

    monkeypatch.setattr(reader, "region", lambda _f, box, _s: (
        [{"text": "가속의 성소", "x": 512 - box[0] - 19, "y": 99 - box[1] - 4, "w": 38, "h": 8}]
        if box[0] <= 512 <= box[2] and box[1] <= 99 <= box[3] else []
    ))
    assert [t for t in reader.field(frame, True, False).targets if t.name == "ring"] == []

    beam_frame = np.full((576, 960, 3), 55, np.uint8)
    beam_frame[321:370, 434:438] = (250, 205, 95)
    assert rings(beam_frame, lambda x, y: (x, y)) == []

    watch = Path(r"C:\Users\NX3GAMES\AppData\Local\Temp\poe2-v478-watch")
    if (watch / "v478_w1.jpg").exists() and (watch / "v478_w0.jpg").exists():
        raw_w1 = cv2.imread(str(watch / "v478_w1.jpg"))
        raw_w0 = cv2.imread(str(watch / "v478_w0.jpg"))
        for interp in (cv2.INTER_AREA, cv2.INTER_LINEAR):
            f_w1 = cv2.resize(raw_w1, (960, 576), interpolation=interp)
            f_w0 = cv2.resize(raw_w0, (960, 576), interpolation=interp)
            for do_bind in (False, True):
                real_reader = Reader()
                if do_bind:
                    real_reader.bind(f_w1, raw_w1)
                real_rings_w1 = [t for t in real_reader.field(f_w1, True, False).targets if t.name == "ring"]
                assert len(real_rings_w1) == 1
                if do_bind:
                    real_reader.bind(f_w0, raw_w0)
                real_rings_w0 = [t for t in real_reader.field(f_w0, True, False).targets if t.name == "ring"]
                assert real_rings_w0 == []


def test_field_portal_caption_scales_priority_anchor_clamp_and_ocr_prefilter(monkeypatch):
    import cv2, inspect
    from play_runtime.vision_score_scene import Reader, rings

    assert tuple(inspect.signature(rings).parameters) == ("frame", "caption")

    hub_scales = []
    hub_frame = np.zeros((576, 960, 3), np.uint8)
    for i in range(6):
        cx = 120 + i * 140
        cv2.ellipse(hub_frame, (cx, 250), (40, 52), 0, 200, 500, (250, 205, 95), 9)
        hub_frame[268:312, cx - 16:cx + 16] = 0
    hub_reader = Reader()
    hub_reader.return_label = "직전 지도"
    hub_boxes = []
    monkeypatch.setattr(hub_reader, "region", lambda _f, box, sc: (
        hub_scales.append(sc) or hub_boxes.append(box) or (
            [{"text": "직전 지도", "x": 820 - box[0] - 14, "y": 188 - box[1] - 4, "w": 28, "h": 8}]
            if box[0] <= 820 <= box[2] else []
        )
    ))
    hub_rings = [t for t in hub_reader.hub(hub_frame, "hideout").targets if t.name == "ring"]
    assert len(hub_rings) == 1 and abs(hub_rings[0].point[0] - 820) <= 4
    assert len(hub_boxes) == 6 and all(sc == 2.0 for sc in hub_scales)

    raw = np.full((1351, 2560, 3), 55, np.uint8)
    f_lin = cv2.resize(raw, (960, 576), interpolation=cv2.INTER_LINEAR)
    cv2.ellipse(f_lin, (511, 161), (40, 52), 0, 200, 500, (250, 205, 95), 9)
    f_lin[180:225, 495:528] = 55
    f_lin[93:105, 490:534] = 15
    f_lin[96:102, 496:528:2] = 220

    reader = Reader()
    reader.bind(f_lin, raw)
    reader.return_label = "특수 피난처"
    seen_scales = []

    def fallback_ocr(_f, box, sc):
        seen_scales.append(sc)
        if sc == 3.0:
            return [{"text": "특수 피난처", "x": 512 - box[0] - 18, "y": 99 - box[1] - 4, "w": 36, "h": 8}]
        return []

    monkeypatch.setattr(reader, "region", fallback_ocr)
    found = [t for t in reader.field(f_lin, True, False).targets if t.name == "ring"]
    assert len(found) == 1 and seen_scales == [2.0, 3.0]

    reader.return_label = ""
    for bad_text in ("은신처의 지도", "마을 차원문 주문서", "야영지 열쇠", "가속의 성소"):
        monkeypatch.setattr(reader, "region", lambda _f, box, _sc, txt=bad_text: [
            {"text": txt, "x": 512 - box[0] - 18, "y": 99 - box[1] - 4, "w": 36, "h": 8}
        ])
        assert [t for t in reader.field(f_lin, True, False).targets if t.name == "ring"] == []

    edge_frame = np.full((576, 960, 3), 55, np.uint8)
    cv2.ellipse(edge_frame, (511, 550), (40, 52), 0, 180, 360, (250, 205, 95), 9)
    edge_frame[492:504, 490:534] = 15
    edge_frame[495:501, 496:528:2] = 220
    edge_boxes = []
    edge_reader = Reader()
    monkeypatch.setattr(edge_reader, "region", lambda _f, box, _sc: edge_boxes.append(box) or [])
    edge_reader.field(edge_frame, True, False)
    assert all(b[3] <= 576 for b in edge_boxes)

    combat_fx = np.full((576, 960, 3), 30, np.uint8)
    for i in range(15):
        cx = 120 + (i % 5) * 170
        cy = 140 + (i // 5) * 130
        cv2.ellipse(combat_fx, (cx, cy), (34, 48), 0, 200, 490, (250, 120, 20), 9)
        combat_fx[cy + 14:cy + 55, cx - 14:cx + 14] = 30
    fx_calls = []
    fx_reader = Reader()
    monkeypatch.setattr(fx_reader, "region", lambda _f, box, _sc: fx_calls.append(box) or [])
    assert [t for t in fx_reader.field(combat_fx, True, False).targets if t.name == "ring"] == []
    assert len(fx_calls) == 0

    plaque_spam = np.full((576, 960, 3), 55, np.uint8)
    for i in range(6):
        cx = 140 + i * 130
        cv2.ellipse(plaque_spam, (cx, 250), (34, 48), 0, 200, 500, (250, 205, 95), 9)
        plaque_spam[268:305, cx - 14:cx + 14] = 55
        plaque_spam[182:194, cx - 22:cx + 22] = 15
        plaque_spam[185:191, cx - 16:cx + 16:2] = 220
    spam_calls = []
    spam_reader = Reader()
    monkeypatch.setattr(spam_reader, "region", lambda _f, box, _sc: spam_calls.append((box, _sc)) or [])
    spam_reader.field(plaque_spam, True, False)
    assert len({b for b, _ in spam_calls}) <= 3

    early_calls = []
    early_reader = Reader()
    monkeypatch.setattr(early_reader, "region", lambda _f, box, sc: (
        early_calls.append((box, sc)) or [
            {"text": "성소 은신처", "x": 530 - box[0] - 19, "y": 188 - box[1] - 4, "w": 38, "h": 8}
        ] if box[0] <= 530 <= box[2] else []
    ))
    early_rings = [t for t in early_reader.field(plaque_spam, True, False).targets if t.name == "ring"]
    assert len(early_rings) == 1 and len(early_calls) == 1

    blue_glare = np.full((576, 960, 3), 25, np.uint8)
    cv2.ellipse(blue_glare, (511, 161), (40, 52), 0, 200, 500, (250, 120, 20), 9)
    blue_glare[180:225, 495:528] = 25
    blue_glare[93:105, 490:534] = 15
    blue_glare[96:102, 496:528:2] = (255, 110, 20)
    glare_calls = []
    glare_reader = Reader()
    monkeypatch.setattr(glare_reader, "region", lambda _f, box, sc: glare_calls.append(box) or [
        {"text": "성소 은신처", "x": 512 - box[0] - 19, "y": 99 - box[1] - 4, "w": 38, "h": 8}
    ])
    assert [t for t in glare_reader.field(blue_glare, True, False).targets if t.name == "ring"] == []
    assert len(glare_calls) == 0


def test_blacklist_allows_unknown_panels_modals_stashes_and_chat_outside_close(monkeypatch):
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    from play_runtime import demo_recording as demo, vision_session
    from play_runtime.vision_score_scene import Option, Reader, Scene, Target, options, workbench_modal_close

    font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 12)
    for word in (
        "파괴", "삭제", "환불", "초기화", "재설정", "종료", "바탕화면", "로그아웃", "캐릭터 선택 화면",
        "destroy", "delete", "refund", "respec", "exit", "logout",
    ):
        dlg = np.zeros((576, 960, 3), np.uint8)
        dlg[140:280, 370:590] = 24
        dlg[139, 370:590] = 145
        dlg[280, 370:590] = 155
        dlg[249:268, 445:515] = 26
        dlg[[249, 268], 445:515] = 135
        dlg[249:269, [445, 514]] = 135
        pil = Image.fromarray(dlg)
        label = (
            word if word == "캐릭터 선택 화면"
            else (f"{word} 하시겠습니까?" if any(ord(c) >= 128 for c in word) else f"Do you want to {word}?")
        )
        ImageDraw.Draw(pil).text((386, 175), label, fill=(220, 220, 220), font=font)
        dlg = np.array(pil)
        assert demo._pause_menu(dlg), word

    unknown_modal = np.zeros((576, 960, 3), np.uint8)
    umx, umy = _draw_workbench_modal(unknown_modal, 348, 188)
    assert workbench_modal_close(unknown_modal, None) == (umx, umy)
    rd = Reader()
    rd.bind(unknown_modal, unknown_modal, None)
    monkeypatch.setattr(rd, "region", lambda *a: [{"text": "이벤트 보물함", "x": 40, "y": 8, "w": 64, "h": 14}])
    sc_modal = rd.read(unknown_modal, "hideout", "", None, False, False, private_hub=True)
    assert sc_modal is not None and (Target("close", (umx, umy)) in sc_modal.targets)

    top_panel = np.zeros((576, 960, 3), np.uint8)
    top_panel[1:35, 360:600] = (55, 75, 95)
    cv2.line(top_panel, (595, 10), (605, 20), (40, 40, 200), 2)
    cv2.line(top_panel, (595, 20), (605, 10), (40, 40, 200), 2)
    top_panel[10:22, 450:520] = 170
    rd.bind(top_panel, top_panel, None)
    monkeypatch.setattr("play_runtime.vision_atlas_mapping._detect_atlas_top_chrome", lambda *a: True)
    monkeypatch.setattr(rd, "region", lambda *a: [{"text": "패시브 스킬"}])
    sc_top = rd.read(top_panel, "hideout", "", None, False, False, private_hub=True)
    assert sc_top is not None and sc_top.targets == (Target("close", sc_top.targets[0].point),)
    top_opts = options(sc_top, {"move_up": "move_up"})
    assert any(o.label == "close" for o in top_opts) and all(o.label == "close" for o in top_opts if o.kind != "wait")
    assert all(o.label not in ("node", "atlas_allocate") for o in top_opts)

    spec_stash = np.zeros((576, 960, 3), np.uint8)
    cv2.line(spec_stash, (290, 30), (298, 40), (40, 40, 200), 2)
    cv2.line(spec_stash, (290, 40), (298, 30), (40, 40, 200), 2)
    cv2.line(spec_stash, (936, 30), (944, 40), (40, 40, 200), 2)
    cv2.line(spec_stash, (936, 40), (944, 30), (40, 40, 200), 2)
    rd.bind(spec_stash, spec_stash, None)
    monkeypatch.setattr(rd, "region", lambda f, box, sc=1.: [{"text": "소지품창"}] if box[0] > 700 else [{"text": "화폐 보관함"}])
    sc_spec = rd.stash(spec_stash, None)
    assert sc_spec is not None and sc_spec.screen == "stash" and "non_personal_stash" in sc_spec.signals
    assert any(t.name == "close" for t in sc_spec.targets)

    chat_sc = Scene("hideout", (Target("stash", (120, 420)), Target("close", (604, 17))), signals=("chat_open",))
    chat_opts = options(chat_sc, {"move_up": "move_up", "skill_2": "Ice_Shot"})
    assert all(o.kind not in ("play", "panel") for o in chat_opts)
    assert not any(o.point == (120, 420) for o in chat_opts)
    assert any(o.kind == "click" and o.point == (604, 17) for o in chat_opts)

    assert not vision_session._score_chat_action_allowed("채팅 입력창", Option("panel", label="open_tab_map"), "press_key", None)
    assert not vision_session._score_chat_action_allowed("채팅 입력창", Option("play", ("move_up",)), "vision_hold", None)
    assert not vision_session._score_chat_action_allowed("채팅 입력창", Option("click", point=(120, 420), label="stash"), "click", (120, 420))
    assert vision_session._score_chat_action_allowed("채팅 입력창", Option("click", point=(604, 17), label="close"), "click", (604, 17))
    rd.close()


def test_forbidden_ui_transition_receives_large_penalty_and_dismiss_has_zero_penalty(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from play_runtime import vision_score_run
    from play_runtime.vision_score_scene import Scene, Target, options

    enc = SimpleNamespace(encode=lambda f: np.zeros(96, np.float32))
    frame = np.zeros((576, 960, 3), np.uint8)
    run = vision_score_run.ScoreRun(tmp_path, enc, "forbidden_penalty")
    try:
        controls = {"move_up": "move_up"}
        sc_norm = Scene("hideout", (Target("device", (480, 200)),), inventory_closed=True)
        opts_norm = options(sc_norm, controls)
        move_idx = next(i for i, o in enumerate(opts_norm) if o.kind == "play")
        monkeypatch.setattr(run.policy, "choose", lambda *a, idx=move_idx: idx)
        off1 = run.offer(frame, scene=sc_norm, captured=1.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=controls)
        run.ack(off1, True, 1.05)

        sc_pause = Scene("hideout", (Target("close", (480, 141)),), signals=("pause_dismiss",), inventory_closed=True)
        opts_pause = options(sc_pause, controls)
        wait_idx = next(i for i, o in enumerate(opts_pause) if o.kind == "wait")
        monkeypatch.setattr(run.policy, "choose", lambda *a, idx=wait_idx: idx)
        off2 = run.offer(frame, scene=sc_pause, captured=2.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=controls)
        assert run.last_rewards.get("forbidden_action", 0.0) <= -2.0
        run.ack(off2, True, 2.05)

        close_idx = next(i for i, o in enumerate(opts_pause) if o.kind == "click" and o.label == "close")
        monkeypatch.setattr(run.policy, "choose", lambda *a, idx=close_idx: idx)
        off3 = run.offer(frame, scene=sc_pause, captured=3.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=controls)
        assert run.last_rewards.get("forbidden_action", 0.0) <= -2.0
        run.ack(off3, True, 3.05)

        monkeypatch.setattr(run.policy, "choose", lambda *a, idx=move_idx: idx)
        off4 = run.offer(frame, scene=sc_norm, captured=4.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=controls)
        assert "forbidden_action" not in run.last_rewards
        run.ack(off4, True, 4.05)

        sc_chat = Scene("hideout", (Target("close", (480, 120)),), signals=("chat_open",), inventory_closed=True)
        opts_chat = options(sc_chat, controls)
        chat_close_idx = next(i for i, o in enumerate(opts_chat) if o.kind == "click" and o.label == "close")
        monkeypatch.setattr(run.policy, "choose", lambda *a, idx=chat_close_idx: idx)
        off5 = run.offer(frame, scene=sc_chat, captured=5.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=controls)
        assert run.last_rewards.get("forbidden_action", 0.0) <= -2.0
        run.ack(off5, True, 5.05)

        run.offer(frame, scene=sc_norm, captured=6.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=controls)
        assert "forbidden_action" not in run.last_rewards
    finally:
        run.close()


def test_device_plaque_between_portals_keeps_center_and_accepts_jidojangji_ocr(monkeypatch):
    from pathlib import Path
    import cv2
    from play_runtime.vision_score_scene import Reader

    frame = np.full((576, 960, 3), 21, np.uint8)
    frame[46:54, 314:327:2] = 190
    frame[46:54, 331:344:2] = 190
    reader = Reader()
    monkeypatch.setattr(reader, "read_text", lambda image, scale=1.: [{"text": "지도장지"}])
    targets = list(reader._landmark_targets(frame))
    assert len(targets) == 1 and targets[0].name == "device"
    assert abs(targets[0].point[0] - 329) <= 2 and abs(targets[0].point[1] - 50) <= 2
    monkeypatch.undo()

    shot = Path(r"C:\Users\NX3GAMES\.gemini\antigravity\brain\4f659f31-bff0-49e8-86b0-a14104f083e6\scratch\shot_reel\shots\shot_1798541510932.jpg")
    if shot.exists():
        raw = cv2.imread(str(shot))
        fr = cv2.resize(raw, (960, 576), interpolation=cv2.INTER_AREA)
        live_reader = Reader()
        live_reader.bind(fr, raw, 1.0)
        scene = live_reader.hub(fr, "hideout")
        devs = [t for t in scene.targets if t.name == "device"]
        assert len(devs) == 1
        assert abs(devs[0].point[0] - 361) <= 4 and abs(devs[0].point[1] - 230) <= 4
        live_reader.close()


def test_review_v11481_confirm_only_isolation_chat_supply_td_npc_leave_and_synthetic_5portal(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import cv2
    from PIL import Image, ImageDraw, ImageFont
    from play_runtime import demo_recording as demo, vision_score_run, vision_session, vision_waystone_supply as vws
    from play_runtime.vision_score_scene import Option, Reader, Scene, Target, _safe_device_point, options

    font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 12)
    confirm_only = np.zeros((576, 960, 3), np.uint8)
    confirm_only[140:280, 370:590] = 24
    confirm_only[139, 370:590] = 145
    confirm_only[280, 370:590] = 155
    for x0, x1 in ((395, 465), (495, 565)):
        confirm_only[249:268, x0:x1] = 26
        confirm_only[[249, 268], x0:x1] = 135
        confirm_only[249:269, [x0, x1 - 1]] = 135
    pil = Image.fromarray(confirm_only)
    dr = ImageDraw.Draw(pil)
    dr.text((386, 175), "파괴 하시겠습니까?", fill=(220, 220, 220), font=font)
    dr.text((414, 252), "수락", fill=(220, 220, 220), font=font)
    dr.text((514, 252), "확인", fill=(220, 220, 220), font=font)
    confirm_only = np.array(pil)
    is_pause, dismiss = demo._pause_menu_info(confirm_only)
    assert is_pause is True and dismiss is None
    isolated = Reader().read(confirm_only, "combat", "", None, False, False)
    assert isolated is not None and "pause_dismiss" in isolated.signals and isolated.targets == ()
    assert [o.kind for o in options(isolated, {"move_up": "move_up"})] == ["wait"]

    no_btn = np.zeros((576, 960, 3), np.uint8)
    no_btn[140:280, 370:590] = 24
    no_btn[139, 370:590] = 145
    no_btn[280, 370:590] = 155
    for x0, x1 in ((395, 465), (495, 565)):
        no_btn[249:268, x0:x1] = 26
        no_btn[[249, 268], x0:x1] = 135
        no_btn[249:269, [x0, x1 - 1]] = 135
    pil_no = Image.fromarray(no_btn)
    dr_no = ImageDraw.Draw(pil_no)
    dr_no.text((386, 175), "삭제 하시겠습니까?", fill=(220, 220, 220), font=font)
    dr_no.text((414, 252), "확인", fill=(220, 220, 220), font=font)
    dr_no.text((506, 252), "아니요", fill=(220, 220, 220), font=font)
    no_btn = np.array(pil_no)
    is_no_pause, no_dismiss = demo._pause_menu_info(no_btn)
    assert is_no_pause is True and no_dismiss is not None and no_dismiss[0] >= 495

    enc = SimpleNamespace(encode=lambda f: np.zeros(96, np.float32))
    fr = np.zeros((576, 960, 3), np.uint8)
    run = vision_score_run.ScoreRun(tmp_path / "td_unknown", enc, "td_unknown")
    boot_flags = []
    orig_update = run.policy.update
    def spy_update(*a, **kw):
        boot_flags.append(bool(kw.get("bootstrap_blocked")))
        return orig_update(*a, **kw)
    monkeypatch.setattr(run.policy, "update", spy_update)
    try:
        controls = {"move_up": "move_up"}
        sc_norm = Scene("hideout", (Target("device", (480, 200)),), inventory_closed=True)
        opts_norm = options(sc_norm, controls)
        move_idx = next(i for i, o in enumerate(opts_norm) if o.kind == "play")
        monkeypatch.setattr(run.policy, "choose", lambda *a, idx=move_idx: idx)
        off1 = run.offer(fr, scene=sc_norm, captured=1.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=controls)
        run.ack(off1, True, 1.05)

        sc_unk = Scene("stash", (Target("close", (604, 17)),), signals=("non_personal_stash", "unknown_panel"), inventory_closed=True)
        opts_unk = options(sc_unk, controls)
        close_idx = next(i for i, o in enumerate(opts_unk) if o.kind == "click" and o.label == "close")
        monkeypatch.setattr(run.policy, "choose", lambda *a, idx=close_idx: idx)
        off2 = run.offer(fr, scene=sc_unk, captured=2.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=controls)
        assert run.last_rewards.get("forbidden_action", 0.0) <= -2.0
        assert boot_flags and boot_flags[-1] is True
        run.ack(off2, True, 2.05)
        run.offer(fr, scene=sc_norm, captured=3.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=controls)
        assert "forbidden_action" not in run.last_rewards
    finally:
        run.close()

    rd = Reader()
    fr_atlas = np.zeros((576, 960, 3), np.uint8)
    fr_atlas[9:22, 594:607] = (18, 33, 199)
    monkeypatch.setattr(rd, "region", lambda *a: [{"text": "엔드 게임"}])
    chat_cov = rd.read(fr_atlas, "hideout", "채팅 입력창", None, False, False, private_hub=True)
    assert chat_cov is not None and "covered_title" in chat_cov.signals and "chat_open" in chat_cov.signals
    assert Target("close", (480, 120)) in chat_cov.targets
    cov_opts = options(chat_cov, {})
    assert any(o.label == "close" for o in cov_opts) and all(o.label == "close" for o in cov_opts if o.kind != "wait")
    assert vision_session._score_chat_action_allowed("채팅 입력창", Option("hover", point=(175, 459), label="unread"), "mouse_curve", (175, 459), covered=True)

    supply = vws.WaystoneSupply(tmp_path / "sup_chat")
    supply.tier = 1
    rd.bind(fr, fr, 5.0)
    chat_hide = Scene("hideout", (Target("close", (480, 120)),), signals=("chat_open",), inventory_closed=True)
    kept_chat = vws.observe_supply_scene(supply, rd, fr, chat_hide, None, "채팅 입력창", True, "HideoutShrine:1", 6.0)
    assert kept_chat == chat_hide

    monkeypatch.setattr(vws, "_dialog_rows", lambda *a: ())
    monkeypatch.setattr(vws, "_generic_npc_leave_point", lambda *a: (667, 456))
    npc_scene = vws.observe_supply_scene(supply, rd, fr, Scene("hideout", (), inventory_closed=True), None, "", True, "HideoutShrine:1", 7.0)
    assert npc_scene is not None and npc_scene.screen == "vendor_dialog" and npc_scene.targets == (Target("close", (667, 456)),)
    rd.close()

    lit_5portal = np.full((576, 960, 3), 82, np.uint8)
    blue = np.zeros((576, 960), bool)
    ell = ()
    for px, py in ((312, 298), (433, 273), (398, 126), (290, 210), (430, 195)):
        blue[max(0, py - 24):py + 25, max(0, px - 14):px + 15] = True
    lit_5portal[222:238, 342:380] = 18
    lit_5portal[226:234, 346:376] = 220
    assert _safe_device_point(361, 230, ell, blue, lit_5portal) == (361, 230)


def test_v11482_wide_clipped_portal_band_ignored_and_transition_atlas_not_occupied(monkeypatch):
    from play_runtime.vision_atlas_mapping import AtlasObservation
    from play_runtime.vision_score_scene import Reader, _clipped_portal_ellipses, _portal_avoid_ellipses, _safe_device_point

    top_band = np.full((576, 960, 3), 80, np.uint8)
    top_band[0:105, :] = (255, 220, 40)
    top_band[30:95, 200:760] = 18
    blue = (top_band[:, :, 0].astype(np.int16) - top_band[:, :, 2] > 28) & (top_band[:, :, 0] > 183)
    mask = blue.astype(np.uint8)
    assert _clipped_portal_ellipses(top_band, (), blue, mask) == ()
    assert _portal_avoid_ellipses(top_band, (), blue, mask) == ()
    assert _safe_device_point(451, 70, (), np.zeros((576, 960), bool), top_band) == (451, 70)

    rd = Reader()
    fade = np.full((576, 960, 3), 5, np.uint8)
    fade[9:22, 594:607] = (18, 33, 199)
    fade[100:130, 140:170] = (200, 180, 90)
    rd.bind(fade, fade, 1.0)
    obs_trans = AtlasObservation(zone_kind="hideout", atlas_ui_open=True, atlas_node_selected=True, waystone_inserted=True, inventory_open=False)
    sc_trans = rd.atlas(fade, obs_trans, None)
    assert sc_trans is not None and sc_trans.screen == "atlas"
    assert "occupied" not in sc_trans.signals and "selected" not in sc_trans.signals

    travel_frame = np.full((576, 960, 3), 42, np.uint8)
    travel_frame[9:22, 594:607] = (18, 33, 199)
    rd.bind(travel_frame, travel_frame, 2.0)
    monkeypatch.setattr(rd, "region", lambda *a: [{"text": "이동"}])
    obs_travel = AtlasObservation(
        zone_kind="hideout",
        atlas_ui_open=True,
        atlas_node_selected=True,
        waystone_inserted=True,
        activate_button_point=(0.45, 0.65),
        inventory_open=False,
    )
    sc_travel = rd.atlas(travel_frame, obs_travel, None)
    assert sc_travel is not None and "travel_only" in sc_travel.signals and "occupied" not in sc_travel.signals
    rd.close()


def test_v11482_tracked_point_follows_shifted_device_and_blocks_portal_drift():
    from types import SimpleNamespace
    import cv2
    from play_runtime.vision_score_scene import Option, tracked_point
    from play_runtime.vision_session import _score_ui

    rng = np.random.default_rng(482)
    before = rng.integers(15, 50, (576, 960, 3), np.uint8)
    plaque = np.full((15, 41, 3), (12, 14, 18), np.uint8)
    cv2.putText(plaque, "DEVICE", (3, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (215, 200, 165), 1)
    before[293:308, 249:290] = plaque

    after = rng.integers(15, 50, (576, 960, 3), np.uint8)
    after[369:384, 225:266] = plaque
    after[288:316, 255:285] = (240, 190, 20)

    action = Option("click", point=(269, 300), label="device")
    assert tracked_point(action, before, after) == (245, 376)

    sent = []
    offer = SimpleNamespace(screen="hideout", action=action)
    assert _score_ui(
        offer,
        {"client": (0, 0, 960, 576)},
        lambda: None,
        lambda cmd, params: sent.append((cmd, params)) or {"ok": True},
        frames=lambda: (before, after),
    )
    assert sent == [
        ("mouse_curve", {"x": 245, "y": 376, "duration": 55}),
        ("click", {"x": 245, "y": 376, "button": "left", "holdMs": 40, "aimed": True}),
    ]

    sent.clear()
    gone = rng.integers(15, 50, (576, 960, 3), np.uint8)
    gone[288:316, 255:285] = (240, 190, 20)
    assert tracked_point(action, before, gone) is None
    assert not _score_ui(
        offer,
        {"client": (0, 0, 960, 576)},
        lambda: None,
        lambda cmd, params: sent.append((cmd, params)) or {"ok": True},
        frames=lambda: (before, gone),
    )
    assert sent == []

    portal_over = rng.integers(15, 50, (576, 960, 3), np.uint8)
    portal_over[369:384, 225:266] = plaque
    portal_over[371:382, 240:251] = (245, 195, 25)
    assert tracked_point(action, before, portal_over) is None

    top_before = rng.integers(15, 50, (576, 960, 3), np.uint8)
    top_before[43:58, 300:341] = plaque
    top_after = rng.integers(15, 50, (576, 960, 3), np.uint8)
    top_after[32:47, 305:346] = plaque
    assert tracked_point(Option("click", point=(320, 50), label="device"), top_before, top_after) == (325, 39)


def test_v11482_pause_menu_reuses_passed_reader_and_skips_same_frame_recheck(monkeypatch):
    import inspect
    import play_runtime.demo_recording as demo
    import play_runtime.vision_score_scene as scene_mod
    import play_runtime.vision_session as session_mod

    dlg = np.full((576, 960, 3), 24, np.uint8)
    dlg[118:248, 390:570] = 28
    dlg[118, 390:570] = 180
    dlg[248, 390:570] = 180
    dlg[258:282, 430:530] = 52
    dlg[258, 430:530] = 170
    dlg[282, 430:530] = 170

    RealReader = scene_mod.Reader
    created = []
    monkeypatch.setattr(demo, "_ATLAS_OCR_READER", None)
    monkeypatch.setattr(scene_mod, "Reader", lambda *a, **k: created.append("new") or (_ for _ in ()).throw(AssertionError("second Reader init")))

    class SingleReader:
        def __init__(self):
            self.frame = dlg
            self.original = dlg
            self.calls = []

        def region(self, frame, box, scale=4.):
            self.calls.append(box)
            if box[1] < 245:
                return [{"text": "정말 파괴하시겠습니까?"}]
            return [{"text": "취소"}]

    rd = SingleReader()
    is_pause, dismiss = demo._pause_menu_info(dlg, rd)
    assert is_pause is True and dismiss == (480, 270)
    assert created == []
    assert demo._ATLAS_OCR_READER is None
    assert len(rd.calls) >= 2

    scene_obj = RealReader.__new__(RealReader)
    scene_obj.frame = dlg
    scene_obj.original = dlg
    scene_calls = []
    scene_obj.region = lambda frame, box, scale=4.: (
        scene_calls.append(box) or ([{"text": "정말 파괴하시겠습니까?"}] if box[1] < 245 else [{"text": "취소"}])
    )
    out = RealReader._read_scene(scene_obj, dlg, "field", None, None, None)
    assert out is not None and "pause_dismiss" in out.signals
    assert created == [] and demo._ATLAS_OCR_READER is None and len(scene_calls) >= 2

    play_src = inspect.getsource(session_mod._play).split("def _play_score_frame():", 1)[1]
    assert "last_frame is not frame and demo._pause_menu(last_frame, score_run.reader)" in play_src
    assert play_src.count("demo._pause_menu(") == 3
    assert "demo._pause_menu(last_frame)" not in play_src


def test_v11484_travel_only_keeps_outer_hunting_nodes_and_slot_node_travel_text_is_not_travel_only(monkeypatch):
    from pathlib import Path
    import cv2
    from play_runtime import vision_score_scene as sc
    from play_runtime.vision_atlas_mapping import AtlasObservation, AtlasNodeCandidate, build_atlas_observation_from_frame

    reader = sc.Reader()
    f = np.full((576, 960, 3), 42, np.uint8)
    f[9:22, 594:607] = (18, 33, 199)
    reader.bind(f, f)
    inner = AtlasNodeCandidate("behind", .48, .36)
    outer_left = AtlasNodeCandidate("outer_l", 142 / 960, 128 / 576)
    outer_right = AtlasNodeCandidate("outer_r", 740 / 960, 290 / 576)
    obs_refuge = AtlasObservation(
        zone_kind="hideout",
        atlas_ui_open=True,
        atlas_nodes=(inner, outer_left, outer_right),
        atlas_node_selected=False,
        inventory_open=False,
        waystone_slot_point=None,
    )
    monkeypatch.setattr(sc, "activation_point", lambda *_: (425, 290))
    monkeypatch.setattr(reader, "region", lambda *args: [{"text": "이동"}])
    sc_refuge = reader.atlas(f, obs_refuge, None)
    assert "travel_only" in sc_refuge.signals
    node_pts = [t.point for t in sc_refuge.targets if t.name == "node"]
    assert (142, 128) in node_pts and (740, 290) in node_pts
    assert (round(.48 * 960), round(.36 * 576)) not in node_pts
    assert not any(t.name == "activate" for t in sc_refuge.targets)
    assert any(t.name == "close" for t in sc_refuge.targets)

    obs_hunt_slot = AtlasObservation(
        zone_kind="hideout",
        atlas_ui_open=True,
        atlas_nodes=(outer_left, outer_right),
        atlas_node_selected=True,
        waystone_inserted=False,
        waystone_slot_point=(0.415, 0.5466),
        activate_button_point=(425 / 960, 390 / 576),
        inventory_open=False,
    )
    sc_hunt = reader.atlas(f, obs_hunt_slot, None)
    assert "travel_only" not in sc_hunt.signals
    assert "selected" in sc_hunt.signals

    evidence_node = Path(r"C:\Users\NX3GAMES\AppData\Local\Poe2Guide\training\score_rl\evidence\node.jpg")
    if evidence_node.is_file():
        from dataclasses import replace as dc_replace
        raw_node = cv2.imread(str(evidence_node))
        fn = cv2.resize(raw_node, (960, 576), interpolation=cv2.INTER_AREA)
        r_live = sc.Reader()
        r_live.bind(fn, raw_node)
        obs_live = dc_replace(build_atlas_observation_from_frame(fn, zone_kind="hideout"), inventory_open=False)
        monkeypatch.setattr(sc, "activation_point", lambda *_: (580, 272))
        monkeypatch.setattr(r_live, "region", lambda *args: [{"text": "이동"}])
        sc_live = r_live.atlas(fn, obs_live, None)
        assert "travel_only" in sc_live.signals
        live_nodes = [t for t in sc_live.targets if t.name == "node"]
        assert len(live_nodes) >= 1
        assert all(not (465 <= t.point[0] <= 695 and 107 <= t.point[1] <= 304) for t in live_nodes)
        assert any(t.name == "close" for t in sc_live.targets)


def test_v11484_bag_occupied_cells_ignores_single_pixel_noise_and_inserted_node_not_travel_only(monkeypatch):
    import numpy as np
    from play_runtime import vision_score_scene as sc
    from play_runtime.vision_atlas_mapping import AtlasObservation

    raw = np.zeros((1351, 2560, 3), np.uint8)
    pitch = 1351 * .0486
    xs = [round(2560 * .683 + pitch * i) for i in range(13)]
    ys = [round(1351 * .55 + pitch * j) for j in range(6)]
    for x in xs:
        raw[ys[0]:ys[-1], max(0, x - 1):x + 2] = (75, 75, 75)
    for y in ys:
        raw[max(0, y - 1):y + 2, xs[0]:xs[-1]] = (75, 75, 75)
    raw[(ys[0] + ys[1]) // 2, (xs[0] + xs[1]) // 2] = (255, 255, 255)
    assert sc._bag_occupied_cells(raw) == ()
    cx1, cy1 = (xs[2] + xs[3]) // 2, (ys[1] + ys[2]) // 2
    raw[cy1 - 12:cy1 + 12, cx1 - 12:cx1 + 12] = (170, 175, 140)
    occ = sc._bag_occupied_cells(raw)
    assert occ == ((round((xs[2] + xs[3]) * 480 / 2560), round((ys[1] + ys[2]) * 288 / 1351)),)

    f = np.full((576, 960, 3), 40, np.uint8)
    reader = sc.Reader()
    reader.bind(f, f)
    monkeypatch.setattr(sc, "activation_point", lambda *_: (425, 390))
    monkeypatch.setattr(reader, "region", lambda *args: [{"text": "이동"}])
    obs_inserted = AtlasObservation(
        zone_kind="hideout",
        atlas_ui_open=True,
        atlas_node_selected=False,
        waystone_inserted=True,
        waystone_slot_point=(0.415, 0.5466),
        activate_button_point=(425 / 960, 390 / 576),
        inventory_open=False,
    )
    sc_ins = reader.atlas(f, obs_inserted, None)
    assert sc_ins is not None and "travel_only" not in sc_ins.signals

