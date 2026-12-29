import cv2
import numpy as np

from play_runtime.vision_atlas_progress import AtlasProgress


def row(text, x, y, w=120, h=12):
    return dict(text=text, x=x, y=y, w=w, h=h)


def scene(points=1, linked=True, allocated=False):
    f = np.zeros((576, 960, 3), np.uint8)
    if linked:
        cv2.line(f, (307, 250), (350, 250), (100, 161, 201), 2)
    for pt, color in [
        ((300, 250), (69, 166, 206)),
        ((358, 250), (69, 166, 206) if allocated else (104, 108, 111)),
    ]:
        cv2.circle(f, pt, 9, color, 2)
        cv2.line(f, (pt[0] - 2, pt[1] - 2), (pt[0] + 2, pt[1] + 2), (135, 135, 135), 2)
    cv2.rectangle(f, (378, 201), (612, 278), (95, 121, 141), 2)
    rows = [
        row("아틀라스 패시브 스킬 트리", 422, 11),
        row(f"남은 포인트: {points}", 461, 37),
        row("지도 보스가 떨어뜨리는 경로석의 수량 10% 증가", 384, 226, 216),
        row("클릭하여 할당", 384, 250),
    ]
    return f, rows


def test_korean_live_atlas_header_with_visible_close_has_no_inferred_allocation(monkeypatch):
    from types import SimpleNamespace
    from play_runtime import vision_score_scene as vision
    f=np.zeros((576,960,3),np.uint8)
    rows=[row("아틀라스 스킬",453,13,52,10),row("0/75",470,466,30,10)]
    reader=SimpleNamespace(region=lambda *args:rows)
    p=AtlasProgress()
    p.requested=True
    assert p.panel(reader,f,None,None,"") is None
    monkeypatch.setattr(vision,"_close_button",lambda frame,box:(600,15))
    observed=p.panel(reader,f,None,None,"")
    assert observed and observed.screen=="atlas_tree" and p.points is None
    choices=vision.options(observed,())
    assert any(c.kind=="wait" for c in choices)
    assert any(c.label=="close" and c.point==(600,15) for c in choices)
    assert not any(c.label=="atlas_allocate" for c in choices)
    assert "atlas_close_ready" in observed.signals
    rows.extend([row("아틀라스 스킬",90,44), row("0/75",490,50)])
    assert p.panel(reader,f,None,None,"").screen=="atlas_tree" and p.points is None
    rows.append(row("캐릭터 패시브 트리",390,14))
    assert p.panel(reader,f,None,None,"") is None
    rows[:]=[row("아틀라스 스킬",452,42,52,10)]
    assert p.panel(reader,f,None,None,"") is None
    rows[:]=[row("아틀라스 스킬",110,13,52,10)]
    assert p.panel(reader,f,None,None,"") is None


def test_no_node_analysis_without_readable_points_or_a_pending_receipt(monkeypatch):
    from play_runtime import vision_atlas_progress as progress
    f,rows=scene(0)
    p=AtlasProgress()
    monkeypatch.setattr(progress,"_nodes",lambda *args: (_ for _ in ()).throw(AssertionError("unexpected scan")))
    result=p.observe(f,rows[:1])
    assert result.tree_open and result.points is None and not result.inspect_points
    result=p.observe(f,rows[:2])
    assert result.tree_open and result.points==0 and not p.offered


def test_title_read_is_reused_only_for_identical_pixels_in_the_same_capture(monkeypatch):
    from play_runtime.vision_score_scene import Reader
    reader=Reader()
    frame=np.zeros((576,960,3),np.uint8)
    box=(420,1,540,36)
    calls=[]
    def read(image,scale):
        calls.append(scale)
        return [row("세계",50,10)]
    monkeypatch.setattr(reader,"read_text",read)
    reader.bind(frame,frame,1.)
    first=reader.region(frame,box,4.)
    first[0]["text"]="unrelated"
    assert reader.region(frame,box,4.)[0]["text"]=="세계" and len(calls)==1
    frame[12,461]=255
    reader.region(frame,box,4.)
    assert len(calls)==2
    reader.bind(frame,frame,2.)
    reader.region(frame,box,4.)
    assert len(calls)==3
    reader.close()


def test_only_dedicated_control_can_open_and_quest_is_observed():
    p = AtlasProgress()
    f = np.zeros((576, 960, 3), np.uint8)
    rows = [
        row("아틀라스 패시브 스킬 트리", 700, 475),
        row("선도자의 유산", 840, 134),
        row("선도자 탑으로 이동하기", 823, 152),
    ]
    assert p.observe(f, rows).open_point is None
    cv2.rectangle(f, (690, 468), (828, 497), (112, 130, 161), 2)
    assert p.observe(f, rows).open_point is None
    cv2.rectangle(f, (691, 440), (709, 460), (112, 130, 161), 2)
    assert p.observe(f, rows, (700, 451)).open_point == (700, 451)
    rows[0]["text"] += " 열기"
    z = p.observe(f, rows)
    assert z.open_point == (760, 481) and not z.tree_open and "선도자 탑" in z.quest


def test_only_selected_connected_supply_node_can_spend_one_point():
    p = AtlasProgress()
    f, rows = scene()
    obs = p.observe(f, rows, (358, 250))
    assert obs.tree_open and obs.points == 1 and (358, 250) in obs.inspect_points
    assert obs.allocate_point is None and not p.accepted((358, 250))
    obs = p.observe(f.copy(), rows, (358, 250))
    assert obs.allocate_point == (358, 250) and p.accepted(obs.allocate_point)
    assert p.observe(f, rows, (358, 250)).allocate_point is None
    changed, rr = scene(points=0, allocated=True)
    assert not p.observe(changed, rr, (358, 250)).verified
    assert p.observe(changed.copy(), rr, (358, 250)).verified
    assert not p.observe(changed, rr, (358, 250)).verified


def test_wrong_tree_ambiguous_points_unlinked_and_unrelated_tooltip():
    for mode in ("character", "ambiguous", "unlinked", "refund", "no_points", "untied", "decrease"):
        f, rs = scene(0 if mode == "no_points" else 3, mode != "unlinked")
        if mode == "character":
            rs[0]["text"] = "패시브 스킬 트리"
        if mode == "ambiguous":
            rs.append(row("남은 포인트: 2", 125, 40))
        if mode == "refund":
            rs.append(row("포인트 반환", 384, 263))
        if mode == "untied":
            rs[2]["x"] = 42
        if mode == "decrease":
            rs[2]["text"] = "발견하는 경로석의 수량 10% 감소"
        p = AtlasProgress()
        for _ in range(3):
            assert p.observe(f.copy(), rs, (358, 250)).allocate_point is None


def test_points_change_alone_or_return_to_tree_is_not_verified():
    p = AtlasProgress()
    f, rs = scene(3)
    for _ in range(2):
        p.observe(f.copy(), rs, (358, 250))
    assert p.accepted((358, 250))
    zero, rr = scene(2)
    assert not p.observe(zero, rr).verified and not p.observe(zero.copy(), rr).verified
    assert not p.observe(f, []).verified
    other, rs = scene(2, allocated=True)
    assert not p.observe(other, rs).verified and not p.observe(other.copy(), rs).verified


def test_missing_panel_after_ack_cannot_authorize_repeated_spend():
    p = AtlasProgress()
    f, rows = scene(2)
    for _ in range(2):
        p.observe(f.copy(), rows, (358, 250))
    assert p.accepted((358, 250))
    p.observe(f, [])
    for _ in range(3):
        assert p.observe(f.copy(), rows, (358, 250)).allocate_point is None
    assert not p.accepted((358, 250))


def test_locked_or_multi_point_node_cannot_be_allocated():
    for extra in ("연결되지 않음", "할당 비용: 2포인트", "Not connected"):
        p = AtlasProgress()
        f, rows = scene(3)
        rows.append(row(extra, 384, 263))
        for _ in range(2):
            assert p.observe(f.copy(), rows, (358, 250)).allocate_point is None


def test_connection_cannot_skip_intervening_unallocated_node():
    f, rows = scene(2)
    cv2.circle(f, (330, 250), 5, (95, 98, 101), 2)
    p = AtlasProgress()
    for _ in range(2):
        obs = p.observe(f.copy(), rows, (358, 250))
        assert (358, 250) not in obs.inspect_points
        assert obs.allocate_point is None


def test_point_deduction_cannot_verify_a_different_node_at_same_position():
    p = AtlasProgress()
    f, rows = scene(2)
    for _ in range(2):
        p.observe(f.copy(), rows, (358, 250))
    assert p.accepted((358, 250))
    new, rr = scene(1, allocated=True)
    cv2.rectangle(new, (354, 246), (358, 254), (165, 165, 165), -1)
    assert not p.observe(new, rr).verified
    assert not p.observe(new.copy(), rr).verified
def test_private_atlas_hotkey_and_panel_exclude_character_passives_and_unknown_clicks():
    from play_runtime.vision_score_scene import options,Scene,Target
    from play_runtime.vision_atlas_progress import atlas_binding
    config="[GENERAL]\nlast_selected_KBM_input_mode=wasd\n[WASD_ACTION_KEYS]\nopen_atlas_passives_screen=85 2\nopen_passive_skills_panel=80\n"
    assert atlas_binding(config)
    assert not atlas_binding(config+"other=85 2\n")
    assert not atlas_binding(config.replace("85 2","80"))
    panel=Scene("atlas_tree",(Target("atlas_allocate",(400,208)),Target("stone",(325,180))))
    assert {c.label for c in options(panel,())} == {"","atlas_allocate"}
    for screen in ("field","stash","vendor","atlas","waypoint"):
        assert not any(c.label=="atlas_allocate" for c in options(Scene(screen,panel.targets),()))


def test_only_active_binding_section_can_authorize_ctrl_u():
    from play_runtime.vision_atlas_progress import atlas_binding
    cfg="[GENERAL]\nlast_selected_KBM_input_mode=mouse\n[WASD_ACTION_KEYS]\nopen_atlas_passives_screen=85 2\n[ACTION_KEYS]\nuse_bound_skill1=85 2\n"
    assert not atlas_binding(cfg)
    assert atlas_binding(cfg.replace("use_bound_skill1","open_atlas_passives_screen"))


def test_proven_unsent_atlas_allocation_releases_reservation_before_next_observation():
    f,rs=scene(2)
    p=AtlasProgress()
    for _ in range(2):
        p.observe(f.copy(),rs,(358,250))
    assert p.accepted((358,250)) and p.cancel_unsent()
    assert p.pending is None and not p.cancel_unsent() and not p.accepted((358,250))
    for _ in range(2):
        p.observe(f.copy(),rs,(358,250))
    assert p.accepted((358,250))
    p.observe(f,rs,(358,250))
    assert not p.cancel_unsent() and p.pending is not None


def test_visible_korean_tree_survives_recheck_and_restart_without_points(monkeypatch):
    from play_runtime import vision_score_scene as vision,vision_atlas_mapping as mapping
    f=np.zeros((576,960,3),np.uint8)
    reader=vision.Reader()
    reader.bind(f,f,1.)
    monkeypatch.setattr(mapping,"_detect_atlas_top_chrome",lambda *args:True)
    monkeypatch.setattr(mapping,"_detect_inventory_panel_header",lambda *a,**k:False)
    monkeypatch.setattr(vision,"_close_button",lambda frame,box:(600,14))
    def region(frame,box,scale):
        return [row("아틀라스 스킬",33,12,53,10)] if box==(420,1,540,36) else []
    monkeypatch.setattr(reader,"region",region)
    actual=reader.read(f,"hideout","",None,False,False,private_hub=True)
    assert actual and actual.screen=="atlas_tree" and actual.targets==(vision.Target("close",(600,14)),)
    assert reader.read(f,"hideout","",None,False,False,private_hub=False) is None
    p=AtlasProgress()
    assert p.panel(reader,f,actual,None,"") is actual and not p.requested
    assert {a.label for a in vision.options(actual,())}=={"","close","close_atlas_tree"}
    p.requested=True
    p._missing_since=1.
    checked=p.panel(reader,f,actual,None,"")
    assert checked and checked.targets==actual.targets and not p.offered and p.points is None
    assert p._missing_since is None
    monkeypatch.setattr(reader,"region",lambda f,b,s:region(f,b,s) if b[0] else [row("남은 포인트: 2",450,31)])
    assert p.panel(reader,f,actual,None,"").screen=="atlas_tree" and p.points==2
    monkeypatch.setattr(reader,"region",region)
    monkeypatch.setattr(vision,"_close_button",lambda *args:None)
    assert reader.read(f,"hideout","",None,False,False,private_hub=True) is None
    reader.close()


def test_pending_tree_does_not_hide_the_verified_world_screen():
    from types import SimpleNamespace
    from play_runtime.vision_score_scene import Scene,Target
    p=AtlasProgress()
    p.requested=True
    f=np.zeros((576,960,3),np.uint8)
    actual=Scene("atlas",(Target("node",(482,100)),Target("close",(600,16))),signals=("atlas",))
    reader=SimpleNamespace(region=lambda *args: [row("세계",472,11)])
    assert p.panel(reader,f,None,None,"메뉴 또는 패널") is None
    assert p.requested
    assert p.panel(reader,f,actual,None,"메뉴 또는 패널")==actual
    assert not p.requested and not p.allocated and p.points is None
    assert not p.accepted((482,100))


def test_unopened_tree_returns_to_verified_hideout_and_keeps_hotkey_checked(monkeypatch):
    from play_runtime import vision_atlas_progress as progress
    from play_runtime.vision_score_scene import Scene
    from types import SimpleNamespace
    p=AtlasProgress()
    p.requested=p.checked=True
    f=np.zeros((576,960,3),np.uint8)
    floor=Scene("hideout",inventory_closed=True)
    reader=SimpleNamespace(region=lambda *unused:[])
    clock=[20.]
    monkeypatch.setattr(progress.time,"monotonic",lambda:clock[0])
    assert p.panel(reader,f,floor,None,"") is None
    clock[0]+=3
    assert p.panel(reader,f,floor,None,"") is floor and not p.requested and p.checked


def test_uncertain_allocation_can_close_verified_tree_without_another_spend(monkeypatch):
    from types import SimpleNamespace
    from play_runtime import vision_atlas_progress as progress
    p=AtlasProgress()
    p.requested=p.checked=True
    clock=[10.]
    monkeypatch.setattr(progress.time,"monotonic",lambda:clock[0])
    f,rs=scene(2)
    for _ in range(2):
        p.observe(f.copy(),rs,(358,250))
    assert p.accepted((358,250))
    reader=SimpleNamespace(region=lambda *args:rs[:2])
    assert "atlas_close_ready" not in p.panel(reader,f,None,None,"").signals
    clock[0]+=3.
    panel=p.panel(reader,f,None,None,"")
    assert "atlas_close_ready" in panel.signals and panel.targets == ()
    assert p.pending and not p.accepted((358,250)) and not p.cancel_unsent()


def test_multiple_targets_keep_hover_for_second_frame_and_points_read_once():
    from types import SimpleNamespace
    f,rows=scene(2)
    cv2.line(f,(300,243),(300,199),(100,161,201),2)
    cv2.circle(f,(300,190),9,(104,108,111),2)
    rows[1]["y"]=75
    p=AtlasProgress()
    p.requested=True
    def region(_frame,box,_scale):
        return [dict(r,x=r["x"]-box[0],y=r["y"]-box[1]) for r in rows
                if box[0]<=r["x"]<box[2] and box[1]<=r["y"]<box[3]]
    reader=SimpleNamespace(region=region)
    first=p.panel(reader,f,None,(358,250),"")
    assert "atlas_close_ready" in first.signals
    assert {t.point for t in first.targets if t.name=="unread"} == {(300,190),(358,250)}
    assert not any(t.name=="atlas_allocate" for t in first.targets)
    second=p.panel(reader,f.copy(),None,(358,250),"")
    assert "atlas_close_ready" in second.signals
    assert {t.point for t in second.targets if t.name=="unread"} == {(300,190),(358,250)}
    assert [t.point for t in second.targets if t.name=="atlas_allocate"] == [(358,250)]


def test_atlas_icon_too_close_to_edges_is_not_classified():
    from play_runtime.vision_atlas_progress import _icon_pattern
    gray=np.zeros((576,960),np.uint8)
    for pt in ((0,120),(958,120),(208,0),(208,575)):
        assert _icon_pattern(gray,pt,12.) is None


def test_covered_atlas_tree_title_and_close_button_stay_observable_without_false_positives(monkeypatch):
    from play_runtime import vision_score_scene as vision, vision_atlas_mapping as mapping

    frame = np.full((576, 960, 3), 92, np.uint8)
    frame[6:150, 475:675] = 18
    reader = vision.Reader()
    reader.bind(frame, frame, 1.)
    monkeypatch.setattr(mapping, "_detect_atlas_top_chrome", lambda *args: True)
    monkeypatch.setattr(mapping, "_detect_inventory_panel_header", lambda *a, **k: False)
    monkeypatch.setattr(vision, "_close_button", lambda *_args: None)

    rows_3x = [row("아틀라", 44, 12, 25, 10)]
    rows_4x = []
    header_rows = []

    def region(_f, box, scale):
        if box == (420, 1, 540, 36) and scale == 4.:
            return list(rows_4x)
        if box == (410, 1, 540, 36) and scale == 3.:
            return list(rows_3x)
        if box == (0, 0, 960, 96) and scale == 2.:
            return list(header_rows)
        return []

    monkeypatch.setattr(reader, "region", region)
    observed = reader.read(frame, "hideout", "", None, False, False, private_hub=True)
    assert observed is not None
    assert observed.screen == "atlas_tree"
    assert observed.targets == ()
    assert set(observed.signals) == {"atlas_close_ready", "covered_title"}

    progress = AtlasProgress()
    progress.requested = True
    progress._missing_since = 5.
    kept = progress.panel(reader, frame, observed, None, "")
    assert kept == observed
    assert progress.requested is True
    assert progress._missing_since is None
    choice_labels = {(c.kind, c.label) for c in vision.options(kept, ())}
    assert choice_labels == {("wait", ""), ("panel", "close_atlas_tree")}

    non_priv = reader.read(frame, "hideout", "", None, False, False, private_hub=False)
    assert non_priv is None or non_priv.screen != "atlas_tree"
    town_sc = reader.read(frame, "town", "", None, False, False, private_hub=True)
    assert town_sc is None or town_sc.screen != "atlas_tree"
    assert reader.read(frame, "field", "", None, False, False, private_hub=True).screen == "field"
    assert reader.read(frame, "field", "메뉴 또는 패널", None, False, False, private_hub=True).screen == "field"

    bright = frame.copy()
    bright[6:150, 475:675] = 95
    assert reader.read(bright, "hideout", "", None, False, False, private_hub=True) is None

    rows_3x[:] = [row("아틀", 44, 12, 18, 10)]
    assert reader.read(frame, "hideout", "", None, False, False, private_hub=True) is None

    rows_3x[:] = [row("아틀라", 44, 12, 25, 10), row("패시브 스킬 트리", 40, 12, 80, 10)]
    assert reader.read(frame, "hideout", "", None, False, False, private_hub=True) is None

    rows_3x[:] = [row("아틀라", 44, 12, 25, 10)]
    for bad_header in ("캐릭터 패시브 트리", "패시브 스킬", "패시브 스킬 반환", "Passive Refund"):
        header_rows[:] = [row(bad_header, 410, 14, 96, 12)]
        assert progress.panel(reader, frame, observed, None, "") is None

    header_rows[:] = [row("아틀라스 패시브 스킬 트리", 410, 14, 140, 12)]
    resumed = progress.panel(reader, frame, observed, None, "")
    assert resumed is not None and resumed.screen == "atlas_tree"

    rows_4x[:] = [row("아틀라스 스킬", 33, 12, 52, 10)]
    rows_3x[:] = [row("아틀라스 스킬", 43, 12, 52, 10)]
    full_title_covered_close = frame.copy()
    full_title_covered_close[6:150, 503:695] = 18
    covered_close_scene = reader.read(full_title_covered_close, "hideout", "", None, False, False, private_hub=True)
    assert covered_close_scene is not None
    assert covered_close_scene.screen == "atlas_tree"
    assert set(covered_close_scene.signals) == {"atlas_close_ready", "covered_title"}

    header_rows[:] = [row("패시브 스킬", 430, 14, 72, 12)]
    assert reader.static_hub_screen(
        full_title_covered_close,
        "hideout",
        private_hub=True,
        raw=full_title_covered_close,
        atlas_requested=True,
    ) is None

    reader.close()


def test_left_covered_atlas_tree_title_with_close_button_recovers_without_extra_ocr_or_passive_false_positives(monkeypatch):
    from play_runtime import vision_score_scene as vision, vision_atlas_mapping as mapping

    frame = np.full((576, 960, 3), 92, np.uint8)
    frame[28:172, 290:472] = 18
    reader = vision.Reader()
    reader.bind(frame, frame, 1.)
    monkeypatch.setattr(mapping, "_detect_atlas_top_chrome", lambda *args: True)
    monkeypatch.setattr(mapping, "_detect_inventory_panel_header", lambda *a, **k: False)
    monkeypatch.setattr(vision, "_close_button", lambda _f, box=None: (600, 16) if box == (585, 5, 632, 43) else None)

    rows_4x = [row("'라스 스킬", 48, 12, 54, 12)]
    ocr_calls = []

    def region(_f, box, scale):
        ocr_calls.append((box, scale))
        if box == (420, 1, 540, 36) and scale == 4.:
            return list(rows_4x)
        return []

    monkeypatch.setattr(reader, "region", region)
    observed = reader.read(frame, "hideout", "", None, False, False, private_hub=True)
    assert observed is not None
    assert observed.screen == "atlas_tree"
    assert observed.targets == (vision.Target("close", (600, 16)),)
    assert set(observed.signals) == {"atlas_close_ready", "covered_title"}
    assert ocr_calls.count(((420, 1, 540, 36), 4.)) == 1
    assert ((410, 1, 540, 36), 3.) not in ocr_calls

    choice_labels = {(c.kind, c.label) for c in vision.options(observed, ())}
    assert choice_labels == {("wait", ""), ("click", "close"), ("panel", "close_atlas_tree")}
    assert reader.static_hub_screen(frame, "hideout", private_hub=True, raw=frame) == "atlas_tree"

    for suffix in ("틀라스 스킬", "'라스 스킬", "스 스킬"):
        rows_4x[:] = [row(suffix, 48, 12, 54, 12)]
        sc = reader.read(frame, "hideout", "", None, False, False, private_hub=True)
        assert sc is not None and sc.screen == "atlas_tree" and sc.targets == (vision.Target("close", (600, 16)),)

    bright = frame.copy()
    bright[28:172, 290:472] = 95
    rows_4x[:] = [row("'라스 스킬", 48, 12, 54, 12)]
    assert reader.read(bright, "hideout", "", None, False, False, private_hub=True) is None

    for bad_rows in (
        [row("패시브 스킬", 48, 12, 60, 12)],
        [row("'시브 스킬", 48, 12, 54, 12)],
        [row("스킬", 48, 12, 34, 12)],
        [row("아틀라스 반환", 48, 12, 62, 12)],
        [row("'라스 스킬", 48, 12, 54, 12), row("패시브", 20, 12, 24, 12)],
        [row("'라스 스킬", 48, 12, 54, 12), row("반환", 20, 12, 20, 12)],
        [row("'라스 스킬", 10, 12, 54, 12)],
        [row("'라스 스킬", 48, 30, 54, 12)],
        [row("'라스 스킬", 48, 12, 54, 12), row("틀라스 스킬", 48, 12, 58, 12)],
    ):
        rows_4x[:] = bad_rows
        assert reader.read(frame, "hideout", "", None, False, False, private_hub=True) is None
        assert reader.static_hub_screen(frame, "hideout", private_hub=True, raw=frame) is None

    reader.close()


def test_bottom_tooltip_covered_atlas_tree_title_recovers_with_close_and_static_hub(monkeypatch):
    from play_runtime import vision_score_scene as vision, vision_atlas_mapping as mapping

    frame = np.full((576, 960, 3), 92, np.uint8)
    frame[24:172, 380:580] = 16
    reader = vision.Reader()
    reader.bind(frame, frame, 1.)
    monkeypatch.setattr(mapping, "_detect_atlas_top_chrome", lambda *args: True)
    monkeypatch.setattr(mapping, "_detect_inventory_panel_header", lambda *a, **k: False)
    monkeypatch.setattr(vision, "_close_button", lambda _f, box=None: (600, 16) if box == (585, 5, 632, 43) else None)

    rows_4x = [row("이드기A", 33, 12, 33, 7)]
    tab_rows = []
    tip_rows = [
        row("특출난 자들의 환경", 81, 13, 78, 11),
        row("75레벨 이상 지역에 적용", 89, 38, 65, 7),
        row("무기 및 방어구가 특출난 아이템으로 발견 가능", 14, 65, 153, 9),
        row("지도 보스가 떨어뜨리는 경로석의 수량 15% 증가", 14, 78, 163, 9),
        row("미할당", 14, 104, 21, 9),
    ]

    def region(_f, box, scale):
        if box == (420, 1, 540, 36) and scale == 4.:
            return list(rows_4x)
        if box == (571, 26, 622, 51) and scale == 4.:
            return list(tab_rows)
        if box == (350, 20, 610, 185) and scale == 2.:
            return list(tip_rows)
        return []

    monkeypatch.setattr(reader, "region", region)
    observed = reader.read(frame, "hideout", "", None, False, False, private_hub=True)
    assert observed is not None
    assert observed.screen == "atlas_tree"
    assert observed.targets == (vision.Target("close", (600, 16)),)
    assert set(observed.signals) == {"atlas_close_ready", "covered_title"}
    assert reader.static_hub_screen(frame, "hideout", private_hub=True, raw=frame) == "atlas_tree"

    tab_rows[:] = [row("엔드게임", 10, 9, 26, 7)]
    assert reader.read(frame, "hideout", "", None, False, False, private_hub=True) is None
    tab_rows[:] = []

    for bad_tip in (
        [row("패시브 스킬 포인트 반환", 20, 20, 90, 10), row("경로석", 20, 40, 40, 10)],
        [row("캐릭터 패시브", 20, 20, 70, 10), row("미할당", 20, 40, 25, 10)],
        [row("무기 세트 1", 20, 20, 50, 10), row("아틀라스", 20, 40, 40, 10)],
        [row("화폐 보관함", 20, 20, 50, 10)],
    ):
        tip_rows[:] = bad_tip
        assert reader.read(frame, "hideout", "", None, False, False, private_hub=True) is None
        assert reader.static_hub_screen(frame, "hideout", private_hub=True, raw=frame) is None

    tip_rows[:] = [row("지도 보스가 떨어뜨리는 경로석의 수량 15% 증가", 14, 78, 163, 9), row("미할당", 14, 104, 21, 9)]
    bright = frame.copy()
    bright[24:172, 380:580] = 95
    assert reader.read(bright, "hideout", "", None, False, False, private_hub=True) is None

    reader.close()


