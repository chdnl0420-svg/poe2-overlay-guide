from types import SimpleNamespace

import numpy as np
import pytest

from play_runtime.vision_score_scene import Option, Scene, Target, guided_options


@pytest.mark.parametrize("center,axes,angle",[((320,160),(17,43),18),((611,310),(26,37),-28)])
def test_dim_angled_portal_requires_a_dark_colored_core_and_enclosing_halo(center,axes,angle):
    import cv2
    from play_runtime.vision_score_scene import rings,_hub_rings
    image=np.full((576,960,3),(23,36,71),np.uint8)
    for core,arc in (((24,24,24),360),((44,12,13),185),((144,54,74),360),((44,12,13),360)):
        trial=image.copy()
        cv2.ellipse(trial,center,axes,angle,0,360,core,-1)
        cv2.ellipse(trial,center,axes,angle,0,arc,(168,64,85),5)
        found=_hub_rings(trial,None,"hideout")
        assert not _hub_rings(trial,None,"town")
        assert not rings(trial)
        if core==(44,12,13) and arc==360:
            assert len(found)==1 and np.linalg.norm(np.subtract(found[0],center))<=2
        else:
            assert not found


def test_dim_ring_does_not_replace_independent_caption_or_hide_a_choice(monkeypatch):
    from play_runtime import vision_score_scene as sc
    frame=np.zeros((576,960,3),np.uint8)
    frame[100:180,200:244]=(255,130,30)
    monkeypatch.setattr(sc,"_dim_portals",lambda f:((340,170),(217,110)))
    caption=lambda x,y:(x,y+10)
    original=sc.rings(frame,caption)
    assert original==[(222,110)]
    assert sc._hub_rings(frame,caption,"hideout")==original+[(340,170)]


def test_dim_detector_keeps_bright_blue_edges_when_the_center_is_dark():
    from play_runtime import vision_score_scene as sc
    import cv2
    f=np.zeros((576,960,3),np.uint8)
    cv2.ellipse(f,(405,184),(24,40),12,0,360,(44,12,13),-1)
    cv2.ellipse(f,(405,184),(24,40),12,0,360,(210,110,80),5)
    assert list(sc._dim_portals(f))


@pytest.mark.parametrize("bright",[True,False])
def test_new_portal_observations_retain_only_a_verified_interior_point(monkeypatch,bright):
    import cv2
    from play_runtime import vision_score_scene as sc
    monkeypatch.setattr(sc,"_waypoint",lambda *a:None)
    reader=sc.Reader()
    monkeypatch.setattr(reader,"_landmark_targets",lambda *a,**k:[])
    def seen(t,x=None):
        frame=np.full((576,960,3),(23,36,71),np.uint8)
        if x:
            cv2.ellipse(frame,(x,195),(24,39),16,0,360,(41,11,15),-1)
            cv2.ellipse(frame,(x,195),(24,39),16,0,360,(245,187,101) if bright else (165,72,80),7)
        reader.bind(frame,frame,t)
        return [v.point for v in reader.hub(frame,"hideout").targets if v.name=="ring"]
    try:
        start=seen(1.,470)
        assert len(start)==1
        assert seen(1.1,472)==start
        assert seen(1.2,469)==start
        shifted=seen(1.3,490)
        assert shifted and shifted!=start
        assert not seen(1.4)
        assert seen(1.5,488)!=shifted
        assert seen(4.,490)==shifted
    finally:
        reader.close()


@pytest.mark.parametrize("other",[(421,178,60,78,30.),(443,175,60,78,30.)])
def test_anchor_with_two_overlapping_portal_interiors_is_not_reused(monkeypatch,other):
    from play_runtime import vision_score_scene as sc
    f=np.zeros((576,960,3),np.uint8)
    reader=sc.Reader()
    try:
        reader.bind(f,f,1.)
        monkeypatch.setattr(sc,"_portal_ellipses",lambda frame:(((441,175,44,68,12.),),None,None))
        assert reader._ring_points(f,((441,175),))==((441,175),)
        reader.bind(f,f,1.1)
        main=(443,175,44,68,12.)
        monkeypatch.setattr(sc,"_portal_ellipses",lambda frame:((main,),None,None))
        monkeypatch.setattr(sc,"_dim_ellipses",lambda frame:iter((other,)))
        assert reader._ring_points(f,((443,175),))==((443,175),)
        assert not reader._rings
    finally:
        reader.close()


def test_caption_alone_cannot_become_a_portal_anchor(monkeypatch):
    from play_runtime import vision_score_scene as sc
    frame=np.zeros((576,960,3),np.uint8)
    reader=sc.Reader()
    try:
        reader.bind(frame,frame,3.)
        assert reader._ring_points(frame,((437,170),))==((437,170),)
        reader.bind(frame,frame,3.1)
        monkeypatch.setattr(sc,"_portal_ellipses",lambda frame:(((439,170,42,70,15.),),None,None))
        assert reader._ring_points(frame,((439,170),))==((439,170),)
    finally:
        reader.close()


def test_waypoint_exclusion_also_breaks_portal_history(monkeypatch):
    from play_runtime import vision_score_scene as sc
    frame=np.zeros((576,960,3),np.uint8)
    reader=sc.Reader()
    monkeypatch.setattr(reader,"_landmark_targets",lambda *a,**k:[])
    try:
        for t,x,wp in ((1.,440,None),(1.1,443,(376,190)),(1.2,443,None)):
            reader.bind(frame,frame,t)
            monkeypatch.setattr(sc,"_waypoint",lambda *a:wp)
            monkeypatch.setattr(sc,"_portal_ellipses",lambda f:(((x,190,48,70,10.),),None,None))
            scene=reader.hub(frame,"hideout")
            ring=[v.point for v in scene.targets if v.name=="ring"]
            assert ring==([] if wp else [(x,190)])
            if wp:
                assert not reader._rings
    finally:
        reader.close()


def test_close_search_prefilters_blank_centers_and_matches_pixel_reference(monkeypatch):
    from play_runtime import vision_score_scene as sc
    from unittest.mock import Mock
    original=sc.panels._is_red_close_at
    probe=Mock(wraps=original)
    monkeypatch.setattr(sc.panels,"_is_red_close_at",probe)
    img=np.zeros((576,960,3),np.uint8)
    roi=(272,19,312,52)
    assert sc._close_button(img,roi) is None
    assert not probe.called
    for red in (134,135,172):
        img[30:42,288:300,2]=red
        points=[(x,y) for x in range(272,312)for y in range(19,52)
                if original(img,x,y,min_y=6)]
        expected=tuple(map(int,np.median(points,axis=0).round())) if points else None
        assert sc._close_button(img,roi)==expected


def test_ocr_reuses_identical_bound_pixels_but_never_old_identity_after_one_pixel_change(monkeypatch):
    from play_runtime.vision_score_scene import Reader
    reader=Reader()
    frame=np.zeros((576,960,3),np.uint8)
    native=np.zeros((1152,1920,3),np.uint8)
    box=(98,18,248,53)
    calls=[]
    def ocr(patch,scale):
        calls.append(scale)
        return [dict(text="길드 보관함" if patch.any() else "보관함",x=5,y=5,w=55,h=14)]
    monkeypatch.setattr(reader,"read_text",ocr)
    reader.bind(frame,native,1.)
    result=reader.region(frame,box,4.)
    result[0]["text"]="변경"
    reader.bind(frame,native.copy(),2.)
    assert reader.region(frame,box,4.)[0]["text"]=="보관함"
    assert len(calls)==1
    native[37,197]=1
    reader.bind(frame,native,3.)
    assert reader.region(frame,box,4.)[0]["text"]=="길드 보관함"
    reader.region(frame,box,3.)
    assert len(calls)==3
    reader.close()


def test_world_labels_are_not_workbench_title_evidence():
    from play_runtime.vision_score_scene import _has_workbench_title_box
    row=dict(x=60,y=7,w=74,h=14)
    assert not _has_workbench_title_box([dict(row,text="길드 보관함")])
    assert not _has_workbench_title_box([dict(row,text="임의의 이름")])
    assert _has_workbench_title_box([dict(row,text="분해 작업대")])
    assert _has_workbench_title_box([dict(row,text="제련 장인의"),dict(row,x=140,text="작업대")])


def test_hideout_choices_contain_observed_device_and_movement_only():
    scene = Scene("hideout", (Target("device", (490, 290)), Target("stone", (700, 190))),
                  inventory_closed=True)
    choices = guided_options(scene, {"move_up": "w"})
    assert any(c.kind == "click" and c.label == "device" for c in choices)
    assert any(c.keys == ("move_up",) for c in choices)
    assert all(not c.point or c.point == (490, 290) for c in choices)


def test_unobserved_scene_and_equipment_only_offer_wait():
    assert guided_options(None, {}) == [Option("wait")]
    scene = Scene("atlas", (Target("stone", (740, 215)), Target("node", (880, 265))))
    assert guided_options(scene, {}) == [Option("wait")]


def test_worker_rejection_records_known_reason_without_private_text():
    from play_runtime.vision_session import _rejection_code,_sanitize_drop_reason
    for prefix,reason in (("worker_rejected","stale_observation"),("worker_dispatch","cursor_move_failed"),
                          ("worker_rejected","guarded_click"),("worker_rejected","unexpected_click")):
        code=_rejection_code(prefix,reason)
        assert code.replace("_","").isalnum() and code.isascii()
        assert _sanitize_drop_reason(code)!="redacted" and reason in code
    assert _rejection_code("worker_dispatch","message from guild chat")=="worker_dispatch"
    assert _rejection_code("worker_dispatch",{})=="worker_dispatch"


def test_translucent_label_needs_current_matching_text_and_distinct_foreground():
    from play_runtime.vision_score_scene import matching_veiled_label
    rng=np.random.default_rng(79)
    title=rng.integers(0,248,(9,130,3),np.uint8)
    dim=np.rint(title*.26).astype(np.uint8)
    assert matching_veiled_label(title,dim)
    for different in (title,dim[:,::-1],np.zeros_like(title),dim[:,:-1],np.roll(dim,3,axis=1)):
        assert not matching_veiled_label(title,different)
    hidden=dim.copy()
    hidden[:,46:83]=70
    assert not matching_veiled_label(title,hidden)
    assert not matching_veiled_label(np.full_like(title,200),np.full_like(title,50))


def test_passive_storage_signature_fails_on_chat_even_with_same_grid():
    from play_runtime.vision_score_scene import passive_grid_signature
    frame=np.zeros((576,960,3),np.uint8)
    for y in (286,312,338,364,393):
        frame[y,16:302]=96
    frame[450:461:2,50:239:3]=210
    reference=passive_grid_signature(frame)
    assert reference is not None
    ambient=frame.copy()
    ambient[325:349,332:346]=2
    assert passive_grid_signature(ambient)==reference
    for y in (303,381,393,409,445):
        changed=ambient.copy()
        changed[y:y+19,16:348]=31
        assert passive_grid_signature(changed)!=reference
    dim=frame.copy()
    dim[400:431,16:348]+=7
    assert passive_grid_signature(dim)!=reference
    frame[450:461:2,50:239:3]=0
    assert passive_grid_signature(frame)!=reference


def test_storage_identity_is_bound_to_visible_glyphs_slot_context_and_time():
    from dataclasses import replace
    import hashlib
    from play_runtime.vision_score_scene import StockIdentity
    rng=np.random.default_rng(382)
    source=rng.integers(0,244,(1080,1920,3),np.uint8)
    box=(191,32,254,51)
    point=(31,195)
    identity=StockIdentity.capture(source,box,point,"zone",12.,1)
    fog=source.copy()
    fog[32:83,191:445]//=4
    assert not identity.matches(fog,point,"zone",13.,1)
    identity=replace(identity,completed=12.6)
    assert not identity.matches(fog,point,"zone",12.6,1)
    assert not identity.matches(fog,point,"zone",12.4,1)
    assert identity.matches(fog,point,"zone",13.,1)
    frame=np.zeros((576,960,3),np.uint8)
    identity=replace(identity,panel_digest=hashlib.sha256(frame[285:472,16:348].tobytes()).digest())
    assert identity.unchanged_panel(frame)
    frame[417,31,1]=2
    assert not identity.unchanged_panel(frame)
    for changed in ((point,"wrong",13.,1),(point,"zone",12.,1),(point,"zone",20.,1),
                    ((32,195),"zone",13.,1),(point,"zone",13.,2)):
        assert not identity.matches(fog,*changed)
    for box in (np.s_[32:82,191:445],np.s_[345:390,41:84]):
        broken=fog.copy()
        broken[box]=0
        assert not identity.matches(broken,point,"zone",13.,1)


def test_hover_receipt_cannot_be_reused_for_another_position_or_after_interruption(tmp_path):
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import StockIdentity
    from types import SimpleNamespace
    run=ScoreRun(tmp_path)
    point=(31,195)
    token=StockIdentity.capture(np.zeros((1080,1920,3),np.uint8),(191,32,254,51),point,"test",1.,1)
    try:
        hover=SimpleNamespace(action=Option("hover",point=point,label="unread"),stock_reference=token,captured=1.)
        run._observe_receipt(hover,False,1.5)
        assert run._stock_reference is None
        run._observe_receipt(hover,True,1.)
        assert run._stock_reference is None
        run._observe_receipt(hover,True,1.5)
        assert run._stock_reference.completed==1.5
        run.interrupt()
        assert run._stock_reference is None
        run._observe_receipt(hover,True,1.5)
        run._observe_receipt(SimpleNamespace(action=Option("click",point=point,label="close"),stock_reference=token),True,2.)
        assert run._stock_reference is None
    finally:
        run.close()


def test_stock_check_rejects_unknown_title_without_logging_item_text(monkeypatch):
    from play_runtime.vision_score_scene import StockIdentity
    from types import SimpleNamespace
    from dataclasses import replace
    raw=np.zeros((1080,1920,3),np.uint8)
    frame=np.zeros((576,960,3),np.uint8)
    probe=StockIdentity.capture(raw,(175,30,56,15),(31,195),"same",10.,1)
    probe=replace(probe,completed=10.2,close=(295,35))
    checks={}
    result=probe.readback(SimpleNamespace(),Scene("stash",signals=("non_personal_stash",)),
                          raw,frame,(31,195),"same",11.,checks=checks)
    assert result is None and checks=={"stage":"screen"}
    assert not any(isinstance(v,(list,np.ndarray)) for v in checks.values())


@pytest.mark.parametrize("bad",["몬스터 레벨: 66","경로석 (2등급)","Monster Level: 75","몬스터 레벨: 165"])
def test_multiscale_grade_needs_verified_level_and_rejects_conflicting_read(bad):
    from play_runtime.vision_score_scene import Reader
    from unittest.mock import Mock
    reader=Reader()
    raw=np.zeros((1351,2560,3),np.uint8)
    frame=np.zeros((576,960,3),np.uint8)
    reader.bind(frame,raw,5.)
    title={"text":"경로석 (1등급)","x":120,"y":3,"w":86,"h":11}
    row=lambda t:dict(text=t,x=111,y=24,w=110,h=12)
    blurred=[title,row("몬스터 레벨%5")]
    correct=[title,row("몬스터 레벨: 65")]
    reader._tooltip_scan=Mock(return_value=((0,10,274,83),blurred,[title],None))
    reader.region=Mock(return_value=correct)
    assert reader.confirmed_waystone(frame,(31,195),1,{})
    reader.region.return_value=blurred
    assert not reader.confirmed_waystone(frame,(31,195),1,{})
    reader.region.return_value=[title,row(bad)]
    assert not reader.confirmed_waystone(frame,(31,195),1,{})
    reader.region.return_value=correct
    reader._tooltip_scan.return_value=((0,10,274,83),[title,row(bad)],[title],None)
    assert not reader.confirmed_waystone(frame,(31,195),1,{})
    reader._tooltip_scan.return_value=((0,10,274,83),correct,[title],None)
    reader.region.side_effect=[correct,[title,row(bad)]]
    assert not reader.confirmed_waystone(frame,(31,195),1,{})
    reader._tooltip_scan.return_value=((0,10,274,83),blurred,[title],None)
    reader.region.side_effect=lambda f,b,scale:correct if scale==3. else blurred
    assert not reader.confirmed_waystone(frame,(31,195),1,{})
    reader.close()


@pytest.mark.parametrize("bad",["non_personal_stash","inventory_only","chat_open","unknown_panel","personal"])
def test_first_contradictory_observation_cannot_turn_into_a_stock_offer(tmp_path,monkeypatch,bad):
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime import vision_session
    from unittest.mock import Mock
    run=ScoreRun(tmp_path)
    try:
        frame=np.full((576,960,3),50,np.uint8)
        ref=Mock(tier=1)
        ref.matches.return_value=True
        run._stock_reference=ref
        run.book.private_hub="Hideout:1"
        run.book.need_supply=True
        monkeypatch.setattr(vision_session,"_score_frame_safety",lambda *a,**kw:"")
        monkeypatch.setattr(run.reader,"read",lambda *a,**kw:Scene("stash",signals=(bad,)))
        monkeypatch.setattr(run.reader,"covered_stash",lambda *a:Scene("stash",signals=("covered",)))
        observed=run.observe_choices(frame,"hideout","Hideout:1",(31,195),False,8.,frame)
        ref.readback.assert_not_called()
        assert run._stock_reference is None
        assert run._stock_checks["prior_hover"] is True
        assert run._stock_checks["same_point"] is False
        assert not run._stock_checks["confirmed"]
        assert observed is None or not any(a.kind=="transfer" for a in guided_options(observed,()))
    finally:
        run.close()


def test_occluded_stock_proof_never_grants_other_slots_or_arbitrary_clicks():
    from play_runtime import vision_score_scene as sc
    from dataclasses import replace
    import hashlib
    frame=np.zeros((576,960,3),np.uint8)
    point=(31,195)
    header=(804,38)
    receipt=sc.VerifiedStock(point,hashlib.sha256(frame.tobytes()).digest())
    seen=Scene("stash",(Target("stone",point),Target("unread",header)),frame=frame,
               signals=("personal","stock","bag_unmarked","verified_tooltip"),cursor=point,
               header_point=header,transfer_points=(point,),verified_stock=receipt)
    choices=guided_options(seen,{})
    assert [o.kind for o in choices].count("transfer")==1
    assert not any(o.kind=="click" for o in choices)
    for changed in (replace(seen,cursor=(32,195)),replace(seen,transfer_points=((714,194),)),
                    replace(seen,signals=seen.signals+("chat_open",)),
                    replace(seen,signals=seen.signals+("non_personal_stash",)),
                    replace(seen,targets=seen.targets+(Target("stone",(56,195)),)),
                    replace(seen,frame=frame+1)):
        assert guided_options(changed,{})==[Option("wait")]


def test_storage_conflict_proof_records_geometry_not_chat_pixels_or_ocr():
    from play_runtime.vision_score_scene import storage_diagnosis
    f=np.zeros((576,960,3),np.uint8)
    f[29:42,288:301]=(10,10,180)
    f[29:42,935:948]=(10,10,180)
    f[402:404,14:304]=85
    s=storage_diagnosis(f)
    assert s["left_x"] and s["right_x"] and s["edge_inside"]
    assert 401 in s["rows"] and s["chat_edge"]
    f[440:443,14:348]=85
    t=storage_diagnosis(f)
    assert not t["edge_inside"] and 439 in t["rows"]
    assert all(type(v) in (bool,int) or type(v) is list and len(v)<=12 and
               all(type(n) is int for n in v) for v in t.values())


@pytest.mark.parametrize("pitch",[23,26,27])
def test_periodic_storage_edges_stop_at_sidebar_and_never_cover_chat(pitch):
    from play_runtime.vision_score_scene import stash_border_only
    frame=np.zeros((576,960,3),np.uint8)
    frame[50:465,318:435]=(20,86,45)
    for i in range(5):
        y=286+i*pitch
        frame[y,16:309]=95
    frame[286,309:316]=50
    assert stash_border_only(frame,(295,35))
    for y in (286,319,424):
        with_chat=frame.copy()
        with_chat[y,16:348]=130
        assert not stash_border_only(with_chat,(295,35))
    dim=frame.copy()
    dim[420:443,16:348]=13
    assert not stash_border_only(dim,(295,35))
    irregular=frame.copy()
    irregular[286+pitch:286+4*pitch,:,:]=0
    assert not stash_border_only(irregular,(295,35))


def test_recorded_grid_intervals_are_distinct_from_an_added_chat_border():
    from play_runtime.vision_score_scene import storage_diagnosis
    f=np.zeros((576,960,3),np.uint8)
    f[29:42,289:302]=(10,10,185)
    f[50:465,318:435]=(20,90,35)
    for y in (286,312,338,364,393):
        f[y,16:309]=91
    f[286,309:316]=48
    check=storage_diagnosis(f)
    assert check["rows"]==[285,286,311,312,337,338,363,364,392,393]
    assert check["periodic"] and check["edge_inside"] and not check["personal"]
    f[363,16:348]=85
    assert not storage_diagnosis(f)["edge_inside"]


def test_ambiguous_sidebar_texture_and_dim_chat_remain_blocked():
    from play_runtime.vision_score_scene import stash_border_only
    frame=np.zeros((576,960,3),np.uint8)
    frame[50:465,318:435]=(22,110,35)
    for y in (286,312,338,364,393):
        frame[y,16:309]=95
    frame[286,309:316]=50
    frame[393,318:348:2]+=10
    frame[393,309]=18
    assert not stash_border_only(frame,(295,35))
    frame[393,309:348]=frame[392,309:348]+10
    assert not stash_border_only(frame,(295,35))


def test_independent_panel_bands_have_a_real_seam_and_never_hide_an_input_line():
    from play_runtime.vision_score_scene import stash_border_only
    f=np.zeros((576,960,3),np.uint8)
    f[50:465,318:435]=(24,91,36)
    for y in (286,312,338,364,393):
        f[y,16:309]=95
    f[286,309:316]=50
    f[393:406,318:435]+=9
    f[394:406,16:309]=10
    assert stash_border_only(f,(295,35))
    for y in (285,392,393,405,418,432):
        crossing=f.copy()
        crossing[y:y+2,16:348]=99
        assert not stash_border_only(crossing,(295,35))
    dim=f.copy()
    dim[402:430,16:348]=dim[402:430,16:348]+8
    assert not stash_border_only(dim,(295,35))
    for strength in (1,5,9,80):
        bridge=f.copy()
        bridge[393:406,309:318]=strength
        assert not stash_border_only(bridge,(295,35))
    for y,end in ((394,405),(393,405),(395,404)):
        offset=f.copy()
        offset[y:end,309:318]=1
        assert not stash_border_only(offset,(295,35))
    separated=f.copy()
    separated[393:406,345:360]=(24,91,36)
    assert not stash_border_only(separated,(295,35))
    no_panel=f.copy()
    no_panel[50:465,348:435]=45
    no_panel[393:406,348:435]=54
    assert not stash_border_only(no_panel,(295,35))


def test_storage_border_is_bound_to_the_visible_divider_not_close_hover():
    from play_runtime.vision_score_scene import stash_panel_width,stash_border_only
    f=np.zeros((576,960,3),np.uint8)
    f[90:399,304:306]=(78,91,98)
    f[90:399,312:315]=90
    f[50:465,318:435]=(20,79,47)
    f[340,16:302]=89
    widths={stash_panel_width(f,(x,35)) for x in (293,294,295)}
    assert widths=={304}
    assert all(stash_border_only(f,(x,35)) for x in (293,294,295))
    invisible=f.copy()
    invisible[100:230,300:317]=0
    assert stash_panel_width(invisible,(295,35)) is None
    inconsistent=f.copy()
    inconsistent[150:230,304:306]=0
    assert stash_panel_width(inconsistent,(295,35)) is None
    f[425:441,16:348]=140
    assert not any(stash_border_only(f,(x,35)) for x in (293,294,295))


def test_ui_interaction_consumes_fresh_post_preflight_evidence_for_every_send():
    from play_runtime.vision_session import _command_observation,_guided_recheck
    from unittest.mock import Mock
    a=Option("click",point=(294,35),label="close",duration=.58)
    img=np.zeros((576,960,3),np.uint8)
    img[29:42,288:301]=(10,10,181)
    prior=Scene("stash",(Target("close",a.point),),signals=("non_personal_stash",),frame=img)
    latest=Scene("stash",prior.targets,signals=prior.signals,frame=img.copy())
    view=Mock(return_value=latest)
    assert _command_observation("click",a,prior,view) is latest
    assert view.call_count==1
    view.return_value=Scene("stash",(),signals=prior.signals,frame=img.copy())
    changed=_command_observation("mouse_curve",a,prior,view)
    assert not _guided_recheck(a,"stash",changed,(),1.,1.1)
    view.return_value=None
    assert _command_observation("click",a,prior,view) is None
    assert not _guided_recheck(a,"stash",latest,(),1.,1.36)


def test_panel_header_recheck_does_not_rescan_bag_and_still_checks_title(monkeypatch):
    from play_runtime import vision_score_scene as sc
    reader=sc.Reader()
    frame=np.zeros((576,960,3),np.uint8)
    frame[29:42,288:301]=(25,35,188)
    frame[29:42,934:947]=(25,35,188)
    reader.bind(frame,frame,1.)
    title=["보관함"]
    monkeypatch.setattr(reader,"region",lambda f,b,s:[dict(text="소지품창" if b[0]>700 else title[0])])
    monkeypatch.setattr(sc,"stamped_cells",lambda *args:pytest.fail("unrelated item scan"))
    monkeypatch.setattr(sc,"_stash_close",lambda f:(294,35))
    check=reader.stash(frame,None,header_only=True)
    assert check.targets==(Target("close",(294,35)),) and "personal" in check.signals
    from play_runtime import vision_waystone_supply as supply
    monkeypatch.setattr(supply,"visible_tier_tabs",lambda f:(((115,99),3),))
    checked=reader.stash(frame,None,header_only=True)
    assert Target("tab",(115,99)) in checked.targets and not checked.transfer_points
    title[0]="길드 보관함"
    other=reader.stash(frame,None,header_only=True)
    assert all(t.name!="tab" for t in other.targets)
    assert "personal" not in other.signals and all(t.name=="close" for t in other.targets)
    frame[29:42,934:947]=0
    assert reader.stash(frame,None,header_only=True) is None
    reader.close()


@pytest.mark.parametrize("name",["희귀 경로석 (1등급)","경로석 (1등급","경로석 (1등글)"])
def test_other_scales_remain_independent_when_first_title_is_incomplete_or_modified(name):
    from play_runtime.vision_score_scene import Reader
    from unittest.mock import Mock
    reader=Reader()
    frame=np.zeros((576,960,3),np.uint8)
    reader.bind(frame,np.zeros((1351,2560,3),np.uint8),1.)
    title=dict(text=name,x=105,y=3,w=60,h=11)
    level=dict(text="몬스터 레벨: 65",x=102,y=23,w=76,h=10)
    correct=[dict(title,text="경로석 (1등급)"),level]
    reader._tooltip_scan=Mock(return_value=((0,10,274,83),[title,level],[title],None))
    reader.region=Mock(return_value=correct)
    assert reader.confirmed_waystone(frame,(31,195),1,{})
    reader._tooltip_scan.return_value=((0,10,274,83),[title,dict(level,text="몬스터 레벨: 69")],[title],None)
    assert not reader.confirmed_waystone(frame,(31,195),1,{})
    reader._tooltip_scan.return_value=((0,10,274,83),[dict(title,text="경로석 (2등급)")],[title],None)
    assert not reader.confirmed_waystone(frame,(31,195),1,{})
    reader.close()


def test_ambiguous_wide_tooltip_does_not_count_partial_crops():
    from play_runtime.vision_score_scene import Reader
    from unittest.mock import Mock
    reader=Reader()
    frame=np.zeros((576,960,3),np.uint8)
    reader.bind(frame,np.zeros((1351,2560,3),np.uint8),1.)
    title=dict(text="경로석 (1등급)",x=148,y=2,w=52,h=9)
    unclear=[title,dict(text="몬스터 레벨%5")]
    good=[title,dict(text="몬스터 레벨: 65")]
    reader._tooltip_scan=Mock(return_value=((0,10,274,83),unclear,[title],None))
    reader.region=lambda f,b,s:good if b==(122,10,226,83) and s in (3.5,4.5) else unclear
    assert not reader.confirmed_waystone(frame,(31,195),1,{})
    reader.region=lambda f,b,s:good if b==(0,10,274,83) and s in (3.5,4.5) else unclear
    assert reader.confirmed_waystone(frame,(31,195),1,{})
    reader.region=lambda f,b,s:good if s==3.5 else unclear
    assert not reader.confirmed_waystone(frame,(31,195),1,{})
    reader.close()


def test_tooltip_ocr_compares_distinct_rendered_widths_on_large_clients():
    from play_runtime.vision_score_scene import Reader
    from unittest.mock import Mock
    reader=Reader()
    frame=np.zeros((576,960,3),np.uint8)
    raw=np.zeros((1351,2560,3),np.uint8)
    reader.bind(frame,raw,1.)
    title=dict(text="경로석 (1등급)",x=148,y=2,w=52,h=9)
    blurry=[title,dict(text="흐림",x=140,y=21,w=65,h=14)]
    good=[title,dict(text="몬스터 레벨: 65",x=140,y=21,w=65,h=14)]
    reader._tooltip_scan=Mock(return_value=((0,10,274,83),blurry,[title],None))
    widths=[]
    def read(patch,scale):
        width=round(patch.shape[1]*scale)
        widths.append(width)
        return good if any(abs(width-274*s)<3 for s in (4.,5.)) else blurry
    reader.read_text=read
    assert reader.confirmed_waystone(frame,(31,195),1,{})
    assert len(widths)==len(set(widths))
    reader.close()


def test_dispatch_requires_matching_action_and_scene():
    from play_runtime.vision_score_scene import guided_action_present
    goal = Option("click", point=(490,290), label="device")
    assert guided_action_present(goal, "hideout", Scene("hideout", (Target("device", goal.point),), inventory_closed=True), {})
    assert not guided_action_present(goal, "hideout", Scene("hideout"), {})
    assert not guided_action_present(goal, "hideout", Scene("stash", (Target("close", goal.point),)), {})


@pytest.mark.parametrize("title", ["", "패시브 스킬", "알 수 없는 창", "세계"])
def test_world_log_does_not_authorize_a_panel_without_current_evidence(monkeypatch, title):
    from play_runtime import vision_atlas_mapping as mapping, demo_recording as demo, vision_score_scene as scene
    reader = scene.Reader()
    reader.log_atlas_open = True
    image = np.zeros((576, 960, 3), np.uint8)
    monkeypatch.setattr(demo, "physical_esc_triggered", lambda: False)
    monkeypatch.setattr(demo, "_pause_menu_info", lambda *a: (False, None))
    monkeypatch.setattr(mapping, "_detect_atlas_top_chrome", lambda *a: True)
    monkeypatch.setattr(reader, "read_text", lambda *a, **kw: [{"text": title}])
    monkeypatch.setattr(reader, "_covered_atlas_tree", lambda *a, **kw: None)
    monkeypatch.setattr(scene, "build_atlas_observation_from_frame", lambda *a, **kw: None)
    monkeypatch.setattr(reader, "atlas", lambda *a: Scene("atlas", (Target("node", (360, 230)),)))
    try:
        current = reader.read(image, "hideout", "", None, False, False, private_hub=True)
        assert any(x.label == "node" for x in guided_options(current, {})) == (title == "세계")
    finally:
        reader.close()


@pytest.mark.parametrize("screen", ["field", "hideout", "town"])
def test_full_panel_overrides_world_and_invalidates_held_action(monkeypatch, screen):
    from play_runtime.vision_score_scene import guided_action_present
    import ui_header_detector
    frame = np.zeros((576, 960, 3), np.uint8)
    panels = set()
    monkeypatch.setattr(ui_header_detector, "detect_ui_headers", lambda *a: SimpleNamespace(visible_panels=panels))
    view = Scene(screen, (Target("ring", (390, 215)),), inventory_closed=True,
                 bars=((411, 235, 30),), frame=frame)
    bound = {"move_up": "w", "mouse_right": "Ice_Shot"}
    previous = guided_options(view, bound)
    assert any(item.kind == "play" for item in previous)
    panels.add("passive")
    assert guided_options(view, bound) == [Option("wait")]
    assert all(not guided_action_present(a, screen, view, bound) for a in previous if a.kind != "wait")
    panels.clear()
    frame[8:27, 403:558] = (75, 170, 210)
    frame[10:23, 591:612] = (15, 10, 220)
    assert guided_options(view, bound) == [Option("wait")]
    frame[:] = 0
    assert guided_options(view, bound) == previous


def test_pending_movement_is_revoked_on_instance_change(tmp_path):
    from play_runtime.vision_score_run import ScoreRun
    run = ScoreRun(tmp_path)
    try:
        image = np.zeros((576,960,3), np.uint8)
        first = run.offer(image, captured=4., zone="Map_A:1", kind="combat",
                          bound={"move_up":"w"}, scene=Scene("field", inventory_closed=True))
        run.ack(first, True, 4.1)
        assert run.offer(image, captured=4.05, zone="Map_A:2", kind="combat", bound={"move_up":"w"}) is None
        assert run.pending is None
    finally:
        run.close()


@pytest.mark.parametrize("signal", ["chat_open", "esc_pause", "pause_dismiss", "unknown_panel"])
def test_unverified_screens_do_not_issue_inputs(signal):
    scene = Scene("hideout", (Target("close", (480, 120)),), signals=(signal,), inventory_closed=True)
    assert guided_options(scene, {"move_up": "w"}) == [Option("wait")]


def test_obscured_panel_can_only_hover_the_verified_header(monkeypatch):
    from play_runtime import vision_score_scene as s
    from play_runtime.vision_session import _guided_command_matches
    frame=np.zeros((576,960,3),np.uint8)
    frame[150:381,304:306]=180
    reader=s.Reader()
    title=[dict(text="소지품창",x=22,y=8,w=45,h=14)]
    search=[dict(text="아이템 강조하기 키워드를 입력하십시오.",x=105,y=15,w=124,h=11)]
    monkeypatch.setattr(s,"_close_button",lambda *args,**kw:(941,35))
    monkeypatch.setattr(s,"_stash_border",lambda *args:True)
    monkeypatch.setattr(reader,"region",lambda image,b,k:title if b[0]>700 else search)
    observed=reader.covered_stash(frame)
    from dataclasses import replace
    v=replace(observed,signals=("covered","chat_open"),frame=frame)
    offered=s.guided_options(v,{})
    assert len(offered)==2 and offered[0]==Option("wait")
    hover=offered[1]
    assert hover.kind=="hover" and hover.point==(798,36)
    assert s.is_safe_grid_point(*hover.point)
    assert not _guided_command_matches(hover,"click",dict(x=798,y=36,button="left"),(0,0,960,576),{},[])
    assert s.guided_options(replace(v,signals=v.signals+("unknown_panel",)),{})==[Option("wait")]
    assert s.guided_options(replace(v,header_point=None),{})==[Option("wait")]
    assert s.guided_options(replace(v,header_point=(720,130)),{})==[Option("wait")]
    search[0]["text"]="채팅 입력창"
    assert reader.covered_stash(frame) is None
    reader.close()


def test_ambiguous_confirmation_freezes_input_even_with_lost_button_border():
    image = np.zeros((576, 960, 3), np.uint8)
    image[258:260, 370:590] = 90
    for x in (381, 513):
        image[290:292, x:x+66] = 120
        image[307:309, x:x+66] = 120
    scene = Scene("hideout", (Target("close", (530, 300)),), frame=image, inventory_closed=True)
    assert guided_options(scene, {"move_up": "w"}) == [Option("wait")]


@pytest.mark.parametrize("screen", ["hideout", "field", "stash", "atlas", "vendor", "atlas_tree"])
def test_protected_area_never_becomes_world_click_when_panel_is_missed(screen):
    for point in ((698, 147), (752, 200), (931, 277), (646, 174), (855, 322), (752, 455)):
        scene = Scene(screen, tuple(Target(name, point) for name in
                                     ("close", "loot", "ring", "node", "stone", "buy_t1", "atlas_allocate")),
                      inventory_closed=True)
        assert not any(c.point == point for c in guided_options(scene, {}))


def test_hub_does_not_authorize_a_transfer_without_current_source_and_destination():
    for screen in ("stash", "atlas"):
        scene = Scene(screen, (Target("stone", (174, 221)),))
        assert not any(c.kind == "transfer" for c in guided_options(scene, {}))


def test_choice_disappearing_after_mouse_move_prevents_click():
    from play_runtime.vision_session import _score_ui
    target = Target("device", (483, 211))
    action = Option("click", point=target.point, label=target.name)
    frames = iter((Scene("hideout", (target,), inventory_closed=True), Scene("stash")))
    sent = []
    offer = SimpleNamespace(action=action, screen="hideout")
    result = _score_ui(offer, {"client": (24, 29, 1920, 1080)}, lambda: next(frames),
                       lambda cmd, args: sent.append(cmd) or {"ok": True})
    assert not result and sent == ["mouse_curve"]


def test_valid_action_rechecks_current_screen_and_clicks_exact_target():
    from play_runtime.vision_session import _score_ui
    target = Target("device", (483, 211))
    action = Option("click", point=target.point, label=target.name)
    scene = Scene("hideout", (target,), inventory_closed=True)
    samples = []
    sent = []
    ok = _score_ui(SimpleNamespace(action=action, screen="hideout"), {"client": (24, 29, 1920, 1080)},
                   lambda: samples.append(1) or scene, lambda cmd, args: sent.append((cmd, args)) or {"ok": True})
    assert ok and len(samples) == 2
    assert [op for op, _ in sent] == ["mouse_curve", "click"]
    assert (sent[-1][1]["x"], sent[-1][1]["y"]) == (990, 425)
    assert "ctrl" not in sent[-1][1]


def test_command_is_bound_to_selected_point_button_and_operation():
    from play_runtime.vision_session import _guided_command_matches
    goal = Option("click", point=(490, 290), label="device")
    params = dict(x=980, y=580, button="left", aimed=True, holdMs=40)
    client = (0, 0, 1920, 1152)
    assert _guided_command_matches(goal, "click", params, client, {})
    for changes in (dict(ctrl=True), dict(x=1400), dict(button="right")):
        assert not _guided_command_matches(goal, "click", dict(params, **changes), client, {})
    assert not _guided_command_matches(goal, "market_text", {}, client, {})
    assert not _guided_command_matches(goal, "game_panel", {}, client, {})
    assert not _guided_command_matches(Option("wait"), "click", params, client, {})
    assert not _guided_command_matches(Option("hover", point=goal.point, label="unread"), "click", params, client, {})


def test_selected_move_cannot_press_other_keys_or_hold_attack():
    from play_runtime.vision_session import _guided_command_matches
    client = (0, 0, 1920, 1152)
    move = Option("play", ("move_up",))
    assert _guided_command_matches(move, "vision_hold", dict(direction="up", attack=""), client, {87: "move_up"})
    assert not _guided_command_matches(move, "vision_hold", dict(direction="up", attack="right"), client, {87: "move_up"})
    assert not _guided_command_matches(move, "press_key", dict(keys="i"), client, {87: "move_up"})
    for action in (move, Option("play", ("flask",)), Option("play", ("skill_2",))):
        assert not _guided_command_matches(action, "mouse_curve", dict(x=960, y=400), client, {})


def test_stale_hover_and_unavailable_aim_are_never_executed():
    from play_runtime.vision_session import _guided_recheck
    aim = Option("play", ("mouse_right",), (500, 240), duration=.58)
    action = Option("hover", point=(680, 330), label="unread")
    scene = Scene("atlas", (Target("unread", action.point),))
    assert not _guided_recheck(action, "atlas", scene, {}, 20., 20.6)
    assert _guided_recheck(action, "atlas", scene, {}, 20., 20.01)
    assert not _guided_recheck(aim, "field", Scene("field", inventory_closed=True), {"mouse_right": "Ice_Shot"}, 1., 1.01)
    assert not _guided_recheck(aim, "field", None, {}, 1., 1.01)


def test_right_hold_has_the_same_aim_as_the_selected_attack():
    from play_runtime.vision_session import _guided_command_matches
    choice = Option("play", ("mouse_right",), (480, 261))
    client = (12, 42, 1920, 1152)
    params = {"attack": "right", "direction": "", "aimX": 972, "aimY": 564}
    assert _guided_command_matches(choice, "vision_hold", params, client, {2: "mouse_right"})
    assert not _guided_command_matches(choice, "vision_hold", dict(params, aimX=822), client, {2: "mouse_right"})
    assert not _guided_command_matches(choice, "vision_hold", {"attack": "right", "direction": ""}, client, {})


def test_an_approved_combo_requires_all_keys_once_and_in_order():
    from play_runtime.vision_session import _guided_command_matches, _sent_command_labels
    rect = (0, 0, 960, 576)
    keys = {87: "move_up", 68: "move_right", 81: "skill_4"}
    move = Option("play", ("move_up", "move_right"))
    up = dict(direction="up", attack="")
    assert not _guided_command_matches(move, "vision_hold", up, rect, keys)
    combo = Option("play", ("move_up", "skill_4"), point=(455, 236))
    assert not _guided_command_matches(combo, "vision_hold", up, rect, keys)
    assert not _guided_command_matches(combo, "press_key", {"keys":"Q"}, rect, keys)
    press = {"keys": "Q", "aimX": 455, "aimY": 236}
    assert _guided_command_matches(combo, "press_key", press, rect, keys)
    assert not _guided_command_matches(combo, "press_key", dict(press, aimX=720), rect, keys)
    previous = _sent_command_labels("press_key", press, combo, keys)
    assert previous == ["skill_4"]
    assert not _guided_command_matches(combo, "press_key", {"keys":"Q"}, rect, keys, previous)
    assert _guided_command_matches(combo, "vision_hold", up, rect, keys, previous)
    assert not _guided_command_matches(combo, "vision_hold", up, rect, keys, ["move_up"])


def test_dispatch_propagates_frame_time_and_always_allows_release(monkeypatch):
    import threading
    from play_runtime import vision_session as session
    monkeypatch.setattr(session, "_hands_off", lambda **kwargs: None)
    received = []
    worker = lambda command, payload: received.append((command, payload)) or {"ok": True}
    request = dict(x=412, y=240, duration=55)
    session._dispatch(worker, threading.Event(), "mouse_curve", request, observed_at=345.1234, observed_client=(10, 60, 1920, 1080))
    assert received[-1][1]["observedMs"] == 345123
    assert received[-1][1]["observedClient"] == [10, 60, 1920, 1080]
    assert "observedMs" not in request
    session._dispatch(worker, threading.Event(), "vision_release", dict(owner="a"*32, seq=7), observed_at=0)
    assert "observedMs" not in received[-1][1]


def test_bag_tooltip_does_not_create_ghost_items_or_erase_observed_mismatches(monkeypatch):
    from play_runtime.vision_score_scene import Reader,Target
    reader=Reader()
    reader.desired_tier=3
    plain=np.full((576,960,3),80,np.uint8)
    a,b,ghost=(688,335),(714,363),(739,360)
    cells=(a,b)
    covered=plain.copy()
    covered[310:349,650:790]=10
    covered[355:374,707:725,1]+=12
    monkeypatch.setattr(reader,"_tooltip_box",lambda frame,pt:(550,165,824,235) if frame is covered else None)
    monkeypatch.setattr(reader,"item_tier",lambda frame,pt:7 if frame is covered else 0)
    try:
        assert len(reader._bag_candidates(plain,cells,None,cells))==2
        extra=(*cells,ghost)
        assert reader._bag_candidates(covered,extra,b,extra)==[Target("unread",a)]
        assert reader._bag_candidates(plain,cells,None,cells)==[Target("unread",a)]
        changed=plain.copy()
        changed[358:365,709:714]=210
        assert len(reader._bag_candidates(changed,cells,None,cells))==2
        assert len(reader._bag_candidates(plain,extra,None,extra))==3
    finally:
        reader.close()


def test_bag_hover_is_not_a_transfer_permit_and_no_equipment_can_be_a_stone():
    from dataclasses import replace
    bag = (691, 330)
    glove = (741, 216)
    scene = Scene("atlas", (Target("unread", bag),), signals=("atlas", "selected", "slot_empty"))
    assert Option("hover", point=bag, label="unread") in guided_options(scene, ())
    verified = replace(scene, targets=(Target("stone", bag), Target("stone", glove)),
                       transfer_points=(bag, glove))
    assert [c.point for c in guided_options(verified, ()) if c.kind == "transfer"] == [bag]
    for signals in ((), ("atlas", "selected", "occupied")):
        assert not any(c.kind == "transfer" for c in guided_options(replace(verified, signals=signals), ()))


@pytest.mark.parametrize("top",[251,266,294])
def test_socket_alignment_needs_four_empty_cells_and_ignores_tablet_art(top):
    from play_runtime import vision_atlas_mapping as mapping
    img=np.full((576,960,3),38,np.uint8)
    for y in (top,top+28):
        for x in (383,408):
            img[y:y+26,x:x+24]=5
            img[y+4:y+22,x+7:x+16]=7
    img[top+65:top+86,385:432]=205
    assert mapping._empty_grid_y(img,.399,.465,.52,.638)==pytest.approx((top+13)/576,abs=.003)
    blocked=img.copy()
    blocked[top+3:top+23,386:402]=(59,95,200)
    assert mapping._empty_grid_y(blocked,.399,.465,.52,.638) is None
    img[top:top+54,383:432]=0
    assert mapping._empty_grid_y(img,.399,.465,.52,.638) is None


def test_disabled_unidentified_socket_cannot_claim_a_delivery(monkeypatch):
    from play_runtime import vision_score_scene as sc
    from play_runtime.vision_atlas_mapping import AtlasObservation
    frame=np.full((576,960,3),45,np.uint8)
    reader=sc.Reader()
    reader.bind(frame,frame,2.)
    monkeypatch.setattr(reader,"region",lambda *a:[])
    obs=AtlasObservation(zone_kind="hideout",atlas_ui_open=True,atlas_node_selected=True,
                         inventory_open=True,waystone_inserted=True,activate_button_enabled=False,
                         waystone_slot_point=(.42,.55))
    try:
        view=reader.atlas(frame,obs,None)
        assert "occupied" not in view.signals and "slot_empty" not in view.signals
        assert all(t.name not in ("stone","activate")for t in view.targets)
    finally:
        reader.close()


def test_name_ocr_reuse_requires_all_pixels_and_read_scale(monkeypatch):
    from play_runtime.vision_score_scene import Reader
    reader=Reader()
    calls=[]
    def probe(image,scale):
        calls.append(scale)
        return [{"text":"길드 보관함" if image[0,0,0] else "보관함"}]
    monkeypatch.setattr(reader,"read_text",probe)
    image=np.zeros((30,120,3),np.uint8)
    try:
        reader.caption_text(image,2.)[0]["text"]="changed"
        assert reader.caption_text(image.copy(),2.)[0]["text"]=="보관함"
        reader.caption_text(image,1.)
        image[0,0,0]=1
        assert reader.caption_text(image,2.)[0]["text"]=="길드 보관함"
        assert calls==[2.,1.,2.]
    finally:
        reader.close()


def test_tier_tabs_need_a_verified_stock_count_and_a_visible_label(monkeypatch):
    from play_runtime import vision_waystone_supply as supply
    a=np.full((1351,2560,3),16,np.uint8)
    monkeypatch.setattr(supply,"stash_tier_counts",lambda raw:{1:0,2:1,3:0,4:2})
    assert not supply.visible_tier_tabs(a)
    for tier in (2,3):
        x,y=supply._tier_slot_point(tier)
        cx,cy=round(x*2560/960),round(y*1351/576)
        for k in range(tier):
            a[cy-7:cy+7,cx+k*5-3:cx+k*5-1]=205
    found=supply.visible_tier_tabs(a)
    assert len(found)==1 and found[0][1]==2
    monkeypatch.setattr(supply,"stash_tier_counts",lambda raw:None)
    assert not supply.visible_tier_tabs(a)


def test_stash_withdrawal_requires_personal_stock_and_current_item(monkeypatch):
    from dataclasses import replace
    from play_runtime import vision_score_scene as scene_module
    point = (188, 205)
    scene = Scene("stash", (Target("stone", point),), signals=("personal", "stock"), transfer_points=(point,))
    assert not any(c.kind == "transfer" for c in guided_options(scene, ()))
    scene = replace(scene, frame=np.zeros((576,960,3),np.uint8))
    assert not any(c.kind == "transfer" for c in guided_options(scene, ()))
    monkeypatch.setattr(scene_module,"personal_stash_visible",lambda frame:True)
    assert any(c.kind == "transfer" for c in guided_options(scene, ()))
    for changed in (replace(scene, signals=("non_personal_stash",)), replace(scene, transfer_points=()),
                    replace(scene,signals=("personal","stock","non_personal_stash"))):
        assert not any(c.kind == "transfer" for c in guided_options(changed, ()))


def test_stash_click_requires_two_positioned_stable_views_after_pointer_motion():
    from dataclasses import replace
    from play_runtime.vision_session import _score_ui
    p = (330, 220)
    frame = np.random.default_rng(1).integers(0,70,(576,960,3),np.uint8)
    stable = Scene("hideout",(Target("stash",p),),frame=frame,cursor=p,inventory_closed=True)
    first = replace(stable,cursor=(30,30))
    goal = Option("click", point=p, label="stash")
    offer = SimpleNamespace(action=goal,screen="hideout")
    def run(second,third):
        events=[]
        views=iter((first,second,third))
        ok=_score_ui(offer,{"client":(0,0,960,576)},lambda:next(views),
                     lambda op,args:events.append(op) or {"ok":True})
        return ok,events
    assert run(stable,stable)==(True,["mouse_curve","click"])
    for stale in (first,replace(stable,cursor=None),replace(stable,frame=None),replace(stable,targets=()),
                  replace(stable,frame=np.roll(frame,8,axis=1)),replace(stable,screen="stash")):
        assert run(stable,stale)==(False,["mouse_curve"])


def test_world_and_inventory_are_not_a_stash_when_only_an_unrelated_red_patch_is_present(monkeypatch):
    import ui_header_detector
    from play_runtime import vision_score_scene as s,vision_atlas_mapping as m
    f=np.zeros((576,960,3),np.uint8)
    monkeypatch.setattr(s,"_stash_close",lambda frame:(334,43))
    monkeypatch.setattr(s,"_close_button",lambda *a,**kw:(942,35))
    monkeypatch.setattr(s,"_is_inventory_panel_open",lambda frame:True)
    monkeypatch.setattr(s,"stash_border_only",lambda *a:False)
    monkeypatch.setattr(m,"_detect_atlas_top_chrome",lambda *a:True)
    ui=SimpleNamespace(visible_panels={"world"},scores={"world":.9})
    monkeypatch.setattr(ui_header_detector,"detect_ui_headers",lambda f:ui)
    assert not s.paired_storage_panels(f)
    ui.visible_panels={"world","inventory"}
    assert not s.paired_storage_panels(f)
    for names in (set(),{"inventory"},{"stash"},{"world","stash"}):
        ui.visible_panels=names
        assert s.paired_storage_panels(f)
    ui.visible_panels={"world"}
    monkeypatch.setattr(s,"stash_border_only",lambda *a:True)
    assert s.paired_storage_panels(f)
    assert not s.personal_stash_visible(f)


def test_wrong_ownership_cannot_be_relabelled_as_a_generic_world_click(monkeypatch):
    from play_runtime import vision_score_scene as module
    before=np.zeros((576,960,3),np.uint8)
    after=before.copy()
    after[0,0]=1
    monkeypatch.setattr(module,"paired_storage_panels",lambda f:bool(f[0,0,0]))
    monkeypatch.setattr(module,"personal_stash_visible",lambda f:False)
    for label in ("","stash","device"):
        assert module.verified_panel_score(Option("click",point=(185,166),label=label),before,after,2.)
    assert not module.verified_panel_score(Option("click",point=(185,166),label="device"),before,before,2.)


def test_storage_action_cannot_earn_credit_from_transfer_keystroke_alone(monkeypatch):
    from play_runtime import vision_score_scene as module
    image=np.zeros((576,960,3),np.uint8)
    for name in ("", "stone"):
        action=Option("transfer",point=(668,338),label=name)
        assert module.verified_panel_score(action,image,image,2.)
    monkeypatch.setattr(module,"paired_storage_panels",lambda f:True)
    monkeypatch.setattr(module,"personal_stash_visible",lambda f:True)
    assert module.verified_panel_score(action,image,image,1.)
    assert not module.verified_panel_score(action,image,image,1.,supply_verified=True)
    monkeypatch.setattr(module,"personal_stash_visible",lambda f:False)
    assert module.verified_panel_score(action,image,image,1.,supply_verified=True)


@pytest.mark.parametrize("visible,score,should_train",[(False,2.,False),(True,-.1,False),(True,1.5,True)])
def test_visual_reward_cannot_train_on_wrong_stash_or_wrong_sign(tmp_path,monkeypatch,visible,score,should_train):
    from play_runtime import vision_score_scene as module
    from play_runtime.vision_score_run import ScoreRun
    from unittest.mock import Mock
    run = ScoreRun(tmp_path)
    try:
        frame = np.zeros((576,960,3),np.uint8)
        hub = "HideoutShrine:1"
        run.reward_net = SimpleNamespace(predict=lambda *a:(score,.1,np.zeros(64,np.float32)))
        monkeypatch.setattr(run,"_maybe_hot_reload_reward_net",lambda:None)
        monkeypatch.setattr(run,"_queue_audit",Mock())
        monkeypatch.setattr(run.policy,"update",Mock())
        monkeypatch.setattr(run.policy,"choose",lambda state,acts:len(acts)-1)
        before=Scene("hideout",(Target("stash",(386,200)),),inventory_closed=True)
        pick=run.offer(frame,zone=hub,kind="hideout",scene=before,captured=10.,bound={})
        assert pick.action.label=="stash"
        run.ack(pick,True,10.01)
        after=frame.copy()
        after[0,0]=1
        monkeypatch.setattr(module,"personal_stash_visible",lambda im:visible and bool(im[0,0,0]))
        run.offer(after,zone=hub,kind="hideout",scene=Scene("stash",signals=("personal",),frame=after),captured=11.,bound={})
        assert run.policy.update.called == should_train
        assert run.last_rewards["reward_net"]==(score if should_train else 0.)
    finally:
        run.close()


@pytest.mark.parametrize("cancel",["","interrupt","recover","unverified","timeout","zone","death","changed"])
def test_late_panel_evidence_is_for_scoring_only_and_never_reissues_input(tmp_path,monkeypatch,cancel):
    from play_runtime import vision_score_scene as module
    from play_runtime.vision_score_run import ScoreRun
    from unittest.mock import Mock
    run=ScoreRun(tmp_path)
    try:
        frame=np.zeros((576,960,3),np.uint8)
        zone="HideoutTest:1"
        run.reward_net=SimpleNamespace(predict=lambda *a:(1.2,.1,np.zeros(64,np.float32)))
        monkeypatch.setattr(run,"_maybe_hot_reload_reward_net",lambda:None)
        monkeypatch.setattr(run,"_queue_audit",Mock())
        monkeypatch.setattr(run.policy,"update",Mock())
        choose=Mock(side_effect=lambda state,acts:len(acts)-1)
        monkeypatch.setattr(run.policy,"choose",choose)
        v=Scene("hideout",(Target("stash",(415,201)),),inventory_closed=True)
        pick=run.offer(frame,zone=zone,kind="hideout",scene=v,captured=9.)
        assert pick.action.label=="stash"
        run.ack(pick,True,9.01)
        assert run.offer(frame,zone=zone,kind="hideout",scene=lambda:None,captured=9.92) is None
        assert run.pending is None and run.proposal is None
        assert choose.call_count==1 and not run.policy.update.called
        if cancel=="interrupt":
            run.interrupt()
        if cancel=="recover":
            run.recover(zone,10.,"focus")
        if cancel=="unverified":
            run.unverified(10.,zone,0)
        if cancel=="zone":
            zone="HideoutTest:2"
        after=frame.copy()
        after[0,0]=1
        monkeypatch.setattr(module,"personal_stash_visible",lambda f:cancel!="changed" and bool(f[0,0,0]))
        arrived=Scene("stash",signals=("personal",),frame=after)
        run.offer(after,zone=zone,kind="hideout",scene=arrived,
                  captured=15. if cancel=="timeout" else 10.25,deaths=int(cancel=="death"))
        assert run.policy.update.call_count==int(not cancel)
        if not cancel:
            assert run.last_rewards["reward_net"]==1.2
            run.offer(after,zone=zone,kind="hideout",scene=arrived,captured=11.)
            assert run.policy.update.call_count==1
    finally:
        run.close()


@pytest.mark.parametrize("confirmed",[False,True])
def test_delayed_transfer_requires_verified_before_after_and_one_ack(tmp_path,monkeypatch,confirmed):
    from play_runtime import vision_score_scene as scene
    from play_runtime.vision_score_run import ScoreRun
    from unittest.mock import Mock
    run=ScoreRun(tmp_path)
    try:
        frame=np.zeros((576,960,3),np.uint8)
        zone="HideoutTest:1"
        run.reward_net=SimpleNamespace(predict=lambda *a:(1.5,.1,np.zeros(64,np.float32)))
        monkeypatch.setattr(run,"_maybe_hot_reload_reward_net",lambda:None)
        monkeypatch.setattr(run,"_queue_audit",Mock())
        monkeypatch.setattr(run.policy,"update",Mock())
        monkeypatch.setattr(run.policy,"choose",lambda state,acts:len(acts)-1)
        point=(671,339)
        offered=Scene("atlas",(Target("stone",point),),signals=("atlas","selected","slot_empty"),
                      transfer_points=(point,),frame=frame)
        pick=run.offer(frame,zone=zone,kind="hideout",scene=offered,captured=12.)
        assert pick.action.kind=="transfer"
        run.ack(pick,True,12.04)
        for stamp in (12.75,13.):
            assert run.offer(frame,zone=zone,kind="hideout",scene=lambda:None,captured=stamp) is None
            assert run.pending is None and run.proposal is None
        after=frame.copy()
        after[0,0]=1
        monkeypatch.setattr(scene,"verified_socket_change",lambda x,y:confirmed and not x[0,0,0] and bool(y[0,0,0]))
        ready=Scene("atlas",signals=("atlas","selected","occupied"),frame=after)
        run.offer(after,zone=zone,kind="hideout",scene=ready,captured=13.25)
        assert run.policy.update.call_count==int(confirmed)
    finally:
        run.close()


def test_blacked_out_capture_never_offers_movement(tmp_path):
    from play_runtime.vision_score_run import ScoreRun
    run = ScoreRun(tmp_path)
    try:
        frame = np.zeros((576, 960, 3), np.uint8)
        offer = run.offer(frame, captured=1., zone="HideoutShrine:1", kind="hideout", bound={"move_up":"w"})
        assert offer is not None and offer.offered == 1 and offer.action.kind == "wait"
    finally:
        run.close()


def test_preserve_learned_weights_and_only_retrain_on_verified_action_space(tmp_path):
    from play_runtime.vision_score_policy import ScorePolicy
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import ACTION_DIM, STATE_DIM
    folder = tmp_path / "score_rl"
    folder.mkdir()
    prior = ScorePolicy(folder, STATE_DIM, ACTION_DIM)
    x = np.ones(STATE_DIM, np.float32)
    a = np.zeros(ACTION_DIM, np.float32)
    a[2] = 1.
    prior.update(x, a, .8, x, np.array([a]))
    prior.save()
    run = ScoreRun(tmp_path)
    try:
        np.testing.assert_array_equal(run.policy.weights, prior.weights)
        assert run.policy.updates == prior.updates
        assert not run.policy.replay
        run.policy.update(x, a, .5, None, None, online=True)
    finally:
        run.close()
    later = ScoreRun(tmp_path)
    try:
        assert later.policy.updates == prior.updates + 1
        assert not later.policy.replay
        np.testing.assert_array_equal(later.policy.weights, run.policy.weights)
    finally:
        later.close()


def test_framed_dialog_in_front_of_a_world_target_suppresses_game_actions():
    frame = np.full((576, 960, 3), 135, np.uint8)
    frame[172:327, 132:440] = 30
    frame[178:180, 151:412] = 99
    frame[321:323, 151:412] = 99
    scene = Scene("hideout", (Target("stash", (180, 242)),), inventory_closed=True, frame=frame)
    assert guided_options(scene, {"move_up": "w"}) == [Option("wait")]


def test_dark_parallel_landscape_edges_need_sides_or_a_distinct_frame():
    from play_runtime.vision_score_scene import _covered_world
    rng=np.random.default_rng(8)
    f=rng.integers(14,30,size=(576,960,3),dtype=np.uint8)
    f[188:280,235:535]=8
    for y in range(188,280):
        f[y,235:235+(y-188)]=20
        f[y,535-(y-188):535]=20
    f[188:280,270:494]=8
    f[187,235:535]=f[280,235:535]=22
    assert _covered_world(f)
    assert not _covered_world(f,allow_terrain=True)
    f[301,270:494]=23
    f[302:307,270:494]=9
    assert not _covered_world(f,allow_terrain=True)
    f[188:280,260:519]=8
    f[188:280,259]=f[188:280,519]=22
    assert _covered_world(f,allow_terrain=True)


def test_high_contrast_wall_is_not_a_framed_dialog_in_a_confirmed_field():
    from play_runtime.vision_score_scene import world_input_block
    frame=np.full((576,960,3),48,np.uint8)
    for y in range(171,310):
        frame[y,80+y:610+y//3]=9
    frame[211:221,300:495]=72
    view=Scene("field",life=.8,signals=("life_confirmed",),inventory_closed=True,frame=frame)
    assert not world_input_block(view)
    assert world_input_block(Scene("field",life=.8,inventory_closed=True,frame=frame))
    frame[170:173,254:610]=116
    frame[308:311,254:610]=116
    assert world_input_block(view)


def test_parallel_bands_need_two_measured_corners_on_both_edges():
    from play_runtime.vision_score_scene import world_input_block
    image=np.full((576,960,3),9,np.uint8)
    scene=Scene("field",life=1.,signals=("life_confirmed",),inventory_closed=True,frame=image)
    image[110:150,232:463]=48
    image[246:282,237:442]=43
    assert not world_input_block(scene)
    image[246:282,442:463]=43
    assert world_input_block(scene)


def test_field_input_recheck_reads_live_bars_and_guards_without_interaction_scan(monkeypatch):
    from play_runtime import vision_score_scene as sc
    reader=sc.Reader()
    frame=np.full((576,960,3),30,np.uint8)
    bar=((450,210,45),)
    monkeypatch.setattr(sc,"overhead_bars",lambda raw:bar)
    monkeypatch.setattr(reader,"field",lambda *a,**k:pytest.fail("non-input scan"))
    monkeypatch.setattr(sc,"frontier_offsets",lambda *a:pytest.fail("route scan"))
    monkeypatch.setattr(reader,"life_ratio",lambda frame,hp:1.)
    from play_runtime import demo_recording as demo
    monkeypatch.setattr(demo,"physical_esc_triggered",lambda:False)
    monkeypatch.setattr(demo,"_pause_menu_info",lambda *a:(False,None))
    try:
        def read():
            reader.bind(frame,frame,1.)
            return reader.read(frame,"field","",None,True,False,verify_movement=True)
        seen=read()
        assert seen.bars==bar and seen.inventory_closed and not seen.targets
        monkeypatch.setattr(sc,"overhead_bars",lambda raw:())
        assert not read().bars
        monkeypatch.setattr(sc,"_has_inventory_grid_frame",lambda f:True)
        assert not read().inventory_closed
        monkeypatch.setattr(demo,"physical_esc_triggered",lambda:True)
        assert "esc_pause" in read().signals
    finally:
        reader.close()


def test_recheck_only_identifies_chosen_keys_without_reusing_old_slot(monkeypatch):
    from play_runtime import vision_session as vs
    calls=[]
    def identify(frame,key,slot,bindings):
        calls.append((key,slot))
        return ("Ice_Shot","primary") if frame is first else (None,"unknown")
    monkeypatch.setattr(vs,"_score_skill",identify)
    first=object()
    slots={"mouse_right":3,"skill_5":5}
    bindings={87:"move_up",2:"mouse_right",70:"skill_5"}
    keys=("move_up","mouse_right")
    assert vs._score_controls(first,bindings,slots,keys)=={"move_up":"","mouse_right":"Ice_Shot"}
    assert calls==[("mouse_right",3)]
    assert vs._score_controls(object(),bindings,slots,keys)=={"move_up":""}
    assert len(calls)==2
    assert set(vs._score_controls(first,bindings,slots))==set(bindings.values())


@pytest.mark.parametrize("size",[(960,576),(2560,1351)])
def test_projected_arrow_retains_one_confirmed_body_along_its_ray(monkeypatch,size):
    from play_runtime import vision_score_scene as sc
    reader=sc.Reader()
    sprite=np.random.default_rng(337).integers(30,215,(25,23,3),dtype=np.uint8)
    controls={"move_up":"w","mouse_right":"Ice_Shot"}
    def view(t,x,y,art=sprite,extra=(),offset=0):
        f=np.full((576,960,3),49,np.uint8)
        f[y+12+offset:y+37+offset,x-11:x+12]=art
        v=Scene("field",inventory_closed=True,bars=((x,y,60),*extra),inventory_left=sc.inventory_boundary(*size))
        raw=np.zeros((size[1],size[0],3),np.uint8)
        reader.bind(f,raw,t)
        monkeypatch.setattr(reader,"_read_scene",lambda *a,**kw:v)
        return reader.read(f,"field","",None,True,False,verify_movement=True)
    try:
        target=next(o for o in guided_options(view(1.,720,150),controls)if o.keys==("move_up","mouse_right"))
        def valid(*args):
            return sc.guided_action_present(target,"field",view(*args),controls)
        assert valid(1.12,695,160,sprite,(),-3)
        assert not valid(1.28,674,162,sprite[::-1])
        view(2.,720,150)
        assert not valid(2.12,695,219)
        view(3.,720,150)
        assert not valid(3.12,695,160,sprite,((700,161,42),))
        view(4.,720,150)
        assert not valid(4.7,695,160)
        view(5.,720,150)
        assert not valid(5.1,695,160)
        view(5.5,720,150)
        assert not valid(5.6,724,156)
        flat=np.full_like(sprite,(30,100,200))
        view(6.,720,150,flat)
        assert not valid(6.1,695,160,flat)
        view(7.,720,150)
        peaks=np.zeros((17,17),np.float32)
        peaks[5:7,8]=.97
        monkeypatch.setattr(sc.cv2,"matchTemplate",lambda *args:peaks.copy())
        assert not valid(7.1,695,160,sprite,(),-3)
    finally:
        reader.close()


def test_input_recheck_evidence_separates_elapsed_time_and_lost_aim():
    from play_runtime.vision_session import _input_check_evidence
    action=Option("play",("mouse_right",),(440,198),duration=.58)
    v=Scene("field",inventory_closed=True,bars=((440,174,29),))
    bindings={"mouse_right":"Ice_Shot"}
    def check(view,t,keys=bindings):
        return _input_check_evidence(action,"field",view,keys,1.,t,"vision_hold")
    assert check(v,1.4)["reason"]=="stale"
    assert check(v,1.1,{})["reason"]=="binding"
    assert check(Scene("field",inventory_closed=True),1.1)["reason"]=="target_missing"
    moved=Scene("field",inventory_closed=True,bars=((510,160,28),))
    assert check(moved,1.1)["reason"]=="aim_changed"
    assert check(Scene("field",bars=((440,174,29),)),1.1)["reason"]=="inventory"
    assert check(None,1.1)["reason"]=="scene"
    assert check(v,1.1)["reason"]=="present"
    assert check(v,1.1)["age_ms"]==100


def test_field_geometry_uses_area_sampling_without_ignoring_real_overlays():
    from play_runtime import vision_score_scene as sc
    import cv2
    from dataclasses import replace
    raw=np.full((1728,2880,3),30,np.uint8)
    for row in (160,261):
        raw[row*3+1,240*3:560*3]=70
    def scene():
        small=cv2.resize(raw,(960,576))
        return Scene("field",inventory_closed=True,life=1.,signals=("life_confirmed",),frame=small,
                     surface=cv2.resize(raw,(960,576),interpolation=cv2.INTER_AREA))
    view=scene()
    assert sc.world_input_block(replace(view,surface=None))
    assert sc.world_input_block(view)
    for row in (160,261):
        raw[row*3,240*3:560*3]=10
        raw[row*3+2,240*3:560*3]=10
    view=scene()
    assert sc.world_input_block(replace(view,surface=None))
    assert not sc.world_input_block(view)
    assert sc.world_input_block(replace(view,screen="hideout"))
    raw[160*3:261*3,240*3:560*3]=5
    raw[160*3:163*3,240*3:560*3]=120
    assert sc.world_input_block(scene())


def test_registered_field_bands_need_consistent_interior_or_real_ui_evidence():
    from play_runtime import vision_score_scene as sc
    f=np.full((576,960,3),9,np.uint8)
    f[115:160,306:575]=48
    f[271:295,307:573]=39
    f[180:213]=26
    f[240:264]=23
    view=Scene("field",inventory_closed=True,life=1.,signals=("life_confirmed","tab_map_visible"),frame=f)
    assert not sc.world_input_block(view)
    assert sc._covered_world(f)
    f[158:274,305:309]=102
    f[158:274,573:577]=102
    detail={}
    assert sc.world_input_block(view,detail)
    assert detail["top"]<detail["bottom"] and 0<=detail["left"]<detail["right"]<960


def test_continuous_stone_texture_is_separate_from_lateral_text_strokes():
    from play_runtime import vision_score_scene as sc
    image=np.full((576,960,3),8,np.uint8)
    image[140:145,:]=18
    image[268:273,:]=18
    image[208:216,:]=19
    for x in (300,309,318):
        image[208:216,x:x+2]=25
    field=Scene("field",inventory_closed=True,life=1.,signals=("life_confirmed",),frame=image)
    assert not sc.world_input_block(field)
    for x in (300,309,318):
        image[208:216,x:x+2]=56
    assert sc.world_input_block(field)
    image[208:216]=8
    image[211:213]=19
    for x in (300,309,318):
        image[208:216,x:x+2]=31
    assert sc.world_input_block(field)


def test_world_layer_requires_matching_sloped_edges_and_no_panel_structure():
    from play_runtime import vision_score_scene as sc
    import cv2
    f=np.full((576,960,3),9,np.uint8)
    f[148:163,252:495]=43
    f[263:288,252:495]=42
    scene=Scene("field",inventory_closed=True,life=1.,signals=("life_confirmed","tab_map_visible"),frame=f)
    assert sc.world_input_block(scene)
    cv2.line(f,(229,195),(256,172),(47,47,47),3)
    assert sc.world_input_block(scene)
    cv2.line(f,(491,172),(518,195),(47,47,47),3)
    assert not sc.world_input_block(scene)
    assert sc._covered_world(f)
    f[160:270,251:254]=158
    f[160:270,493:496]=158
    assert sc.world_input_block(scene)
    assert guided_options(scene,{"move_left":"a"})==[Option("wait")]


def test_input_scope_is_derived_from_visual_evidence_not_the_requested_action(monkeypatch):
    from dataclasses import replace
    from play_runtime.vision_field_access import FieldObserver
    from play_runtime import vision_score_scene as sc
    field=np.full((576,960,3),9,np.uint8)
    field[148:163,252:495]=43
    field[263:288,252:495]=42
    scene=Scene("field",inventory_closed=True,life=1.,frame=field,surface=field.copy(),
                signals=("life_confirmed","tab_map_visible"),bars=((510,140,34),))
    controls={"move_left":"","move_up":"","mouse_right":"Ice_Shot","dodge":"Escape_Shot"}
    observer=FieldObserver()
    monkeypatch.setattr("play_runtime.vision_field_access.screen_scores",lambda f:(observer.score(f),)*3)
    monkeypatch.setattr("play_runtime.vision_field_access.context_score",lambda f:observer.score(f))
    monkeypatch.setattr("play_runtime.vision_field_access.stability_score",lambda f:observer.score(f))
    monkeypatch.setattr(observer,"score",lambda frame:5.)
    def observe(view,when,zone="Map:1"):
        return observer.read(view,zone,when,atlas=True)
    def choices(view):
        return guided_options(view,controls)
    assert choices(observe(scene,1.))==[Option("wait")]
    assert choices(observe(scene,1.))==[Option("wait")]
    assert choices(observe(scene,1.3))==[Option("wait")]
    hud_only=scene.frame.copy()
    hud_only[505:,500:556]=204
    assert choices(observe(replace(scene,frame=hud_only,surface=hud_only.copy()),1.6))==[Option("wait")]
    hud_only[480:,0:330]=172
    hud_only[:380,876:]=168
    assert choices(observe(replace(scene,frame=hud_only,surface=hud_only.copy()),1.7))==[Option("wait")]
    current=scene.frame.copy()
    current[230:233,525:527]=70
    accepted=observe(replace(scene,frame=current,surface=current.copy()),1.8)
    operations=choices(accepted)
    assert len(operations)>1 and Option("wait") in operations
    for op in operations[1:]:
        assert op.kind=="play" and op.keys and not op.point and set(op.keys)<=set(("move_left","move_up"))
    assert choices(observe(scene,2.1,"Map:2"))==[Option("wait")]
    assert choices(observe(scene,5.1))==[Option("wait")]
    assert choices(observe(replace(scene,signals=("life_confirmed","tab_map_visible","unknown_panel")),5.2))==[Option("wait")]
    assert choices(observe(scene,5.3))==[Option("wait")]
    assert choices(observe(replace(scene,inventory_closed=False),5.4))==[Option("wait")]
    monkeypatch.setattr(observer,"score",lambda frame:-9.)
    fresh=observe(scene,5.5)
    assert not sc.guided_action_present(operations[1],"field",fresh,controls)
    assert not sc.guided_action_present(operations[1],"field",replace(accepted,frame=field.copy()+5),controls)
    monkeypatch.setattr(observer,"score",lambda frame:.4)
    plain=np.full_like(field,50)
    neutral=replace(scene,frame=plain,surface=plain.copy())
    assert choices(observe(neutral,6.))==[Option("wait")]
    monkeypatch.setattr(observer,"score",lambda frame:5.)
    panel=field.copy()
    panel[158:270,251:254]=panel[158:270,493:496]=158
    titled=replace(scene,frame=panel,surface=panel.copy())
    assert sc.world_input_block(titled)=="panel_sides"
    assert choices(observe(titled,7.))==[Option("wait")]
    assert choices(observe(scene,7.1))==[Option("wait")]
    assert len(choices(observe(neutral,7.3)))>1
    for index,(first,second) in enumerate(((panel,plain),(plain,panel))):
        mixed=replace(scene,frame=first,surface=second)
        assert choices(observe(mixed,9.+index))==[Option("wait")]
        assert choices(observe(scene,9.4+index))==[Option("wait")]


def test_one_safety_evaluation_per_observation_and_no_cross_frame_cache(monkeypatch):
    from dataclasses import replace
    from play_runtime import vision_score_scene as sc
    from play_runtime.vision_field_access import FieldObserver
    detector=FieldObserver()
    view=np.full((576,960,3),70,np.uint8)
    scene=Scene("field",frame=view,surface=view.copy(),life=1.,inventory_closed=True,
                signals=("life_confirmed","tab_map_visible"))
    calls=[]
    def measured(frame,terrain,details):
        calls.append(id(frame))
        return ""
    monkeypatch.setattr(sc,"_cover_reason",measured)
    monkeypatch.setattr(detector,"score",lambda a:4.)
    monkeypatch.setattr("play_runtime.vision_field_access.screen_scores",lambda f:(5.,)*3)
    monkeypatch.setattr("play_runtime.vision_field_access.context_score",lambda frame:5.)
    monkeypatch.setattr("play_runtime.vision_field_access.stability_score",lambda frame:5.)
    current=detector.read(scene,"field:1",1.,atlas=True)
    choices=guided_options(current,{"move_up":""})
    assert len(choices)>1
    assert sc.guided_action_present(choices[-1],"field",current,{"move_up":""})
    assert sc.world_scope(current,{})==("normal","")
    assert len(calls)==2
    for newer in (replace(current,inventory_closed=False),replace(current,life=0.),
                  replace(current,signals=("unknown_panel",)),replace(current,surface=view+1)):
        assert not sc.guided_action_present(choices[-1],"field",newer,{"move_up":""})
    new=detector.read(scene,"field:1",1.4,atlas=True)
    assert sc.world_scope(new)==("normal","")
    assert len(calls)==4
    view[18,121]=137
    assert sc.world_scope(new)[0]=="none"


def test_field_score_requires_a_consistent_class_across_training_views(monkeypatch):
    from play_runtime import vision_field_access as access
    features=np.zeros((80,146,7),np.uint8)
    features[:,0]=13
    expected=features.copy()
    monkeypatch.setattr(access,"_weights",lambda:())
    monkeypatch.setattr(access,"scene_score",lambda view,weights:5. if view[0,0,0]==13 else 1.)
    field=access.FieldObserver()
    assert field.score(features)<access.MIN_FIELD_LOGIT
    assert field.score(features[:,::-1])<access.MIN_FIELD_LOGIT
    assert np.array_equal(expected,features)
    monkeypatch.setattr(access,"scene_score",lambda view,weights:5.)
    assert field.score(features)>=access.MIN_FIELD_LOGIT


def test_disagreement_never_authorizes_a_rejected_full_screen_or_grants_pointer(monkeypatch):
    from play_runtime import vision_field_access as access
    from play_runtime import vision_score_scene as sc
    from dataclasses import replace
    field=access.FieldObserver()
    data=np.full((576,960,3),70,np.uint8)
    controls={"move_up":"","mouse_right":"Ice_Shot"}
    scene=Scene("field",frame=data,surface=data,inventory_closed=True,life=1.,
                signals=("life_confirmed","tab_map_visible"),bars=((490,230,14),))
    def step(t):
        f=data.copy()
        f[215:232,540:560]=int(47*t)
        return field.read(replace(scene,frame=f,surface=f), "map",t,atlas=True)
    monkeypatch.setattr(field,"score",lambda image:1.)
    monkeypatch.setattr(access,"screen_scores",lambda image:(6.,)*3)
    monkeypatch.setattr(access,"stability_score",lambda image:1.)
    monkeypatch.setattr(access,"context_score",lambda image:8.)
    assert guided_options(step(1.),controls)==[Option("wait")]
    monkeypatch.setattr(field,"score",lambda image:8.)
    monkeypatch.setattr(access,"stability_score",lambda image:8.)
    monkeypatch.setattr(access,"context_score",lambda image:0.)
    assert guided_options(step(1.5),controls)==[Option("wait")]
    current=step(2.)
    assert sc.world_scope(current)[0]=="keyboard_motion"
    choices=guided_options(current,controls)
    assert len(choices)>1 and not any(a.point for a in choices)
    monkeypatch.setattr(access,"stability_score",lambda image:0.)
    assert guided_options(step(2.5),controls)==[Option("wait")]


def test_field_image_models_load_real_bundled_weights_and_fail_closed_on_damage():
    from play_runtime import vision_field_access as access
    from pathlib import Path
    import hashlib
    root=Path(access.__file__).parent
    current=access._weights()
    assert current is not None
    expected=hashlib.sha256((root/"field_context.npz").read_bytes()).hexdigest()
    auxiliary=access._weights("field_context.npz",expected)
    assert auxiliary is not None and len(auxiliary)==len(current)
    features=np.zeros((80,146,7),np.uint8)
    assert access.context_score(features)==pytest.approx(access.scene_score(features,auxiliary))
    assert access._weights("field_context.npz","0"*64) is None
    assert np.isfinite(access.stability_score(features))
    assert np.isfinite(access.screen_scores(np.zeros((96,160,7),np.uint8))).all()
    votes=access.joint_evidence(np.zeros((576,960,3),np.uint8),features)
    assert len(votes)==6 and np.isfinite(votes).all()


def test_full_field_ensemble_needs_collective_agreement_and_records_uncertainty():
    from play_runtime.vision_field_access import consensus
    assert consensus((2.,1.,8.))[0]<3.
    assert consensus((3.,3.1,-6.))[0]<3.
    assert consensus((6.,6.,2.9))[1] is False
    assert consensus((6.,6.,2.9))[0]>=3.
    assert consensus((5.,6.,4.))[1] is True
    for missing in (None,np.nan,np.inf):
        assert consensus((7.,8.,missing))[0]<3.


def test_observation_preserves_both_hud_margins_at_training_resolution():
    from play_runtime.vision_field_access import observe_image
    f=np.full((576,960,3),23,np.uint8)
    result=observe_image(f)
    assert result.shape==(96,160,7)
    for r in (np.s_[504:561,570:758],np.s_[87:257,891:951]):
        alert=f.copy()
        alert[r]=127
        assert not np.array_equal(observe_image(alert),result)


def test_full_screen_evidence_can_veto_an_apparently_clear_field(monkeypatch):
    from play_runtime import vision_field_access as access
    from dataclasses import replace
    obs=access.FieldObserver()
    f=np.full((576,960,3),32,np.uint8)
    field=Scene("field",frame=f,surface=f,inventory_closed=True,life=1.,signals=("life_confirmed","tab_map_visible"))
    monkeypatch.setattr(obs,"score",lambda a:6.)
    monkeypatch.setattr(access,"context_score",lambda a:6.)
    monkeypatch.setattr(access,"stability_score",lambda a:6.)
    monkeypatch.setattr(access,"screen_scores",lambda a:(0.,0.,0.) if a[-6:,-6:,0].mean()>80 else (5.,6.,4.))
    assert len(guided_options(obs.read(field,"test",1.,atlas=True),{"move_up":""}))>1
    f=f.copy()
    f[508:,901:]=166
    changed=replace(field,frame=f,surface=f)
    assert guided_options(obs.read(changed,"test",1.2,atlas=True),{"move_up":""})==[Option("wait")]
    monkeypatch.setattr(access,"screen_scores",lambda a:(None,None,None))
    assert guided_options(obs.read(field,"test",1.3,atlas=True),{"move_up":""})==[Option("wait")]


def test_screen_ensemble_needs_independent_visual_confirmation_and_keeps_interlocks(monkeypatch):
    from play_runtime import vision_field_access as access,vision_score_scene as sc
    from dataclasses import replace
    detector=access.FieldObserver()
    im=np.full((576,960,3),48,np.uint8)
    scene=Scene("field",inventory_closed=True,life=1.,frame=im,surface=im,
                signals=("life_confirmed","tab_map_visible"),bars=((406,161,23),))
    controls={"move_up":"","mouse_right":"Ice_Shot"}
    def check(n,v=scene):
        f=im.copy()
        f[128:165,499:583]=60+n
        r=detector.read(replace(v,frame=f,surface=f), "area:1",1.+n*.065,atlas=True)
        return guided_options(r,controls)
    monkeypatch.setattr(access,"screen_scores",lambda f:(1.,2.,1.))
    monkeypatch.setattr(detector,"score",lambda f:5.)
    monkeypatch.setattr(access,"stability_score",lambda f:5.)
    monkeypatch.setattr(access,"context_score",lambda f:5.)
    monkeypatch.setattr(access,"joint_evidence",lambda f,x:(6.,)*6)
    assert check(0)==[Option("wait")]
    assert check(0)==[Option("wait")]
    assert any(a.point for a in check(12))
    assert check(13,replace(scene,inventory_closed=False))==[Option("wait")]
    assert check(14,replace(scene,signals=scene.signals+("chat_open",)))==[Option("wait")]
    assert check(15)==[Option("wait")]
    monkeypatch.setattr(access,"joint_evidence",lambda f,x:(6.,6.,6.,2.,5.,4.))
    assert check(16)==check(17)==[Option("wait")]


def test_rechecking_a_capture_is_idempotent_but_an_identical_later_image_is_not_evidence(monkeypatch):
    from play_runtime import vision_field_access as access
    from dataclasses import replace
    f=np.full((576,960,3),70,np.uint8)
    scene=Scene("field",inventory_closed=True,life=1.,frame=f,surface=f,
                signals=("life_confirmed","tab_map_visible"))
    obs=access.FieldObserver()
    monkeypatch.setattr(obs,"score",lambda x:8.)
    monkeypatch.setattr(access,"screen_scores",lambda x:(0.,0.,0.))
    monkeypatch.setattr(access,"context_score",lambda x:8.)
    monkeypatch.setattr(access,"stability_score",lambda x:8.)
    calls=[]
    def joint(*args):
        calls.append(1)
        return (6.,)*6
    monkeypatch.setattr(access,"joint_evidence",joint)
    def read(im,t,area="Map:1"):
        return obs.read(replace(scene,frame=im,surface=im),area,t,atlas=True)
    assert not read(f,1.).field_evidence.consistent
    other=f.copy()
    other[130:170,215:345]=136
    approved=read(other,1.3)
    assert approved.field_evidence.consistent
    checked=read(other,1.3)
    assert checked.field_evidence==approved.field_evidence and len(calls)==2
    assert not read(other,1.5).field_evidence.consistent
    assert not read(f,1.5,"Map:2").field_evidence.consistent
    other[175:201,340:382]=100
    assert not read(other,1.5,"Map:2").field_evidence.consistent
    assert not read(f,1.4,"Map:2").field_evidence.consistent


def test_read_only_motion_scope_requires_every_world_expert_and_excludes_other_controls(monkeypatch):
    from play_runtime import vision_field_access as access,vision_score_scene as sc
    from dataclasses import replace
    obs=access.FieldObserver()
    img=np.full((576,960,3),53,np.uint8)
    base=Scene("field",inventory_closed=True,life=.9,signals=("life_confirmed","tab_map_visible"),
               bars=((505,154,50),),targets=(Target("loot",(320,230)),))
    bound={"move_left":"","move_up":"","flask":"","dodge":"","mouse_right":"Ice_Shot"}
    monkeypatch.setattr(obs,"score",lambda x:4.)
    monkeypatch.setattr(access,"context_score",lambda x:4.)
    monkeypatch.setattr(access,"stability_score",lambda x:4.)
    monkeypatch.setattr(access,"screen_scores",lambda x:(1.,.5,2.))
    monkeypatch.setattr(access,"joint_evidence",lambda f,x:(.8,2.,4.,4.,4.,4.))
    def view(i):
        frame=img.copy()
        frame[55:80,700:733]=i*21
        return obs.read(replace(base,frame=frame,surface=frame.copy()),"current",i*.21,atlas=True)
    assert sc.world_scope(view(1))[0]=="none"
    active=view(2)
    assert sc.world_scope(active)[0]=="keyboard_motion"
    options=guided_options(active,bound)
    assert {o.keys for o in options}=={(),("move_up",),("move_left",),("move_up","move_left")}
    assert not any(o.point for o in options)
    monkeypatch.setattr(access,"joint_evidence",lambda f,x:(.8,-2.,4.,4.,4.,4.))
    rejected=view(3)
    assert guided_options(rejected,bound)==[Option("wait")]
    from play_runtime.vision_session import _input_check_evidence
    cause=_input_check_evidence(options[-1],"field",rejected,bound,1.,1.1,"hold")
    assert cause["reason"]=="unconfirmed_field"
    monkeypatch.setattr(access,"joint_evidence",lambda f,x:(.8,2.,4.,4.,4.,2.))
    assert guided_options(view(4),bound)==[Option("wait")]
    monkeypatch.setattr(access,"screen_scores",lambda x:(5.,5.,5.))
    assert sc.world_scope(view(5))[0]=="normal"
    monkeypatch.setattr(access,"screen_scores",lambda x:(1.,.5,2.))
    monkeypatch.setattr(access,"joint_evidence",lambda f,x:(.8,2.,4.,4.,4.,4.))
    assert sc.world_scope(view(6))[0]=="none"
    assert sc.world_scope(view(7))[0]=="keyboard_motion"


def test_motion_evidence_accumulates_across_unique_frames_and_is_cleared_by_a_gap(monkeypatch):
    from play_runtime import vision_field_access as access,vision_score_scene as sc
    obs=access.FieldObserver()
    monkeypatch.setattr(obs,"score",lambda a:3.8)
    monkeypatch.setattr(access,"context_score",lambda a:4.)
    monkeypatch.setattr(access,"stability_score",lambda a:3.6)
    monkeypatch.setattr(access,"screen_scores",lambda a:(.8,1.,2.))
    monkeypatch.setattr(access,"joint_evidence",lambda f,a:(1.,1.,1.,2.3,3.,4.))
    def view(i,t,zone="Map:A",opened=False):
        f=np.full((576,960,3),62,np.uint8)
        f[220:290,288:376]=i*20
        scene=Scene("field",inventory_closed=not opened,life=1.,frame=f,surface=f,
                    signals=("life_confirmed","tab_map_visible"),bars=((486,190,33),))
        return obs.read(scene,zone,t,atlas=True)
    scope=lambda v:sc.world_scope(v)[0]
    assert scope(view(1,1.))=="none" and scope(view(2,1.7))=="none"
    assert scope(view(1,2.1))=="none"
    assert scope(view(3,2.7))=="keyboard_motion"
    assert scope(view(4,2.9,opened=True))=="none"
    assert scope(view(5,3.1))=="none"
    assert scope(view(6,5.))=="none"
    assert scope(view(7,5.3))=="none"
    assert scope(view(8,5.5,"Map:B"))=="none"
    assert scope(view(9,6.1,"Map:B"))=="none"
    assert scope(view(10,6.6,"Map:B"))=="keyboard_motion"
    monkeypatch.setattr(access,"joint_evidence",lambda f,a:(1.,-1.,1.,4.,4.,4.))
    assert scope(view(11,6.9,"Map:B"))=="none"


def test_policy_and_hold_share_one_capture_but_dispatch_gets_a_new_observation():
    from play_runtime.vision_session import _score_capture
    events=[]
    def observe(*args):
        events.append(args)
        return object()
    first=_score_capture(observe,"frame","raw",(4,5),1.)
    assert not events
    assert first() is first()
    assert len(events)==1
    second=_score_capture(observe,"frame2","raw2",(4,5),1.03)
    assert first() is not second()
    assert len(events)==2 and events[-1][-1]==1.03
    called=[]
    def observe_mode(*args,recheck=False):
        called.append(recheck)
        return object()
    lookup=_score_capture(observe_mode,"frame","raw",(4,5),2.)
    initial=lookup(False)
    checked=lookup(True)
    assert initial is not checked and lookup(True) is checked and called==[False,True]


def test_repeated_frames_do_not_extend_motion_observation_deadline(monkeypatch):
    from play_runtime import vision_field_access as access,vision_score_scene as sc
    obs=access.FieldObserver()
    monkeypatch.setattr(obs,"score",lambda x:4.)
    monkeypatch.setattr(access,"context_score",lambda x:4.)
    monkeypatch.setattr(access,"stability_score",lambda x:4.)
    monkeypatch.setattr(access,"screen_scores",lambda x:(1.,.5,2.))
    monkeypatch.setattr(access,"joint_evidence",lambda f,x:(1.,2.,4.,4.,4.,4.))
    def at(t,n):
        f=np.full((576,960,3),48,np.uint8)
        f[61:98,153:191]=n
        scene=Scene("field",inventory_closed=True,life=.9,frame=f,surface=f,signals=("life_confirmed","tab_map_visible"))
        return sc.world_scope(obs.read(scene,"Map:1",t,atlas=True))[0]
    assert at(1.,85)==at(2.2,85)==at(2.6,85)==at(3.4,92)=="none"
    assert at(3.9,107)=="keyboard_motion"


def test_movement_observations_continue_through_pointer_confidence_changes(monkeypatch):
    from play_runtime import vision_field_access as access,vision_score_scene as sc
    observer=access.FieldObserver()
    quality=[8.]
    monkeypatch.setattr(observer,"score",lambda a:7.)
    monkeypatch.setattr(access,"screen_scores",lambda a:(quality[0],)*3)
    monkeypatch.setattr(access,"context_score",lambda a:6.)
    monkeypatch.setattr(access,"stability_score",lambda a:7.)
    monkeypatch.setattr(access,"joint_evidence",lambda f,a:(2.,1.,2.,4.,4.,4.))
    def view(i):
        f=np.full((576,960,3),56,np.uint8)
        f[91:122,340:374]=50+i*11
        current=Scene("field",frame=f,surface=f,inventory_closed=True,life=1.,signals=("life_confirmed","tab_map_visible"))
        return observer.read(current,"current",i*.4,atlas=True)
    assert sc.world_scope(view(1))[0]=="normal"
    quality[0]=1.
    assert sc.world_scope(view(2))[0]=="keyboard_motion"
    quality[0]=8.
    assert sc.world_scope(view(3))[0]=="normal"
    quality[0]=1.
    assert sc.world_scope(view(4))[0]=="keyboard_motion"
    monkeypatch.setattr(access,"joint_evidence",lambda f,a:(2.,1.,-2.,5.,5.,5.))
    assert sc.world_scope(view(5))[0]=="none"


def test_hold_rejection_keeps_the_actual_cause_separate_from_release_latency():
    from play_runtime.vision_session import _hold_rejection
    action=Option("play",("move_left",))
    field=Scene("field",inventory_closed=True)
    details=_hold_rejection(action,"field",field,{"move_left":""},1.,1.22,1.46,True)
    assert details["reason"]=="target_changed" and details["release_ms"]==240
    assert details["age_ms"]==220
    blocked=Scene("field",inventory_closed=False)
    details=_hold_rejection(action,"field",blocked,{"move_left":""},1.,1.29,1.53,False)
    assert details["reason"]=="inventory" and details["release_ms"]==240
    details=_hold_rejection(action,"field",blocked,{"move_left":""},1.,1.41,1.46,False)
    assert details["reason"]=="inventory" and details["age_ms"]==410
    from play_runtime.vision_session import _input_check_evidence
    assert _input_check_evidence(action,"field",blocked,{},1.,1.41,"vision_hold")["reason"]=="stale"


def test_motion_state_requires_independent_consensus_in_both_full_and_both_regional_views(monkeypatch):
    from play_runtime import vision_field_access as access,vision_score_scene as sc
    obs=access.FieldObserver()
    votes=[(-2.,3.,4.),(-1.,4.,3.,4.,4.,4.)]
    monkeypatch.setattr(obs,"score",lambda a:4.)
    monkeypatch.setattr(access,"context_score",lambda a:5.)
    monkeypatch.setattr(access,"stability_score",lambda a:6.)
    monkeypatch.setattr(access,"screen_scores",lambda a:votes[0])
    monkeypatch.setattr(access,"joint_evidence",lambda f,a:votes[1])
    def read(i):
        f=np.full((576,960,3),63,np.uint8)
        f[119:168,146:210]=i*11
        view=Scene("field",frame=f,surface=f,inventory_closed=True,life=.92,signals=("life_confirmed","tab_map_visible"),
                   bars=((354,171,32),),targets=(Target("ring",(478,300)),))
        return obs.read(view,"field",.43*i,atlas=True)
    assert sc.world_scope(read(1))[0]=="none"
    assert sc.world_scope(read(2))[0]=="none"
    field=read(3)
    assert sc.world_scope(field)[0]=="keyboard_motion"
    choices=guided_options(field,{"move_left":"","move_right":"","mouse_right":"Ice_Shot","flask":""})
    assert len(choices)>1 and all(not o.point and all(k.startswith("move_")for k in o.keys) for o in choices)
    votes[0]=(-1.,-1.,5.)
    assert sc.world_scope(read(4))[0]=="none"
    votes[0]=(-2.,3.,4.)
    assert sc.world_scope(read(5))[0]=="none"
    votes[1]=(-18.,2.,2.,8.,8.,8.)
    assert sc.world_scope(read(6))[0]=="none"


def test_hud_only_change_cannot_bridge_mismatched_motion_readings(monkeypatch):
    from play_runtime import vision_field_access as access,vision_score_scene as sc
    observer=access.FieldObserver()
    monkeypatch.setattr(observer,"score",lambda a:7.)
    monkeypatch.setattr(access,"screen_scores",lambda x:(2.,1.,1.))
    monkeypatch.setattr(access,"context_score",lambda a:7.)
    monkeypatch.setattr(access,"stability_score",lambda a:7.)
    monkeypatch.setattr(access,"joint_evidence",lambda f,x:((-1. if f[-1,-1,0]>100 else 2.),1.,2.,5.,5.,5.))
    def scope(slot,inside,hud):
        f=np.full((576,960,3),68,np.uint8)
        f[80:118,105:161]=inside
        f[-40:,-40:]=hud
        v=Scene("field",frame=f,surface=f,life=1.,inventory_closed=True,signals=("life_confirmed","tab_map_visible"))
        return sc.world_scope(observer.read(v,"map",.3*slot,atlas=True))[0]
    assert scope(1,33,20)=="none"
    assert scope(2,33,170)=="none"
    assert scope(3,140,20)=="none"
    assert scope(4,180,20)=="keyboard_motion"


def test_learned_motion_evidence_needs_four_independent_readings_and_is_never_a_click(monkeypatch):
    from play_runtime import vision_field_access as access,vision_score_scene as sc
    observer=access.FieldObserver()
    monkeypatch.setattr(observer,"score",lambda a:7.)
    monkeypatch.setattr(access,"context_score",lambda a:6.)
    monkeypatch.setattr(access,"stability_score",lambda a:5.)
    monkeypatch.setattr(access,"screen_scores",lambda a:(-2.,-1.,2.))
    monkeypatch.setattr(access,"joint_evidence",lambda f,a:(3.,2.,3.,5.,6.,4.))
    def read(i):
        f=np.full((576,960,3),73,np.uint8)
        f[80:134,220:297]=i*10
        scene=Scene("field",life=1.,signals=("life_confirmed","tab_map_visible"),inventory_closed=True,frame=f,surface=f,
                    bars=((424,181,31),),targets=(Target("ring",(483,363)),))
        return observer.read(scene,"map",i*.7,atlas=True)
    for i in range(1,4):
        assert sc.world_scope(read(i))[0]=="none"
    current=read(4)
    assert sc.world_scope(current)[0]=="keyboard_motion"
    candidates=guided_options(current,{"move_left":"","move_right":"","mouse_right":"Ice_Shot","flask":""})
    assert len(candidates)>1 and not any(c.point for c in candidates)
    monkeypatch.setattr(access,"screen_scores",lambda a:(-8.,-9.,-7.))
    assert sc.world_scope(read(5))[0]=="none"


def test_movement_evidence_is_invariant_to_order_of_independent_views():
    from play_runtime.vision_field_access import movement_reading
    screens=((.6,3.8,3.5),(.7,-2.8,2.5))
    areas=((6.5,4.9,7.3),(6.3,2.35,6.8))
    for a,b in (screens,screens[::-1]):
        for c,d in (areas,areas[::-1]):
            assert movement_reading(a,c,b+d)==(2.35,3)
            assert movement_reading(a,c,b+(-.1,6.,7.))==(0.,0)
            assert movement_reading(a,c,(-8.,-9.,-7.)+d)==(0.,0)


def test_movement_scores_reject_missing_or_invalid_weights(monkeypatch):
    from play_runtime import vision_field_access as access
    for value in (None,np.array((1.,np.nan,1.)),np.array((1.,float("inf"),0.))):
        monkeypatch.setattr(access,"_motion_head",lambda:value)
        assert access.movement_reading((2.,-1.,3.),(8.,5.,6.),(5.,1.,3.,6.,4.,5.))==(0.,0)


def test_each_score_observation_is_newer_than_the_ack_and_last_input():
    from play_runtime.vision_session import _next_score_capture
    assert _next_score_capture(1.,1.2,1.35)==1.35
    assert _next_score_capture(1.3,1.37,1.2)==1.37
    assert _next_score_capture(1.52,1.4,1.2)==1.52


def test_positive_regional_views_and_strong_calibrated_screen_can_accumulate(monkeypatch):
    from play_runtime import vision_field_access as access,vision_score_scene as sc
    obs=access.FieldObserver()
    monkeypatch.setattr(obs,"score",lambda a:6.)
    monkeypatch.setattr(access,"context_score",lambda a:5.)
    monkeypatch.setattr(access,"stability_score",lambda a:7.)
    monkeypatch.setattr(access,"screen_scores",lambda a:(1.,2.,3.))
    strength=[.35]
    monkeypatch.setattr(access,"joint_evidence",lambda f,a:(3.,2.,4.,6.,strength[0],5.))
    def read(i):
        f=np.full((576,960,3),69,np.uint8)
        f[119:168,146:210]=i*10
        view=Scene("field",frame=f,surface=f,inventory_closed=True,life=.92,signals=("life_confirmed","tab_map_visible"))
        return sc.world_scope(obs.read(view,"field",.28*i,atlas=True))[0]
    assert read(1)==read(2)=="none"
    read(3)
    assert read(4)=="keyboard_motion"
    strength[0]=-.01
    assert read(5)=="none"
    strength[0]=.35
    assert read(6)=="none"


def test_renewal_requires_current_post_ack_frame_and_exact_held_input():
    from play_runtime.vision_session import _renewal_frame_matches as matches
    move=Option("play",("move_down","move_left"),duration=1.6)
    attack=Option("play",("move_up","mouse_right"),(409,260))
    for choice in (move,attack):
        keys=frozenset(choice.keys)
        assert matches("vision_hold",choice,keys,1.,1.02,1.02,1.2)
        assert not matches("vision_hold",choice,keys,1.,1.,1.,1.2)
        assert not matches("vision_hold",choice,keys,1.,1.02,1.08,1.2)
        assert not matches("vision_hold",choice,keys,1.,1.02,1.02,1.38)
        assert not matches("vision_hold",choice,keys,1.,1.02,1.02,.99)
        assert not matches("vision_hold",choice,keys,1.,3.,3.,3.01)
        assert not matches("vision_hold",choice,frozenset(choice.keys[:1]),1.,1.02,1.02,1.2)
        assert not matches("mouse_curve",choice,keys,1.,1.02,1.02,1.2)
        assert not matches("click",choice,keys,1.,1.02,1.02,1.2)


def test_registered_layout_uses_fresh_matching_map_views_and_never_grants_pointer_input(monkeypatch):
    from play_runtime import vision_field_access as access,vision_score_scene as sc
    observer=access.FieldObserver()
    rng=np.random.default_rng(263)
    first=(rng.random((219,320))>.97).astype(np.uint8)
    other=(rng.random((219,320))>.97).astype(np.uint8)
    chart=[first]
    monkeypatch.setattr(access,"map_signature",lambda a:chart[0])
    monkeypatch.setattr(observer,"score",lambda a:5.)
    monkeypatch.setattr(access,"context_score",lambda a:5.)
    monkeypatch.setattr(access,"stability_score",lambda a:4.)
    monkeypatch.setattr(access,"screen_scores",lambda a:(-3.,-.5,.2))
    monkeypatch.setattr(access,"joint_evidence",lambda f,a:(-2.,3.,-1.,5.,4.,6.))
    score=[6.]
    monkeypatch.setattr(access,"layout_score",lambda features:score[0])
    def read(i,visible=None):
        f=np.full((576,960,3),57,np.uint8)
        f[80:118,105:161]=(visible or i)*10
        scene=Scene("field",frame=f,surface=f,life=1.,inventory_closed=True,
                    signals=("life_confirmed","tab_map_visible"),bars=((421,178,36),))
        return observer.read(scene,"Map:1",i*.32,atlas=True)
    assert all(sc.world_scope(read(i))[0]=="none" for i in range(1,7))
    observer=access.FieldObserver()
    for i in range(1,5):
        chart[0]=np.roll(first,i,axis=1)
        assert sc.world_scope(read(i))[0]=="none"
    chart[0]=chart[0]|other
    assert sc.world_scope(read(5,4))[0]=="none"
    chart[0]=other
    assert sc.world_scope(read(6))[0]=="none"
    observer=access.FieldObserver()
    for i in range(1,5):
        chart[0]=np.roll(first,i,axis=1)
        assert sc.world_scope(read(i))[0]=="none"
    chart[0]=np.roll(first,5,axis=1)
    confirmed=read(5)
    assert sc.world_scope(confirmed)[0]=="keyboard_motion"
    choices=guided_options(confirmed,{"move_up":"","move_left":"","mouse_right":"Ice_Shot","flask":""})
    assert len(choices)>1 and all(not o.point and all(k.startswith("move_") for k in o.keys)for o in choices)
    chart[0]=other
    assert sc.world_scope(read(6))[0]=="none"
    score[0]=0.
    assert all(sc.world_scope(read(i))[0]=="none" for i in range(7,13))
    score[0]=6.
    monkeypatch.setattr(access,"context_score",lambda a:-.01)
    assert all(sc.world_scope(read(i))[0]=="none" for i in range(13,19))


def test_field_text_diagnostics_measure_strokes_but_cannot_authorize_movement():
    from play_runtime import vision_score_scene as sc
    f=np.full((576,960,3),9,np.uint8)
    f[148:151,:]=20
    f[254:257,:]=20
    for x in (309,318,327):
        f[205:213,x:x+2]=157
    scene=Scene("field",life=1.,inventory_closed=True,frame=f,signals=("life_confirmed","tab_map_visible"))
    details={}
    assert sc.world_input_block(scene,details)=="panel_text"
    assert len(details["glyphs"])==3
    assert all(205<=v<214 and 309<=u<=329 for u,v in details["glyphs"])
    assert guided_options(scene,{"move_left":"a"})==[Option("wait")]


def test_life_measurement_boxes_do_not_survive_a_new_capture(monkeypatch):
    from play_runtime.vision_score_scene import Reader
    r=Reader()
    try:
        f=np.full((576,960,3),30,np.uint8)
        r.bind(f,f,1.)
        monkeypatch.setattr(r,"region",lambda *args:[dict(text="생명력 900/900",x=3,y=2,w=70,h=9)])
        assert r.life_ratio(f,1.)==1. and r.life_boxes
        r.bind(f,f,1.1)
        assert not r.life_boxes
    finally:
        r.close()


def test_two_model_review_is_time_bound_motion_only_and_needs_both_checks(monkeypatch):
    from play_runtime import vision_field_access as access,vision_score_scene as sc
    from dataclasses import replace
    obs=access.FieldObserver()
    mask=(np.random.default_rng(12).random((219,320))>.97).astype(np.uint8)
    monkeypatch.setattr(obs,"score",lambda a:7.)
    monkeypatch.setattr(access,"context_score",lambda a:7.)
    monkeypatch.setattr(access,"stability_score",lambda a:7.)
    monkeypatch.setattr(access,"screen_scores",lambda a:(7.,)*3)
    monkeypatch.setattr(access,"joint_evidence",lambda f,a:(7.,)*6)
    monkeypatch.setattr(access,"layout_score",lambda a:7.)
    first=["field",6.]
    second=[6.]
    monkeypatch.setattr(access,"classify_screen",lambda a:tuple(first))
    monkeypatch.setattr(access,"focus_margin",lambda a,r:second[0])
    def read(i,stamp=None):
        f=np.full((576,960,3),9,np.uint8)
        f[371:374,:186]=20
        f[454:457,:186]=20
        for x in (31,40,49):f[431:439,x:x+2]=157
        f[52:96,422:471]=i*9
        monkeypatch.setattr(access,"map_signature",lambda a:np.roll(mask,i,axis=1))
        view=Scene("field",frame=f,surface=f.copy(),inventory_closed=True,life=1.,
                   signals=("life_confirmed","tab_map_visible"),measured_hud=(22,426,85,444),
                   bars=((428,233,32),),targets=(Target("ring",(200,233)),))
        return obs.read(view,"Map:1",i*.42 if stamp is None else stamp,atlas=True)
    assert all(sc.world_scope(read(i))[0]=="none" for i in range(1,5))
    valid=read(5)
    assert sc.world_scope(valid)[0]=="keyboard_motion"
    assert sc.world_scope(replace(valid,measured_hud=()))[0]=="none"
    choices=guided_options(valid,{"move_left":"","mouse_right":"Ice_Shot","flask":""})
    assert len(choices)>1 and all(not o.point and all(k.startswith("move_")for k in o.keys)for o in choices)
    second[0]=-5.
    assert sc.world_scope(read(6))[0]=="none"
    second[0]=7.
    assert sc.world_scope(read(7))[0]=="none"
    first[0]="inventory"
    assert all(sc.world_scope(read(i))[0]=="none"for i in range(8,15))
    first[0]="field"
    assert all(sc.world_scope(read(i))[0]=="none"for i in range(15,19))
    assert sc.world_scope(read(19,15.))[0]=="none"


def test_screen_review_bundle_is_present_and_refuses_missing_or_invalid_data(monkeypatch):
    from play_runtime import vision_field_access as access
    view=np.zeros((576,960,3),np.uint8)
    assert access.classify_screen(view) is not None
    assert access.focus_margin(view,(20,430,95,444)) is not None
    assert access.focus_margin(view,(-2,30,92,40)) is None
    monkeypatch.setattr(access,"_review_weights",lambda group:None)
    assert access.focus_margin(view,(20,430,95,445)) is None
    assert access.classify_screen(view) is None


def test_field_capture_reviews_the_scene_and_the_region_before_every_control(tmp_path,monkeypatch):
    from play_runtime import vision_field_access as access,vision_score_scene as sc
    from play_runtime.vision_score_run import ScoreRun
    run=ScoreRun(tmp_path)
    frame=np.full((576,960,3),44,np.uint8)
    native=np.full((1152,1920,3),44,np.uint8)
    observed=Scene('field',life=1.,inventory_closed=True,signals=("life_confirmed","tab_map_visible"),
                   measured_hud=(20,435,97,445))
    monkeypatch.setattr(run.reader,"read",lambda *args,**kw:observed)
    monkeypatch.setattr("play_runtime.demo_recording._panel_hud",lambda f:True)
    calls=[]
    result=[("field",6.),6.]
    monkeypatch.setattr(access,"classify_screen",lambda a:calls.append("screen") or result[0])
    monkeypatch.setattr(access,"focus_margin",lambda a,r:calls.append("local") or result[1])
    try:
        def take(t):
            return run.observe_choices(frame,"combat","MapA:3",(1,1),True,t,native,verify_movement=True)
        assert len(guided_options(take(1.),{"move_left":""}))>1
        result[0]=("inventory",7.)
        assert guided_options(take(2.),{"move_left":""})==[Option("wait")]
        result[:]=[("field",5.),-5.]
        assert guided_options(take(3.),{"move_left":""})==[Option("wait")]
        result[:]=[None,5.]
        assert guided_options(take(4.),{"move_left":""})==[Option("wait")]
        assert calls==["screen","local"]*4
    finally:
        run.close()


def test_scene_review_uses_calibrated_confidence_only_after_independent_consent(monkeypatch):
    from play_runtime import vision_field_access as va
    frame=np.zeros((96,160,11),np.uint8)
    outline=[1.85]
    monkeypatch.setattr(va,"layout_score",lambda a:outline[0])
    details={}
    approval=lambda a,b,field,group:va.reviewed_field(frame,field,group,("field",a),b,details)
    regional=(6.,5.,4.)
    joint=(2.,3.,5.,3.,6.,7.)
    assert approval(2.2,4.8,regional,joint)
    assert details["review_confidence"]>=va.MIN_FIELD_LOGIT
    assert not approval(2.2,.1,regional,joint)
    assert not approval(-1.,5.,regional,joint)
    assert not approval(5.,5.,(-.1,4.,6.),joint)
    assert not approval(2.2,4.8,regional,(-2.,3.,6.,4.,-.5,6.))
    assert not va.reviewed_field(frame,regional,joint,("inventory",5.),6.,details)
    outline[0]=-.6
    assert not approval(6.,5.,regional,joint)
    outline[0]=.01
    assert not approval(.04,3.,(.1,.1,.1),(.1,)*6)
    outline[0]=6.
    monkeypatch.setattr(va,"_review_calibration",lambda:None)
    assert not approval(6.,5.,regional,joint)


def test_confirmation_shape_distinguishes_a_single_ledge_from_two_controls():
    from play_runtime import vision_score_scene as sc
    f=np.full((576,960,3),8,np.uint8)
    for x in (380,510):
        f[292:294,x:x+70]=134
        f[310:312,x:x+70]=134
    assert sc._confirmation_visible(f)
    assert sc._confirmation_shape(f)=="controls"
    f[310:312,375:585]=134
    assert sc._confirmation_visible(f)
    assert sc._confirmation_shape(f)=="band"
    center_label=f.copy()
    center_label[296:304,470:492]=218
    assert sc._confirmation_shape(center_label)=="controls"
    f[296:304,409:421]=216
    f[296:304,535:548]=216
    assert sc._confirmation_shape(f)=="controls"
    assert sc._confirmation_shape(f[:14])=="controls"


def test_unresolved_center_band_requires_full_scene_review_and_still_blocks_mouse(monkeypatch):
    from play_runtime import vision_field_access as va, vision_score_scene as sc
    from dataclasses import replace
    obs=va.FieldObserver()
    mask=(np.random.default_rng(121).random((219,320))>.97).astype(np.uint8)
    monkeypatch.setattr(obs,"score",lambda a:7.)
    monkeypatch.setattr(va,"context_score",lambda a:7.)
    monkeypatch.setattr(va,"stability_score",lambda a:7.)
    monkeypatch.setattr(va,"screen_scores",lambda a:(7.,)*3)
    monkeypatch.setattr(va,"joint_evidence",lambda f,a:(7.,)*6)
    monkeypatch.setattr(va,"layout_score",lambda a:7.)
    def read(i,strong=False):
        f=np.full((576,960,3),8,np.uint8)
        for x in (380,510):
            f[292:294,x:x+70]=134
            f[310:312,x:x+70]=134
        if not strong:
            f[310:312,375:585]=134
        f[53:80,412:466]=i*14
        monkeypatch.setattr(va,"map_signature",lambda a:np.roll(mask,i,axis=1))
        view=Scene("field",frame=f,surface=f.copy(),inventory_closed=True,life=1.,
                   signals=("life_confirmed","tab_map_visible"),measured_hud=(22,426,93,444),
                   field_review=(("field",6.),6.),bars=((426,198,30),))
        return obs.read(view,"Map:1",i*.37,atlas=True)
    bound={"move_right":"","mouse_right":"Ice_Shot","flask":""}
    assert all(guided_options(read(i),bound)==[Option("wait")]for i in range(1,5))
    valid=read(5)
    choices=guided_options(valid,bound)
    assert len(choices)>1
    assert all(not o.point and not set(o.keys)-{"move_right"} for o in choices)
    assert guided_options(replace(valid,field_review=(("inventory",5.),6.)),bound)==[Option("wait")]
    assert guided_options(read(6,True),bound)==[Option("wait")]
    assert guided_options(read(7),bound)==[Option("wait")]


def test_motion_review_uses_two_reviewer_medians_and_retains_hard_interlocks(monkeypatch):
    from play_runtime import vision_field_access as va
    op=va.motion_consensus
    view=(("field",3.5),3.1)
    js=(4.,3.9,1.2,4.,-3.6,3.5)
    assert op(view,js,{})
    assert op(view,js[2::-1]+js[:2:-1],{})
    assert not op((("inventory",6.),5.),js,{})
    assert not op((("field",5.),-.1),js,{})
    assert not op(view,(.2,.1,-.1,.3,-.1,.2),{})
    assert not op(view,(4.,3.9,float("nan"),4.,-3.6,3.5),{})
    assert not op(None,js,{})
    monkeypatch.setattr(va,"_motion_consensus_weights",lambda:None)
    assert not op(view,js,{})


def test_field_heads_work_on_the_same_read_only_frame_before_merging(monkeypatch):
    import threading
    from play_runtime import vision_field_access as va
    barrier=threading.Barrier(2,timeout=2.)
    seen=[]
    def probe(f):
        seen.append((threading.get_ident(),int(f[7,8,0])))
        barrier.wait()
        return 5.
    def full(f):
        value=probe(f)
        return (value,)*3
    monkeypatch.setattr(va,"screen_scores",full)
    monkeypatch.setattr(va,"context_score",lambda a:3.)
    monkeypatch.setattr(va,"stability_score",lambda a:4.)
    view=np.full((96,160,7),73,np.uint8)
    view.setflags(write=False)
    scores,wide=va.parallel_scores(view,probe)
    assert scores==(5.,3.,4.) and wide==(5.,5.,5.)
    assert len(set(a for a,b in seen))==2 and all(b==73 for a,b in seen)


def test_field_approval_uses_a_single_calibrated_verdict_on_registered_views_only(monkeypatch):
    from play_runtime import vision_field_access as va,vision_score_scene as sc
    from dataclasses import replace
    observer=va.FieldObserver()
    walls=(np.random.default_rng(743).random((219,320))>.97).astype(np.uint8)
    monkeypatch.setattr(observer,"score",lambda a:1.9)
    monkeypatch.setattr(va,"context_score",lambda a:2.)
    monkeypatch.setattr(va,"stability_score",lambda a:1.5)
    monkeypatch.setattr(va,"screen_scores",lambda a:(.3,-1.1,.1))
    monkeypatch.setattr(va,"joint_evidence",lambda f,a:(4.,2.,1.,4.,-3.,3.))
    def at(i,verdict=(("field",3.5),2.9)):
        frame=np.full((576,960,3),62,np.uint8)
        frame[150:185,315:362]=i*15
        monkeypatch.setattr(va,"map_signature",lambda f:np.roll(walls,i,axis=1))
        field=Scene("field",life=.95,inventory_closed=True,frame=frame,surface=frame.copy(),
                    signals=("life_confirmed","tab_map_visible"),field_review=verdict,
                    bars=((424,191,29),),targets=(Target("ring",(310,262)),))
        return observer.read(field,"AnyMap",.37*i,atlas=True)
    assert all(sc.world_scope(at(i))[0]=="none" for i in range(1,5))
    verified=at(5)
    assert sc.world_scope(verified)[0]=="keyboard_motion"
    options=guided_options(verified,{"move_right":"","move_up":"","mouse_right":"Ice_Shot"})
    assert len(options)>1 and all(not o.point and not set(o.keys)-{"move_up","move_right"}for o in options)
    assert sc.world_scope(replace(verified,inventory_closed=False))[0]=="none"
    assert sc.world_scope(at(6,(("inventory",6.),4.)))[0]=="none"
    assert sc.world_scope(at(7))[0]=="none"
    monkeypatch.setattr(va,"registered_view",lambda *args:True)
    observer=va.FieldObserver()
    for i in range(1,5):
        assert sc.world_scope(at(i,()))[0]=="none"
    assert sc.world_scope(at(5))[0]=="none"
    assert all(sc.world_scope(at(i))[0]=="none"for i in (6,7,8))
    assert sc.world_scope(at(9))[0]=="keyboard_motion"


def test_live_verifier_uses_same_consensus_on_hud_and_uncovered_frames(monkeypatch):
    from play_runtime import vision_field_access as va,vision_score_scene as sc
    observer=va.FieldObserver()
    mask=(np.random.default_rng(442).random((219,320))>.97).astype(np.uint8)
    monkeypatch.setattr(observer,"score",lambda a:3.)
    monkeypatch.setattr(va,"context_score",lambda a:4.)
    monkeypatch.setattr(va,"stability_score",lambda a:2.)
    monkeypatch.setattr(va,"screen_scores",lambda a:(1.,-2.,.2))
    monkeypatch.setattr(va,"joint_evidence",lambda f,a:(-2.,1.6,3.,4.,3.,-2.))
    def read(i,secondary=4.4):
        f=np.full((576,960,3),9,np.uint8)
        f[371:374,:186]=20
        f[454:457,:186]=20
        for x in (31,40,49):
            f[431:439,x:x+2]=157
        f[53:80,412:466]=i*11
        monkeypatch.setattr(va,"map_signature",lambda a:np.roll(mask,i,axis=1))
        scene=Scene("field",frame=f,surface=f.copy(),life=1.,signals=("life_confirmed","tab_map_visible"),
                    measured_hud=(21,428,90,442),field_review=(("field",3.5),secondary),
                    inventory_closed=True,bars=((423,200,34),))
        return observer.read(scene,"Map:9",.45*i,atlas=True)
    assert all(sc.world_scope(read(i))[0]=="none"for i in range(1,5))
    valid=read(5)
    assert sc.world_scope(valid)[0]=="keyboard_motion"
    choices=guided_options(valid,{"move_left":"","mouse_right":"Ice_Shot"})
    assert len(choices)>1 and not any(op.point for op in choices)
    assert sc.world_scope(read(6,.5))[0]=="none"
    assert sc.world_scope(read(7))[0]=="none"


def test_unaligned_texture_cannot_be_a_modal_frame():
    from play_runtime.vision_score_scene import _covered_world
    frame = np.full((576, 960, 3), 18, np.uint8)
    for y in (200, 320):
        frame[y:y+2, 211:482:2] = 35
        frame[y:y+2, 212:482:2] = 5
    assert not _covered_world(frame)


def test_partial_sides_still_protect_a_layered_panel():
    from play_runtime.vision_score_scene import world_input_block
    f=np.full((576,960,3),9,np.uint8)
    f[95:130,234:488]=np.linspace(9,46,35,dtype=np.uint8)[:,None,None]
    f[303:338,234:488]=np.linspace(46,9,35,dtype=np.uint8)[:,None,None]
    f[130:303,:,:]=np.r_[np.linspace(9,31,86),np.linspace(31,9,87)][:,None,None]
    f[130:262,233]=f[130:262,488]=82
    view=Scene("field",inventory_closed=True,life=1.,signals=("life_confirmed",),frame=f)
    assert world_input_block(view)


@pytest.mark.parametrize("intensity",[182,75,39])
@pytest.mark.parametrize("text",["Continue","OK",""])
def test_dark_overlay_with_text_and_faint_sides_still_blocks_field_input(intensity,text):
    import cv2
    from play_runtime.vision_score_scene import world_input_block
    frame=np.full((576,960,3),42,np.uint8)
    frame[165:326]=12
    cv2.putText(frame,text,(330,260),cv2.FONT_HERSHEY_SIMPLEX,.64,(intensity,)*3,1)
    view=Scene("field",life=1.,signals=("life_confirmed",),inventory_closed=True,frame=frame)
    assert world_input_block(view)
    assert guided_options(view,{"move_left":"a"})==[Option("wait")]


def test_overtextured_ground_is_not_an_inventory_grid():
    from play_runtime.vision_score_scene import _has_inventory_grid_frame
    frame = np.full((576, 960, 3), 18, np.uint8)
    frame[315:465, 650:952:2] = 38
    for y in (321, 349, 377, 405, 433, 461):
        frame[y, 650:952] = 63
    assert not _has_inventory_grid_frame(frame)


def test_semantic_action_count_does_not_depend_on_duplicated_detections():
    goal = Target("device", (450, 200))
    scene = Scene("hideout", (goal, goal), inventory_closed=True)
    clicks = [c for c in guided_options(scene, {}) if c.kind == "click"]
    assert len(clicks) == 1 and clicks[0].label == "device"


def test_waystone_and_activation_are_bound_to_verifiable_panel_state(monkeypatch):
    from play_runtime import vision_score_scene as scene_module
    from play_runtime import vision_atlas_mapping
    point = (669, 336)
    frame = np.zeros((576, 960, 3), np.uint8)
    scene = Scene("atlas", (Target("stone", point),), signals=("atlas", "selected", "slot_empty"))
    reader = scene_module.Reader()
    reader.bind(frame, frame, 1.)
    monkeypatch.setattr(scene_module, "_is_inventory_panel_open", lambda f: True)
    monkeypatch.setattr(scene_module, "_has_inventory_grid_frame", lambda f: True)
    monkeypatch.setattr(scene_module, "_bag_occupied_cells", lambda f: ())
    monkeypatch.setattr(vision_atlas_mapping, "scan_inventory_slots_summary",
                        lambda *a, **kw: {"inventory_open": True, "safe_loot_points": ((669/960, 336/576),)})
    monkeypatch.setattr(reader, "item_tier", lambda *a: 1)
    assert reader.transfer_permits(scene, point) == (point,)
    assert reader.transfer_permits(scene, (100, 100)) == ()
    monkeypatch.setattr(reader, "item_tier", lambda *a: 0)
    assert reader.transfer_permits(scene, point) == ()
    no_slot = Scene("atlas", (Target("activate", (415, 374)),), signals=("atlas", "slot_empty"))
    assert not any(o.kind == "click" for o in guided_options(no_slot, {}))


def test_no_label_cannot_be_reinterpreted_as_an_input():
    from play_runtime.vision_session import _score_ui
    calls = []
    action = Option("transfer", point=(700, 328))
    assert not _score_ui(SimpleNamespace(action=action, screen="atlas"), {"client": (0, 0, 960, 576)},
                         lambda: Scene("atlas"), lambda *args: calls.append(args))
    assert calls == []


@pytest.mark.parametrize("reason", ["vetoed", "skipped", "dropped", "stale", "interrupted", "redirected"])
def test_rejected_hover_is_never_an_accepted_action(reason):
    from play_runtime.vision_session import _score_ui
    item = Target("unread", (671, 330))
    scene = Scene("atlas", (item,))
    offer = SimpleNamespace(action=Option("hover", point=item.point, label=item.name), screen=scene.screen)
    assert not _score_ui(offer, {"client": (0, 0, 960, 576)}, lambda: scene,
                         lambda *args: {"ok": True, reason: "refused"})


def test_mouse_bound_preparation_requires_visible_cursor_outside_gear():
    from dataclasses import replace
    scene = Scene("field", inventory_closed=True, cursor=(478, 263))
    bound = {"skill_2": "Ice-Tipped_Arrows"}
    assert Option("play", ("skill_2",), point=scene.cursor, label="preparation") in guided_options(scene, bound)
    for cursor in (None, (798, 222), (981, 47)):
        assert guided_options(replace(scene, cursor=cursor), bound) == [Option("wait")]


@pytest.mark.parametrize("flag", [True, 2])
def test_saved_checkpoint_flag_never_authorizes_unverified_legacy_actions(tmp_path, flag):
    from play_runtime.vision_score_policy import ScorePolicy
    from play_runtime.vision_score_run import ScoreRun
    from play_runtime.vision_score_scene import ACTION_DIM, STATE_DIM
    folder = tmp_path / "score_rl"
    folder.mkdir()
    prior = ScorePolicy(folder, STATE_DIM, ACTION_DIM)
    x = np.ones(STATE_DIM, np.float32)
    a = np.zeros(ACTION_DIM, np.float32)
    a[2] = 1.
    prior.update(x, a, 1., x, np.stack([a, a]))
    prior.save()
    with np.load(prior.path, allow_pickle=False) as pack:
        data = dict(pack)
    data["guided_replay"] = flag
    np.savez_compressed(prior.path, **data)
    run = ScoreRun(tmp_path)
    try:
        assert not run.policy.replay
        np.testing.assert_array_equal(run.policy.weights, prior.weights)
        assert run.policy.updates == prior.updates
    finally:
        run.close()


def test_unreleased_skill_key_prevents_restart_without_any_mouse_button(tmp_path, monkeypatch):
    from play_runtime import vision_session as session
    flag = tmp_path / "guided_release_failed.flag"
    flag.write_text("vk:81,17", encoding="ascii")
    down = {81}
    monkeypatch.setattr(session.demo, "_down", lambda code: code in down)
    with pytest.raises(session._Stop) as err:
        session._check_pending_releases(flag)
    assert err.value.code == "emergency_stop" and flag.exists()
    down.clear()
    session._check_pending_releases(flag)
    assert not flag.exists()


@pytest.mark.parametrize("size",[(38,67),(710,1936)])
def test_sparse_components_keep_native_points_counts_and_boundaries(size):
    import cv2
    from play_runtime.vision_score_scene import _row_stats
    rng=np.random.default_rng(341)
    for density in (0.,.0003,.25):
        mask=(rng.random(size)<density).astype(np.uint8)*255
        mask[:3,1:15]=255
        mask[4:6,2:19]=255
        mask[-1,-2:]=255
        mask[size[0]//2,:6]=255
        expected=cv2.connectedComponentsWithStats(mask)[2][1:]
        assert sorted(map(tuple,_row_stats(mask)))==sorted(map(tuple,expected))
    assert len(_row_stats(np.zeros(size,np.uint8)))==0


@pytest.mark.parametrize("size",[(1920,1013),(2560,1351)])
@pytest.mark.parametrize("fraction",[.32,.96])
def test_paired_shield_edges_recover_the_red_fill_without_counting_the_shield_as_life(size,fraction):
    from play_runtime.vision_score_scene import overhead_bars
    w,h=size
    frame=np.full((h,w,3),22,np.uint8)
    width=round(h*70/1351)
    gap=round(h*3/1351)
    x,y=w//2,h//3
    for i,kind in enumerate(("real","empty","one_side","broken","long","reversed","separate")):
        cy=y+40*i
        length=width*2 if kind=="long" else width
        frame[cy-gap:cy+gap+1,x:x+length]=(70,73,63)
        frame[cy-gap,x:x+length]=(145,156,143)
        if kind!="one_side":
            frame[cy+gap,x:x+length]=(134,142,131)
        fill=round(fraction*length)
        if kind=="reversed":
            frame[cy:cy+2,x+length//2:x+length]=(80,84,151)
        elif kind=="broken":
            frame[cy:cy+2,x:x+length:2]=(80,84,151)
        elif kind=="separate":
            frame[cy:cy+2,x:x+19]=(80,84,151)
            frame[cy:cy+2,x+29:x+31]=(80,84,151)
        elif kind!="empty":
            frame[cy:cy+2,x:x+fill]=(80,84,151)
    bars=overhead_bars(frame)
    assert len(bars)==1
    px,py,life=bars[0]
    assert abs(px-round((x+width/2)*960/w))<=1 and abs(py-192)<=1
    assert abs(life-round(fraction*70))<=3


@pytest.mark.parametrize("size", [(960, 576), (1280, 720)])
def test_recorded_bars_offer_bounded_combat_and_reject_fire_and_panel(size):
    import cv2
    from play_runtime.vision_score_scene import overhead_bars
    frame = np.full((576, 960, 3), 88, np.uint8)
    frame[151:160, 390:423] = (18, 18, 35)
    frame[154:157, 392:409] = (34, 32, 121)
    frame[204:207, 381:409] = (60, 145, 231)
    frame[232:235, 350:405] = (10, 30, 170)
    frame = cv2.resize(frame, size, interpolation=cv2.INTER_LINEAR)
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    assert ok
    bars = overhead_bars(cv2.imdecode(jpeg, cv2.IMREAD_COLOR))
    assert len(bars) == 1
    x, y, _ = bars[0]
    assert abs(x - 407) <= 3 and abs(y - 155) <= 2
    combat = Scene("field", inventory_closed=True, bars=bars)
    assert any("mouse_right" in c.keys for c in guided_options(combat, {"mouse_right": "Ice_Shot"}))
    assert not any("mouse_right" in c.keys for c in guided_options(Scene("field", inventory_closed=True),
                                                               {"mouse_right": "Ice_Shot"}))


def test_partial_recording_mask_keeps_visible_hud_evidence(monkeypatch):
    from play_runtime import demo_recording
    monkeypatch.setattr(demo_recording, "_textured_globe", lambda *a: True)
    image = np.zeros((576, 960, 3), np.uint8)
    image[560:565, 438:652] = 94
    assert demo_recording._panel_hud(image)
    image[560:565, :592] = 0
    assert not demo_recording._panel_hud(image)
    image[:] = 0
    assert not demo_recording._panel_hud(image)


@pytest.mark.parametrize("x",[450,720])
def test_ranged_hold_requires_continuous_unique_enemy_under_the_aim(monkeypatch,x):
    from play_runtime import vision_score_scene as sc
    frame=np.zeros((576,960,3),np.uint8)
    controls={"move_up":"w","mouse_right":"Ice_Shot"}
    reader=sc.Reader()
    def view(t,*bars):
        reader.bind(frame,frame,t)
        scene=Scene("field",bars=bars,inventory_closed=True)
        monkeypatch.setattr(reader,"_read_scene",lambda *a,**kw:scene)
        seen=reader.read(frame,"field","",None,True,False)
        assert seen.bars==bars
        return seen
    try:
        start=view(1.,(x,160,61))
        held=next(o for o in guided_options(start,controls) if o.keys==("move_up","mouse_right"))
        def present(t,*bars):
            return sc.guided_action_present(held,"field",view(t,*bars),controls)
        assert present(1.14,(x+4,164,49))
        assert present(1.14,(x+4,164,49))
        assert present(1.21,(x+7,167,36))
        assert not present(1.3,(x+4,164,29),(x+2,155,60))
        assert not present(1.35)
        assert not present(1.43,(x+5,164,40))
        assert not present(1.5,(x+10,206,40))
        assert not present(2.6,(x+4,164,20))
    finally:
        reader.close()


def test_projected_ranged_aim_stays_on_ray_inside_safe_world_area():
    scene = Scene("field", inventory_closed=True, bars=((715,175,32),), inventory_left=580)
    opts = guided_options(scene, {"mouse_right":"Ice_Shot"})
    aim = next(c for c in opts if "mouse_right" in c.keys)
    assert 480 < aim.point[0] < scene.inventory_left
    assert abs(aim.point[1] - 245 - (199-245)*(aim.point[0]-480)/(715-480)) < 1


def test_key_permission_uses_the_selected_binding_not_a_worker_parameter():
    from play_runtime.vision_session import _guided_key
    bindings = {87:"move_up", 70:"skill_3", 81:"skill_4", 32:"dodge"}
    assert _guided_key(Option("play", ("move_up", "skill_3"), (480,210)), bindings) == "F"
    assert _guided_key(Option("play", ("move_up",)), bindings) is None
    assert _guided_key(Option("play", ("dodge",), (480,210)), bindings) == "Space"
    assert _guided_key(Option("panel", label="open_tab_map"), {9: "open_tab_map"}) == "tab"
    assert _guided_key(Option("panel", label="open_tab_map"), {}) is None
    assert _guided_key(Option("panel", label="open_market"), bindings) is None


def test_guided_flask_uses_actual_active_binding_and_cannot_claim_different_key():
    from play_runtime.vision_session import _play_bindings, _guided_key, _sent_command_labels
    from tests.test_vision_session import _CONFIG
    text = "[ACTION_KEYS]\nuse_flask_in_slot1=49\n" + _CONFIG + "use_flask_in_slot1=51\nopen_map=9\n"
    bindings, slots = _play_bindings(text)
    flask = Option("play", ("flask",))
    assert _guided_key(flask, bindings) == "3"
    assert _guided_key(flask, {}) is None
    assert _sent_command_labels("press_key", {"keys":"3"}, flask, bindings) == ["flask"]
    assert _sent_command_labels("press_key", {"keys":"1"}, flask, bindings) != ["flask"]
    assert _guided_key(Option("panel", label="open_tab_map"), bindings) == "tab"


def test_pending_shutdown_waits_for_previous_worker(tmp_path):
    from play_runtime import vision_session as session
    from unittest.mock import Mock
    proc = SimpleNamespace(pid=100, poll=lambda: None, wait=Mock(return_value=0))
    owner = SimpleNamespace(worker=proc, stop=Mock(), close_children=Mock())
    flag = tmp_path / "guided_release_failed.flag"
    def shutdown(command):
        assert command == "shutdown"
        flag.write_text("vk:81", encoding="ascii")
        return {"pendingReleases": 1}
    bot = SimpleNamespace(WORKER_FILE=tmp_path / "worker.json", call_worker=shutdown)
    with pytest.raises(session._Stop):
        session._shutdown(owner, bot, lambda path: {"pid": 100})
    proc.wait.assert_called_once()
    assert flag.exists()


def test_no_release_receipt_still_checks_bound_keys_at_start(tmp_path, monkeypatch):
    from play_runtime import vision_session as session
    monkeypatch.setattr(session.demo, "_down", lambda code: code == 70)
    with pytest.raises(session._Stop) as err:
        session._check_pending_releases(tmp_path / "never_created.flag", {70: "skill_4"})
    assert err.value.code == "emergency_stop"


def test_shutdown_finishes_cleanup_on_release_receipt_write_failure(tmp_path, monkeypatch):
    import subprocess
    from unittest.mock import Mock
    from pathlib import Path
    from play_runtime import vision_session as session
    proc = SimpleNamespace(pid=109, poll=lambda: None, terminate=Mock(),
                           wait=Mock(side_effect=[subprocess.TimeoutExpired("worker", 2), 0]))
    owner = SimpleNamespace(worker=proc, stop=Mock(), close_children=Mock(), guided_only=True)
    bot = SimpleNamespace(WORKER_FILE=tmp_path / "worker.json", call_worker=Mock(return_value={}))
    monkeypatch.setattr(Path, "write_text", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        session._shutdown(owner, bot, lambda _: {"pid": 109})
    proc.terminate.assert_called_once()
    assert proc.wait.call_count == 2
