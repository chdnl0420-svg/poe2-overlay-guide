import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def test_open_uses_only_unambiguous_options_binding():
    from play_runtime.input_options import options_key
    cfg = "[GENERAL]\nuser_input_mode=mouse_and_keyboard\nlast_selected_KBM_input_mode=mouse_and_keyboard\n[ACTION_KEYS]\nopen_options=79\n"
    assert options_key(cfg) == "O"
    for bad in (cfg + "use_bound_skill1=79\n",cfg.replace("79","27"), cfg.replace("79","79 2"),
                cfg.replace("79","13"),cfg.replace("open_options","use_bound_skill1"),cfg+"open_options=82\n"):
        assert options_key(bad) is None


def test_settings_method_is_one_shot_and_requires_confirmed_fresh_intent(monkeypatch):
    from play_runtime import input_options
    monkeypatch.setattr(input_options, "game_identity", lambda: (112,234,44000.))
    fake = SimpleNamespace(_job=None, _closing=False, _recording=False, _cancel=Mock(), block_play=lambda:False,
                           _consume_mcp_request=Mock(return_value=True), _launch=Mock(), _reset_cancel=Mock())
    payload = dict(confirmed=True, request_id="a"*32, step="open", issued_at=time.time())
    for changes in (dict(confirmed=1),dict(issued_at=1),dict(request_id=""),dict(step="click"),dict(x=3)):
        assert "error" in input_options.request(fake,dict(payload,**changes))
    fake._job = "vision_play"
    assert "error" in input_options.request(fake,payload)
    fake._job = None
    fake._launch.assert_not_called()
    assert input_options.request(fake,payload)["accepted"]
    fake._launch.assert_called_once()
    fake._consume_mcp_request.return_value = False
    assert "error" in input_options.request(fake,payload)


def test_only_options_key_when_world_and_no_ui(monkeypatch):
    import numpy as np
    from play_runtime import input_options as setup, vision_score_scene as scene
    frame = np.zeros((576, 960, 3), np.uint8)
    monkeypatch.setattr(setup.demo, "_panel_hud", lambda a:True)
    monkeypatch.setattr(setup.demo, "_chat", lambda a:False)
    monkeypatch.setattr(setup.demo, "_pause_menu", lambda a:False)
    assert setup.can_open(frame)
    for module, name in ((scene, "_covered_world"),(scene, "_confirmation_visible"),
                         (scene, "_is_inventory_panel_open"),(setup.demo, "_chat"),(setup.demo, "_pause_menu")):
        with monkeypatch.context() as m:
            m.setattr(module, name, lambda a:True)
            assert not setup.can_open(frame)
    monkeypatch.setattr(setup.demo, "_panel_hud", lambda a:False)
    assert not setup.can_open(frame)


def test_rejects_user_input_new_stop_and_other_session(tmp_path):
    from play_runtime.input_options import verified_worker
    session = SimpleNamespace(worker=SimpleNamespace(pid=22, poll=lambda:None))
    current = dict(ok=True, pid=22, emergencyStopped=False, userInputSeq=4, userMouseTouchSeq=7)
    assert verified_worker(session, current, None) == (4,7)
    for update in (dict(pid=23), dict(emergencyStopped=True), dict(userInputSeq=5), dict(userMouseTouchSeq=8),
                   dict(nativeFatal=True),dict(pendingReleases=1),dict(ok=False)):
        with pytest.raises(RuntimeError):
            verified_worker(session,dict(current,**update),(4,7))


def test_settings_never_clear_nonempty_or_new_stop_file(tmp_path):
    from play_runtime.input_options import prepare_flags
    from play_runtime.demo_recording import _flags
    flag = tmp_path / "reflex_stop.flag"
    flag.write_text("EMERGENCY")
    with pytest.raises(RuntimeError):
        prepare_flags((flag,), _flags((flag,)))
    assert flag.read_text() == "EMERGENCY"
    flag.write_bytes(b"")
    with pytest.raises(RuntimeError):
        prepare_flags((flag,), [None])
    assert flag.exists()
    prepare_flags((flag,), _flags((flag,)))
    assert not flag.exists()


def test_stop_appearing_at_claim_is_preserved(tmp_path, monkeypatch):
    from play_runtime import input_options as setup
    f = tmp_path / "reflex_stop.flag"
    f.touch()
    initial = setup.demo._flags((f,))
    rename = type(f).rename
    def signal(path, dest):
        if path == f:
            f.write_bytes(b"EMERGENCY")
        return rename(path, dest)
    monkeypatch.setattr(type(f), "rename", signal)
    with pytest.raises(RuntimeError):
        setup.prepare_flags((f,), initial)
    assert f.read_bytes() == b"EMERGENCY"


def test_guide_can_return_focus_only_to_the_original_poe2_target(monkeypatch):
    from play_runtime import input_options as options, vision_session as vs, controller
    import threading
    target = (112, 234, 44000.)
    current = [None]
    foreground = [False]
    monkeypatch.setattr(options.demo, "_foreground_game", lambda: current[0])
    monkeypatch.setattr(options.demo, "physical_esc_triggered", lambda: False)
    monkeypatch.setattr(options.demo, "_last_input_tick", lambda: 91)
    monkeypatch.setattr(vs, "_guide_foreground", lambda: foreground[0])
    monkeypatch.setattr(vs, "_desktop_idle_seconds", lambda: 6.)
    monkeypatch.setattr(controller, "game_target", lambda:target[:2])
    focus = Mock(return_value=True)
    monkeypatch.setattr(vs, "_activate_game", focus)
    cancel = threading.Event()
    assert not options.ensure_foreground(target, cancel, 91)
    focus.assert_not_called()
    foreground[0] = True
    assert not options.ensure_foreground(target, cancel, 90)
    cancel.set()
    assert not options.ensure_foreground(target, cancel, 91)
    cancel.clear()
    focus.assert_not_called()
    focus.side_effect = lambda *a, **kw: current.__setitem__(0,target) or True
    assert options.ensure_foreground(target, cancel, 91)
    focus.assert_called_once()
    assert options.ensure_foreground(target, cancel, 91)
    assert not options.ensure_foreground((112,234,44001.), cancel, 91)
    focus.assert_called_once()


def test_focus_only_has_no_settings_key_or_mouse_dispatch(monkeypatch):
    from play_runtime import input_options as options, controller
    import threading
    target = (112, 234, 44000.)
    start = Mock()
    monkeypatch.setattr(controller, "Session", start)
    monkeypatch.setattr(options, "ensure_foreground", lambda *a:True)
    before = options.demo._flags((controller.bot.STOP_FLAG,))
    options.run_step("focus", threading.Event(), time.time(), 10, target, options.demo._flags(options._stop_flags()))
    start.assert_not_called()
    assert options.demo._flags((controller.bot.STOP_FLAG,)) == before


def test_stop_between_acceptance_and_option_job_does_not_get_retired(tmp_path, monkeypatch):
    from play_runtime import input_options as options, controller
    import threading
    pending = []
    target = (112, 234, 44000.)
    page = SimpleNamespace(_job=None, _closing=False, _recording=False, _cancel=threading.Event(),
        block_play=lambda:False, _consume_mcp_request=lambda _:True, _reset_cancel=lambda:None,
        _launch=lambda job, fn: pending.append(fn))
    monkeypatch.setattr(options, "game_identity", lambda: target)
    monkeypatch.setattr(options.demo, "_last_input_tick", lambda: 88)
    focus = Mock(return_value=False)
    monkeypatch.setattr(options, "ensure_foreground", focus)
    monkeypatch.setattr(controller.bot, "STOP_FLAG", tmp_path / "stop.flag")
    payload=dict(step="open", request_id="f"*32, confirmed=True, issued_at=time.time())
    assert options.request(page, payload)["accepted"]
    controller.bot.STOP_FLAG.touch()
    with pytest.raises(RuntimeError):
        pending.pop()()
    focus.assert_not_called()
    assert controller.bot.STOP_FLAG.exists()


def test_option_tab_requires_the_matching_options_title_and_tab_row():
    from play_runtime.input_options import input_tab
    def item(text, x, y=130):
        return dict(text=text, x=x, y=y, w=40, h=22)
    group = [item("그래픽", 206),item("인터페이스", 379),item("사운드", 486),item("입력", 575)]
    title = (225, 25, 420, 90)
    assert input_tab(title, group)==(595,141)
    for bad in (group[2:], group + [item("입력",515)], group[:-1]+[item("입력",60)],
                group[:-1]+[item("입력",590,300)], group[:-1]+[item("입력 설정",575)]):
        assert input_tab(title, bad) is None
    assert input_tab(None,group) is None


def test_option_click_requires_same_confirmed_control_after_approach():
    from play_runtime.input_options import click_tab
    first = (454,185)
    for value in (None,(456,190)):
        observe=Mock(side_effect=[(first,12.),(value,12.2)])
        send=Mock()
        with pytest.raises(RuntimeError):
            click_tab(observe,send)
        assert [x.args[0] for x in send.call_args_list]==["mouse_curve"]
    send=Mock()
    click_tab(Mock(side_effect=[(first,12.),(first,12.1)]),send)
    assert [x.args[0] for x in send.call_args_list]==["mouse_curve","click"]
    assert send.call_args.args[1]==dict(x=454,y=185,button="left",holdMs=40,aimed=True)


def test_fresh_tab_check_needs_unchanged_control_and_options_window():
    from play_runtime.input_options import same_control
    import numpy as np
    frame = np.random.default_rng(9).integers(0,250,(576,960,3),np.uint8)
    assert same_control(frame, frame.copy(), (305,54))
    opaque=frame.copy()
    opaque[:60,:200]=0
    assert not same_control(frame,opaque,(305,54))
    moved=frame.copy()
    moved[46:62,300:310]=0
    assert not same_control(frame,moved,(305,54))
    adjacent = frame.copy()
    adjacent[48:52,220:228]=0
    assert not same_control(frame,adjacent,(305,54))
    assert not same_control(frame,frame[1:],(305,54))
    menu = frame.copy()
    menu[411,199] ^= 1
    assert not same_control(frame,menu,(305,54))


def test_perception_key_excludes_world_animation_but_not_any_eligible_menu_pixel():
    import numpy as np
    from play_runtime.input_options import option_surface
    image = np.zeros((1351,2560,3),np.uint8)
    stored = option_surface(image)
    image[320,2190]=250
    image[1270,401]=170
    assert np.array_equal(option_surface(image),stored)
    image[1012,178]=255
    assert not np.array_equal(option_surface(image),stored)


def test_text_color_changes_do_not_shift_the_visible_wasd_glyph():
    from play_runtime.input_options import dropdown_item
    import numpy as np
    selector=(420,236,328,43)
    base=np.full((215,328,3),35,np.uint8)
    view=base.copy()
    view[42:129,2:-2]=10
    view[79:92,42:87]=218
    for y0 in (70,79):
        reader=Mock()
        reader.recognize_bgr.return_value=[dict(text="WASD",x=42,y=y0,w=45,h=13)]
        assert dropdown_item(base,view,selector,reader)==(484,321)


def test_option_reader_limits_work_to_the_options_panel_and_can_refresh_exact_pixels(monkeypatch):
    import numpy as np
    import ui_header_detector
    from play_runtime.input_options import locate_tab
    frame=np.zeros((1351,2560,3),np.uint8)
    widths=[]
    def headers(view):
        widths.append(view.shape[1])
        return SimpleNamespace(visible_panels=set(), scores={}, boxes={})
    monkeypatch.setattr(ui_header_detector,"detect_ui_headers",headers)
    assert locate_tab(frame,Mock()) is None
    assert 810 <= widths[0] <= 1000


def test_input_errors_report_step_and_age_not_raw_server_data():
    from play_runtime.input_options import input_error
    assert "mouse_curve" in input_error("mouse_curve","stale_observation",.281)
    assert "281" in input_error("mouse_curve","stale_observation",.281)
    assert "secret" not in input_error("click","exception with secret and filename",.03)


def test_dropdown_does_not_use_wasd_from_aim_or_cursor_help():
    from play_runtime.input_options import dropdown_item
    import numpy as np
    selector = (420,237,328,42)
    base=np.full((300,328,3),68,np.uint8)
    help_text=dict(x=18,y=108,w=220,h=16,text="WASD 사용 시에만 커서 대상")
    item=dict(x=32,y=82,w=54,h=16,text="WASD")
    reader=Mock()
    reader.recognize_bgr.return_value=[help_text, item]
    assert dropdown_item(base,base.copy(),selector,reader) is None
    opened=base.copy()
    opened[42:158,2:326]=9
    opened[82:98,32:86]=211
    reader.recognize_bgr.return_value=[help_text]
    assert dropdown_item(base,opened,selector,reader) is None
    reader.recognize_bgr.return_value=[help_text,item]
    assert dropdown_item(base,opened,selector,reader)==(479,327)
    assert dropdown_item(base,opened,selector,Mock(recognize_bgr=lambda *a:[item,dict(item,y=130)])) is None


def test_wasd_save_requires_an_uninterrupted_authorized_selection():
    from play_runtime.input_options import next_step
    prior=dict(step="wasd",target=(1,2,3),tick=43,config="old",until=120.)
    assert next_step("apply",prior,(1,2,3),43,"old",90)
    for changed in ({"step":"selector"},{"target":(2,3,4)},{"tick":42},{"config":"other"},{"until":70}):
        assert not next_step("apply",dict(prior,**changed),(1,2,3),43,"old",90)
    assert not next_step("apply",None,(1,2,3),43,"old",90)
    assert not next_step("wasd",None,(1,2,3),43,"old",90)
    assert not next_step("apply",dict(prior,step="apply"),(1,2,3),43,"old",90)


def test_save_button_must_be_in_the_actual_footer():
    from play_runtime.input_options import footer_controls
    boxes=[(70,987,213,37),(307,987,214,37),(544,987,213,37)]
    rows=[dict(text=t,x=x,y=1002,w=40,h=20)for t,x in zip(("저장","기본값","닫기"),(159,387,633))]
    assert footer_controls(rows,boxes)==((179,1012),(653,1012))
    assert footer_controls([dict(rows[0],x=20,y=400)]+rows[1:],boxes) is None
    assert footer_controls([rows[2],rows[1],dict(rows[0],x=630)],boxes) is None
    assert footer_controls(rows+rows[:1],boxes) is None
    dirty = [*rows[:2],dict(rows[2],text="취소")]
    assert footer_controls(dirty,boxes,dirty=True)==((179,1012),(653,1012))
    assert footer_controls(rows,boxes,dirty=True) is None
    assert footer_controls(dirty,boxes) is None


def test_mode_reading_requires_input_method_and_separates_keyboard_icon(monkeypatch):
    import numpy as np
    from play_runtime.input_options import _mode
    row=dict(text="입력 방식",x=8,y=12,w=65,h=17)
    glyph=dict(text="±i WASD",x=242,y=15,w=86,h=17)
    word=dict(text="WASD",x=4,y=6,w=51,h=14)
    frame=np.zeros((576,960,3),np.uint8)
    reader=Mock()
    reader.recognize_bgr.side_effect=[[row,glyph],[word]]
    assert _mode(frame,(250,100,210,41),reader)=="wasd"
    reader.recognize_bgr.side_effect=[[row,glyph],[dict(word,text="WASD 사용 시에만 커서 대상")]]
    assert _mode(frame,(250,100,210,41),reader) is None


def test_reuse_ocr_only_for_identical_region_and_scale_and_current_request():
    from play_runtime.input_options import OptionReader
    import numpy as np
    impl=Mock()
    impl.recognize_bgr.side_effect=lambda f,s:[dict(text=str(f.sum()))]
    reader=OptionReader(impl)
    a=np.zeros((30,100,3),np.uint8)
    assert reader.recognize_bgr(a,2.)==reader.recognize_bgr(a.copy(),2.)
    assert impl.recognize_bgr.call_count==1
    a[13,41,1]=1
    assert reader.recognize_bgr(a,2.)[0]["text"]=="1"
    reader.recognize_bgr(a,3.)
    assert impl.recognize_bgr.call_count==3
    OptionReader(impl).recognize_bgr(a,3.)
    assert impl.recognize_bgr.call_count==4


def test_reuse_header_only_when_all_detector_pixels_match(monkeypatch):
    from play_runtime import input_options as options
    import numpy as np
    hits=Mock(return_value=(100,15,162,44))
    monkeypatch.setattr(options, "settings_header", hits)
    frame=np.zeros((1351,811,3), np.uint8)
    reader=options.OptionReader(Mock())
    reader.header(frame)
    frame[500,40,1]=1
    reader.header(frame)
    assert hits.call_count==1
    frame[250,710,2]=1
    reader.header(frame)
    assert hits.call_count==2
    reader.header(frame[:900])
    assert hits.call_count==3


def test_recovery_can_only_return_unsaved_input_mode_to_current_disk_mode(monkeypatch):
    import numpy as np
    from play_runtime import input_options as setup
    img=np.zeros((576,960,3),np.uint8)
    title=(100,15,162,44)
    box=(161,90,124,25)
    footer=((79,415),(238,415))
    monkeypatch.setattr(setup,"settings_header",lambda *_:title)
    monkeypatch.setattr(setup,"_footer_and_selector",lambda *_:(box,footer,True))
    monkeypatch.setattr(setup,"_mode",lambda *_:"wasd")
    proof={}
    assert setup.setting_control(img,None,"restore_selector",None,proof)==(223,102)
    proof.update(step="restore_selector",target=(1,2,3),tick=1,config="old",until=110.)
    assert setup.next_step("restore_mouse",proof,(1,2,3),1,"old",80.)
    assert not setup.next_step("restore_mouse",None,(1,2,3),1,"old",80.)
    assert not setup.next_step("apply",proof,(1,2,3),1,"old",80.)
    assert setup.setting_control(img,None,"restore_mouse",None,{}) is None
    monkeypatch.setattr(setup,"_footer_and_selector",lambda *_:(box,footer,False))
    assert setup.setting_control(img,None,"restore_selector",None,{}) is None


@pytest.mark.parametrize("step", ["wasd","apply"])
def test_ui_steps_cannot_advance_with_a_forged_or_missing_selection(monkeypatch,step):
    from play_runtime import input_options as setup
    from play_runtime import guide_control
    assert step in guide_control.WASD_STEPS
    target=(1,2,3)
    monkeypatch.setattr(setup,"game_identity",lambda:target)
    monkeypatch.setattr(setup.demo,"_last_input_tick",lambda:1234)
    page=SimpleNamespace(_job=None,_closing=False,_recording=False,block_play=lambda:False,
                         _consume_mcp_request=lambda _:True,_launch=Mock(),_reset_cancel=Mock())
    payload=dict(step=step,request_id="a"*32,issued_at=time.time(),confirmed=True)
    assert "error" in setup.request(page,payload)
    assert "error" in setup.request(page,dict(payload,flow={"step":"wasd"}))
    page._launch.assert_not_called()


def test_selector_only_in_verified_input_menu_without_existing_unsaved_changes(monkeypatch):
    from play_runtime import input_options as setup
    import numpy as np
    img=np.zeros((576,960,3),np.uint8)
    monkeypatch.setattr(setup,"settings_header",lambda *_:(100,15,162,44))
    box=(161,90,124,25)
    footer=((79,415),(238,415))
    monkeypatch.setattr(setup,"_footer_and_selector",lambda *a:(box,footer,True))
    monkeypatch.setattr(setup,"_mode",lambda *a:"mouse")
    assert setup.setting_control(img,None,"selector",None,{}) is None
    monkeypatch.setattr(setup,"_footer_and_selector",lambda *a:(box,footer,False))
    record={}
    assert setup.setting_control(img,None,"selector",None,record)==(223,102)
    assert setup.setting_control(img,None,"apply",record,{}) is None
    monkeypatch.setattr(setup,"_mode",lambda *a:"wasd")
    assert setup.setting_control(img,None,"apply",record,{}) is None
    monkeypatch.setattr(setup,"_footer_and_selector",lambda *a:(box,footer,True))
    assert setup.setting_control(img,None,"apply",record,{})==footer[0]
    assert setup.setting_control(img,None,"apply",dict(record,field=(101,26,1,2)),{}) is None
    monkeypatch.setattr(setup,"_footer_and_selector",lambda *a:((161,90,124,24),footer,True))
    assert setup.setting_control(img,None,"apply",record,{})==footer[0]


def test_guide_click_must_match_immediate_native_release_receipt(monkeypatch):
    from play_runtime import input_options as options
    monkeypatch.setattr(options.demo,"_last_input_tick",lambda:251)
    assert options.click_receipt({"releasedAtTick":251,"clicks":1}) == 251
    for bad in (None,0,True,200,252):
        with pytest.raises(RuntimeError):
            options.click_receipt({"releasedAtTick":bad,"clicks":1})
    with pytest.raises(RuntimeError):
        options.click_receipt({"releasedAtTick":251,"clicks":0})


def test_pointer_proof_does_not_grant_a_click_or_save():
    from play_runtime.input_options import next_step
    original=dict(step="selector",target=(1,2,3),tick=43,config="old",until=120.)
    assert next_step("point_wasd",original,(1,2,3),43,"old",90)
    assert not next_step("point_wasd",original,(1,2,3),48,"old",90)
    assert not next_step("wasd",original,(1,2,3),43,"old",90)
    pointed=dict(original,step="point_wasd")
    assert not next_step("wasd",pointed,(1,2,3),43,"old",90)
    assert not next_step("apply",pointed,(1,2,3),43,"old",90)
    inspected=dict(original,step="check_wasd")
    assert next_step("wasd",inspected,(1,2,3),43,"old",90)
    assert not next_step("wasd",inspected,(1,2,3),45,"old",90)
    assert not next_step("apply",inspected,(1,2,3),43,"old",90)


def test_hover_recheck_needs_identical_clean_menu_same_cursor_and_idle():
    import numpy as np
    from play_runtime.input_options import hover_verified
    pixels=np.ones((576,346,3),np.uint8)
    prior=dict(step="point_wasd",point=(199,142),surface=pixels)
    assert hover_verified(prior,pixels.copy(),(199,142),(199,142),4.)
    assert not hover_verified(prior,pixels.copy(),(199,142),(202,142),4.)
    assert not hover_verified(prior,pixels.copy(),(199,142),(199,142),.5)
    changed=pixels.copy()
    changed[411,216,2]=5
    assert not hover_verified(prior,changed,(199,142),(199,142),4.)


def test_settled_hover_must_match_over_two_frames_and_reject_outside_changes():
    from play_runtime.input_options import settled_hover
    import numpy as np
    first=np.zeros((576,346,3),np.uint8)
    current=first.copy()
    current[115:148,162:289]=32
    prior=dict(step="point_wasd",point=(199,142),local=(199,142),surface=first,field=(160,90,130,25))
    point=(199,142)
    assert settled_hover(prior,current,current.copy(),point,point,point,4.)
    assert not settled_hover(prior,current,first,point,point,point,4.)
    assert not settled_hover(prior,current,current,point,point,(198,142),4.)
    assert not settled_hover(prior,current,current,point,point,point,1.)
    for x,y in [(40,10),(130,129),(200,104),(200,195),(210,419)]:
        changed=current.copy()
        changed[y,x]=1
        assert not settled_hover(prior,changed,changed,point,point,point,5.)
    before=first.copy()
    before[95:107,175:220]=165
    after=before.copy()
    after[90:114,160:290]+=5
    assert settled_hover(dict(prior,surface=before),after,after.copy(),point,point,point,5.)
    after[95:107,175:220]=9
    assert not settled_hover(dict(prior,surface=before),after,after.copy(),point,point,point,5.)


def test_wasd_click_never_moves_cursor_or_follows_a_changed_target():
    from play_runtime.input_options import choose_pointed
    first=(345,216)
    send=Mock()
    choose_pointed(lambda:(first,8.),lambda:first,first,send)
    assert [call.args[0]for call in send.call_args_list]==["click"]
    send.reset_mock()
    with pytest.raises(RuntimeError):
        choose_pointed(lambda:(first,8.),lambda:(350,217),first,send)
    send.assert_not_called()


def test_foreground_can_arrive_after_window_api_returns_false(monkeypatch):
    from play_runtime import input_options as setup,controller,vision_session as vs
    import threading
    target=(321,56,66.)
    monkeypatch.setattr(setup.demo, "_foreground_game",Mock(side_effect=[None,None,target]))
    monkeypatch.setattr(setup.demo, "_last_input_tick", lambda:1)
    monkeypatch.setattr(setup.demo, "physical_esc_triggered", lambda:False)
    monkeypatch.setattr(vs,"_guide_foreground",lambda:True)
    monkeypatch.setattr(vs,"_desktop_idle_seconds",lambda:10.)
    monkeypatch.setattr(vs,"_activate_game",Mock(return_value=False))
    monkeypatch.setattr(controller,"game_target",lambda:target[:2])
    assert setup.ensure_foreground(target,threading.Event(),1)
