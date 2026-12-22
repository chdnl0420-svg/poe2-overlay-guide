import base64
import json
import queue
import threading
import time

import cv2
import numpy as np

from play_runtime import computer, live


def test_ui_video_requires_a_fresh_game_capture(tmp_path, monkeypatch):
    app = live.Live(tmp_path, threading.Event(), queue.Queue())
    monkeypatch.setattr(computer.bot,"foreground_game_hwnd",lambda:555)
    folder = tmp_path/"reflex_live_frames"
    folder.mkdir()
    path = folder/"frame_1.jpg"
    path.write_bytes(b"valid\xff\xd9")
    data = dict(mode="UI_OPEN_SAFE_PAUSE", ts=time.time(), gameFrame={"path":str(path)})
    def save():
        (tmp_path/"reflex_debug_boxes.json").write_text(json.dumps(data))
    save()
    assert app.frame() == base64.b64encode(path.read_bytes()).decode()
    data["ts"] -= 2
    save()
    assert app.frame() is None
    data.update(ts=time.time(),mode="MODULES_NOT_READY_PAUSE")
    save()
    assert app.frame() is None


def test_close_only_on_top_red_cross():
    from play_runtime.panels import close_point
    frame = np.zeros((576,960,3), np.uint8)
    cv2.circle(frame,(938,51),6,(9,33,80),-1)
    assert not close_point(frame,938,51)
    for y in (51,200):
        for d in (-2,2):
            cv2.line(frame,(936,y+d),(940,y-d),(88,130,200),1)
    assert close_point(frame,938,51)
    assert not close_point(frame,938,200)
    assert not close_point(frame,959,5)


def test_matching_panel_mandatory_for_settings_and_passive(monkeypatch,tmp_path):
    app = computer.GameComputer(tmp_path,threading.Event())
    frame = np.zeros((576,960,3),np.uint8)
    app.ready = lambda:True
    app.capture = lambda:({},frame)
    monkeypatch.setattr(computer,"find_poe2_log_path",lambda:None)
    monkeypatch.setattr(computer,"read_latest_zone_from_log",lambda p:"야영지")
    import ui_header_detector
    monkeypatch.setattr(ui_header_detector, "detect_ui_headers", lambda f:ui_header_detector.UiHeaderState({"inventory"}))
    monkeypatch.setattr(computer.bot,"call_worker",lambda *a: (_ for _ in ()).throw(AssertionError()))
    for op in ("passive_hover","passive_select","passive_apply","filter_click","close_panel"):
        assert op in computer.PANEL_ACTIONS
        assert "error" in app.control(op,718,333)
    monkeypatch.setattr(ui_header_detector, "detect_ui_headers", lambda f:ui_header_detector.UiHeaderState({"passive"}))
    assert "error" in app.control("passive_select",480,300)
    assert "error" in app.control("passive_apply",480,300)


def test_bag_measurement_is_separate_from_gear():
    from play_runtime.panels import bag_mask, same_gear
    a = np.zeros((576,960,3),np.uint8)
    b = a.copy()
    b[325:340,626:642]=120
    assert same_gear(a,b)
    cells=bag_mask(b)
    assert cells.shape==(5,12) and cells.sum()==1 and cells[0,0]
    b[100:142,668:693]=180
    assert not same_gear(a,b)
    assert bag_mask(a[:400]) is None

def test_bag_status_reports_only_cells_and_compares_to_an_existing_reference(monkeypatch,tmp_path):
    app = computer.GameComputer(tmp_path,threading.Event())
    frame = np.zeros((576,960,3),np.uint8)
    app.ready = lambda:True
    app.capture = lambda:({},frame)
    import ui_header_detector
    monkeypatch.setattr(ui_header_detector, "detect_ui_headers", lambda f:ui_header_detector.UiHeaderState({"inventory"}))
    assert app.control("bag_status") == {"free":60,"gearUnchanged":None}
    frame[323:344,625:646]=130
    assert app.control("bag_status")=={"free":59,"gearUnchanged":True}
    frame[110:157,665:688]=130
    assert app.control("bag_status")["gearUnchanged"] is False

def drop_test_frame(name,fg,bg,x=510):
    a = np.full((576,960,3),132,np.uint8)
    cv2.rectangle(a,(x-48,307),(x+48,323),bg,-1)
    cv2.rectangle(a,(x-48,307),(x+48,323),(10,210,220),1)
    cv2.putText(a,name.upper()+" ITEM",(x-38,318),cv2.FONT_HERSHEY_SIMPLEX,.39,fg,1,cv2.LINE_AA)
    return a


def test_drop_scan_handles_coloured_and_inverse_filter_labels():
    for n,fg,bg in [("gem",(240,240,20),(40,40,10)), ("currency",(0,0,0),(180,206,245)),
                    ("rare",(0,255,255),(0,75,75)), ("unique",(255,255,255),(10,60,205))]:
        boxes = computer.find_labels(drop_test_frame(n,fg,bg))
        assert len(boxes) == 1,n
        x,y,w,h = boxes[0]
        assert x <= 510 <= x+w and y <= 315 <= y+h
    assert not computer.find_labels(drop_test_frame("rare",(0,255,255),(0,75,75),790))
    assert not computer.find_labels(drop_test_frame("rare",(0,75,75),(0,75,75)))

def test_window_borders_are_excluded_from_header_scale():
    import ui_header_detector as ui
    from pathlib import Path
    for key,x,y in [("options",265,73),("skills",265,70),("stash",265,70),("inventory",1744,70),("passive",1098,70)]:
        tpl=cv2.imread(str(Path(ui.__file__).parent/"data/ui_templates"/ui.UI_TEMPLATE_FILES[key]))
        im=np.zeros((1550,2582,3),np.uint8)
        im[12:45,10:-10]=240
        im[y:y+tpl.shape[0],x:x+tpl.shape[1]]=tpl
        frame=cv2.resize(im,(960,576),interpolation=cv2.INTER_AREA)
        assert ui.detect_ui_headers(frame).visible_panels=={key},key

def test_game_movement_sends_one_curve_and_never_fires_on_a_blocked_move():
    from play_runtime import poe2_local_reflex_bot as bot
    commands = []
    def worker(name,params):
        commands.append(name)
        return {"ok":name!="mouse_curve","error":"STOPPED"}
    reply=bot.aim_and_fire_target(worker,630,440,action="R",jitter_px=0,native=True)
    assert not reply["ok"]
    assert commands==["mouse_curve"]
    commands.clear()
    reply=bot.smooth_click(worker,580,230,native=True)
    assert not reply["ok"] and commands==["mouse_curve"]


def test_worker_limits_native_motion_and_modifier_to_game():
    from play_runtime.state import ASSETS
    text=(ASSETS/"game_worker.ps1").read_text(encoding="utf-8-sig")
    mutating=text.split("$MUTATING_ACTIONS =",1)[1].splitlines()[0]
    assert all(action in mutating for action in ("mouse_curve","tree_zoom","stash_deposit"))
    move=text.split("public static bool MoveCurve",1)[1].split("private static void SendMouseFlag",1)[0]
    assert "CanMove" in move and "SetCursorPos" in move
    transfer=text.split("public static bool Deposit",1)[1].split("public static bool PressKeys",1)[0]
    assert "finally" in transfer and "SetSecondaryBar(false)" in transfer and "CanMove" in transfer
    assert "INVALID_BAG_CELL" in text


def test_tree_zoom_requires_passive_panel_and_manual_hold(tmp_path,monkeypatch):
    from unittest.mock import Mock
    import ui_header_detector
    app=computer.GameComputer(tmp_path,threading.Event())
    app.ready=lambda:True
    app.capture=lambda:({},np.zeros((576,960,3),np.uint8))
    monkeypatch.setattr(computer.bot,"call_worker",Mock(return_value={"ok":True}))
    monkeypatch.setattr(ui_header_detector,"detect_ui_headers",lambda f:ui_header_detector.UiHeaderState({"inventory"}))
    assert "tree_zoom" in computer.PANEL_ACTIONS
    assert "error" in app.control("tree_zoom",480,267)
    computer.bot.call_worker.assert_not_called()

def test_moving_camera_tracks_a_single_label_and_rejects_duplicates():
    before = drop_test_frame("gem",(240,240,20),(40,40,10))
    box = (462,307,97,17)
    after = np.roll(before,-125,axis=1)
    assert computer.locate_label(before,after,box) == (337,307,97,17)
    after[:,462:559] = before[:,462:559]
    assert computer.locate_label(before,after,box) is None
    assert computer.locate_label(before,np.roll(before,260,axis=1),box) is None


def test_inventory_delta_separates_clicked_from_verified_and_prioritizes_gear():
    from play_runtime.panels import inventory_change
    a = np.zeros((576,960,3), np.uint8)
    b = a.copy()
    b[325:340,626:642] = 120
    assert inventory_change(a,b) == {"newCells":1,"free":59,"gearUnchanged":True}
    assert inventory_change(b,b)["newCells"] == 0
    assert inventory_change(None,b) is None
    assert inventory_change(b,b[:300]) is None
    b[140:179,669:697] = 95
    assert inventory_change(a,b)["gearUnchanged"] is False


def test_unsafe_bag_checks_never_open_or_close_a_panel(tmp_path,monkeypatch):
    from unittest.mock import Mock
    app = computer.GameComputer(tmp_path,threading.Event())
    app.capture=lambda:({},np.zeros((576,960,3),np.uint8))
    app.safe_field=lambda f:False
    worker=Mock()
    monkeypatch.setattr(computer.bot,"call_worker",worker)
    assert app.read_bag() is None
    worker.assert_not_called()


def test_storage_requires_fresh_bag_cells_and_both_headers(tmp_path,monkeypatch):
    from unittest.mock import Mock
    import ui_header_detector
    from play_runtime import state
    monkeypatch.setattr(state,"ROOT",tmp_path)
    app=computer.GameComputer(tmp_path,threading.Event())
    frame=np.zeros((576,960,3),np.uint8)
    frame[323:344,625:646]=170
    app.capture=lambda:({},frame)
    app.ready=lambda:True
    app.gear_reference=frame.copy()
    app.storage="deposit"
    worker=Mock()
    monkeypatch.setattr(computer.bot,"call_worker",worker)
    for headers in (set(),{"inventory"},{"stash"},{"inventory","stash","skills"}):
        monkeypatch.setattr(ui_header_detector,"detect_ui_headers",lambda f:ui_header_detector.UiHeaderState(headers))
        assert not app.deposit(frame,0,0)["ok"]
    monkeypatch.setattr(ui_header_detector,"detect_ui_headers",lambda f:ui_header_detector.UiHeaderState({"inventory","stash"}))
    for col,row in [(-1,0),(0,-1),(12,0),(0,5),(11,4),(True,0)]:
        assert not app.deposit(frame,col,row)["ok"]
    frame[86:151,656:707]=200
    assert not app.deposit(frame,0,0)["ok"]
    worker.assert_not_called()

def test_poison_cloud_is_a_threat_but_small_green_text_and_grass_are_not():
    from play_runtime.poe2_boss_patterns import detect_attack_cues,predict_attacks
    hsv=np.zeros((576,960,3),np.uint8)
    hsv[:]=(42,60,50)
    cv2.rectangle(hsv,(400,260),(555,273),(32,135,125),1)
    assert not detect_attack_cues(hsv)
    cv2.ellipse(hsv,(490,294),(74,55),0,0,360,(32,135,120),-1)
    cues=detect_attack_cues(hsv)
    danger=predict_attacks(cues,[],.2,960,576)
    assert danger and danger.kind=="poison"
    assert not detect_attack_cues(hsv,np.full((576,960),255,np.uint8))

def test_live_storage_needs_a_confirmed_full_bag_and_single_use_offer(tmp_path,monkeypatch):
    from play_runtime import state
    monkeypatch.setattr(state,"ROOT",tmp_path)
    monkeypatch.setattr(computer,"read_latest_zone_from_log",lambda p:"습지")
    app=computer.GameComputer(tmp_path,threading.Event())
    assert not app.storage_step("x")["ok"]
    app.gear_reference=np.zeros((576,960,3),np.uint8)
    app.begin_storage()
    assert not app.storage and not app.busy()
    app.gear_reference[320:455,622:946]=120
    app.begin_storage()
    assert app.busy() and app.storage=="town_portal"
    assert not app.storage_step("made_up")["ok"]
    assert not hasattr(live,"TOOLS")


def test_service_close_requires_matching_gear(tmp_path,monkeypatch):
    from unittest.mock import Mock
    import ui_header_detector
    from play_runtime import state
    monkeypatch.setattr(state,"ROOT",tmp_path)
    app=computer.GameComputer(tmp_path,threading.Event())
    app.storage="deposit"
    app.ready=lambda:True
    app.gear_reference=np.zeros((576,960,3),np.uint8)
    frame=app.gear_reference.copy()
    frame[80:180,690:705]=200
    app.capture=lambda:({},frame)
    app.panel_action=Mock()
    monkeypatch.setattr(ui_header_detector,"detect_ui_headers",lambda f:ui_header_detector.UiHeaderState({"inventory","stash"}))
    assert not app.storage_action("close_stash",frame,None)["ok"]
    app.panel_action.assert_not_called()
    assert app.manual


def test_label_log_is_crop_only_and_rotation_bounded(tmp_path):
    app=computer.GameComputer(tmp_path,threading.Event())
    frame=drop_test_frame("gem",(240,240,20),(40,40,10))
    for i in range(24):
        path=app.save_label(frame[307:324,462:559])
        assert cv2.imread(str(tmp_path/path)).shape==(17,97,3)
    assert len(list((tmp_path/"drop_evidence").glob("*.jpg")))<=16

def test_checked_transfer_and_close_revalidate_inventory(monkeypatch,tmp_path):
    from play_runtime import state
    import ui_header_detector
    from unittest.mock import Mock
    monkeypatch.setattr(state,"ROOT",tmp_path)
    monkeypatch.setattr(ui_header_detector,"detect_ui_headers",lambda f:ui_header_detector.UiHeaderState({"inventory","stash"}))
    app=computer.GameComputer(tmp_path,threading.Event())
    app.storage="deposit"
    monkeypatch.setattr(computer,"personal_tab_selected",lambda f:True)
    app.ready=lambda:True
    app.stop.wait=lambda t:False
    before=np.zeros((576,960,3),np.uint8)
    before[323:344,625:646]=150
    app.gear_reference=before.copy()
    after=np.zeros_like(before)
    shot={"imageWidth":960,"imageHeight":576,"cropWidth":960,"cropHeight":576}
    app.capture=Mock(side_effect=[(shot,before),(shot,before),(shot,after)])
    monkeypatch.setattr(computer.bot,"smooth_move_cursor",lambda fn,x,y,native:(x,y))
    monkeypatch.setattr(computer.bot,"game_window_matches",lambda sh:True)
    worker=Mock(return_value={"ok":True})
    monkeypatch.setattr(computer.bot,"call_worker",worker)
    assert app.deposit(before,0,0)=={"ok":True,"stored":True,"free":60}
    worker.assert_called_once_with("stash_deposit",{"col":0,"row":0,"x":636,"y":334})


def test_pick_only_counts_a_relocated_name_and_confirmed_bag_gain(tmp_path,monkeypatch):
    from play_runtime import state
    import ui_header_detector
    from unittest.mock import Mock
    monkeypatch.setattr(state,"ROOT",tmp_path)
    monkeypatch.setattr(ui_header_detector,"detect_ui_headers",lambda f:ui_header_detector.UiHeaderState())
    app=computer.GameComputer(tmp_path,threading.Event())
    app.stop.wait=lambda t:False
    app.ready=lambda:True
    app.safe_field=lambda f:f is not None
    app.gear_reference=np.zeros((576,960,3),np.uint8)
    new=app.gear_reference.copy()
    new[323:344,625:646]=140
    app.read_bag=Mock(return_value=new)
    before=drop_test_frame("gem",(240,240,20),(40,40,10))
    moved=np.roll(before,-70,axis=1)
    shot={"imageWidth":960,"imageHeight":576,"cropWidth":960,"cropHeight":576}
    app.capture=Mock(side_effect=[(shot,moved),(shot,moved),(shot,moved),(shot,np.full_like(before,132))])
    worker=Mock(return_value={"ok":True})
    monkeypatch.setattr(computer.bot,"call_worker",worker)
    monkeypatch.setattr(computer.bot,"smooth_click",lambda fn,x,y:fn("click",dict(x=x,y=y)))
    result=app.send_click(before,(462,307,97,17))
    worker.assert_called_once_with("click",dict(x=440,y=315))
    assert result["clicked"] and result["newItemObserved"] and result["inventory"]["newCells"]==1

def test_rejected_field_commands_release_only_their_own_hold(tmp_path,monkeypatch):
    app=computer.GameComputer(tmp_path,threading.Event())
    app.ready=lambda:True
    app.capture=lambda:({},np.zeros((576,960,3),np.uint8))
    app.safe_field=lambda f:False
    monkeypatch.setattr(computer,"read_latest_zone_from_log",lambda p:"습지")
    assert "error" in app.control("town_portal")
    assert not app.manual and not (tmp_path/"panel_hold.flag").exists()
    app.control("hold")
    assert "error" in app.control("town_portal")
    assert app.manual and (tmp_path/"panel_hold.flag").exists()

def test_menu_and_horizontal_buttons_never_become_drop_targets():
    frame=np.full((576,960,3),45,np.uint8)
    for i in range(7):
        cv2.rectangle(frame,(396,144+23*i),(563,163+23*i),(8,15,25),-1)
        cv2.rectangle(frame,(396,144+23*i),(563,163+23*i),(70,80,95),1)
    assert computer.bot.detect_any_ui_panel_open_bgr(frame)
    frame[124:383]=45
    cv2.rectangle(frame,(396,220),(563,237),(15,16,18),1)
    assert not computer.bot.detect_any_ui_panel_open_bgr(frame)

def test_loot_capture_checks_left_field_but_never_enters_the_equipment_column():
    gem=drop_test_frame("gem",(240,240,20),(40,40,10),220)
    assert computer.find_labels(gem)
    assert not computer.find_labels(np.roll(gem,510,axis=1))
    assert computer.locate_label(gem,gem,computer.find_labels(gem)[0])

def test_colored_drop_at_left_margin_does_not_open_clicks_on_side_panels():
    img=drop_test_frame("rare",(0,255,255),(0,42,42),139)
    box=computer.find_labels(img)[0]
    assert computer.locate_label(img,img,box)
    assert not computer.find_labels(drop_test_frame("normal",(189,189,189),(11,11,11),139))
    assert not computer.find_labels(drop_test_frame("rare",(0,255,255),(0,42,42),785))


def test_bag_inspection_is_hover_only_and_refuses_equipment(monkeypatch,tmp_path):
    import ui_header_detector
    from unittest.mock import Mock
    app=computer.GameComputer(tmp_path,threading.Event())
    frame=np.zeros((576,960,3),np.uint8)
    frame[323:344,625:646]=180
    shot={"imageWidth":960,"imageHeight":576,"cropWidth":960,"cropHeight":576}
    app.capture=lambda:(shot,frame)
    app.ready=lambda:True
    monkeypatch.setattr(computer,"read_latest_zone_from_log",lambda p:"습지")
    monkeypatch.setattr(ui_header_detector,"detect_ui_headers",lambda f:ui_header_detector.UiHeaderState({"inventory"}))
    mock=Mock(return_value=(636,334))
    monkeypatch.setattr(computer.bot,"smooth_move_cursor",mock)
    monkeypatch.setattr(computer.bot,"smooth_click",Mock(side_effect=AssertionError))
    assert app.control("bag_hover",636,334).get("state")=="sent"
    assert "error" in app.control("bag_hover",636,296)
    assert "error" in app.control("bag_hover",880,334)
    mock.assert_called_once()

def test_filter_colour_distinguishes_a_yellow_wand_from_a_magic_item():
    for hue,sat,expected in [(26,115,"노랑"),(108,140,"파랑"),(33,3,"흰색"),(16,180,"주황")]:
        hsv=np.zeros((14,72,3),np.uint8)
        hsv[3:11,4:68:2]=(hue,sat,145)
        assert expected in computer.label_hint(cv2.cvtColor(hsv,cv2.COLOR_HSV2BGR))


def test_movement_avoids_clicking_loot_text_mid_step():
    frame=drop_test_frame("NORMAL",(183,183,183),(10,10,10))
    assert computer.bot.ground_label_at(frame,(509,315))
    assert not computer.bot.ground_label_at(frame,(509,195))

def test_windowed_passives_jpeg_handles_fractional_dpi():
    import ui_header_detector as ui
    from pathlib import Path
    tpl=cv2.imread(str(Path(ui.__file__).parent/"data/ui_templates/header_passive.png"))
    for x,y in ((1091,58),(1094,61)):
        frame=np.zeros((1550,2582,3),np.uint8)
        frame[11:44,10:-10]=240
        frame[y:y+tpl.shape[0],x:x+tpl.shape[1]]=tpl
        small=cv2.resize(frame,(960,576),interpolation=cv2.INTER_LINEAR)
        jpg=cv2.imdecode(cv2.imencode(".jpg",small,[cv2.IMWRITE_JPEG_QUALITY,90])[1],1)
        assert ui.detect_ui_headers(jpg).visible_panels=={"passive"}


def test_fragmented_inventory_needs_room_for_unstackable_drops():
    from play_runtime.panels import bag_fits
    cells=np.zeros((5,12),dtype=bool)
    cells[:3,:]=True
    cells[0,1]=False
    cells[3,0:2]=True
    cells[4,0]=True
    assert (~cells).sum()==22
    assert bag_fits(cells,1,1) and not bag_fits(cells,1,3)
    cells[:3,-2:]=False
    assert bag_fits(cells,1,3) and bag_fits(cells,2,4)
    assert not bag_fits(np.ones_like(cells),1,1)

def test_stash_approach_requires_the_camp_portal_and_waypoint(tmp_path,monkeypatch):
    from unittest.mock import Mock
    from play_runtime import state
    monkeypatch.setattr(state,"ROOT",tmp_path)
    app=computer.GameComputer(tmp_path,threading.Event())
    app.ready=lambda:True
    app.safe_field=lambda f:True
    frame=np.full((576,960,3),118,np.uint8)
    app.capture=lambda:({},frame)
    monkeypatch.setattr(computer,"read_latest_zone_from_log",lambda p:"모래에 휩쓸린 습지")
    worker=Mock()
    monkeypatch.setattr(computer.bot,"call_worker",worker)
    assert "camp_approach" in computer.PANEL_ACTIONS
    assert "error" in app.control("camp_approach")
    worker.assert_not_called()

def test_stash_opens_only_at_the_checked_personal_label(monkeypatch,tmp_path):
    from unittest.mock import Mock
    from play_runtime import state, panels
    monkeypatch.setattr(state,"ROOT",tmp_path)
    monkeypatch.setattr(computer,"read_latest_zone_from_log",lambda p:"모래에 휩쓸린 습지")
    app=computer.GameComputer(tmp_path,threading.Event())
    app.ready=lambda:True
    app.safe_field=lambda frame:True
    app.capture=lambda:({},np.zeros((576,960,3),np.uint8))
    app.click_label=Mock(return_value={"ok":True})
    monkeypatch.setattr(panels,"service_label",lambda *a:(164,126))
    assert "error" in app.control("open_stash",164,100)
    assert app.control("open_stash",164,126)["state"]=="sent"
    assert app.stash_opened
    app.click_label.assert_called_once()

def test_storage_tab_requires_both_panels_and_the_exact_name(monkeypatch,tmp_path):
    from unittest.mock import Mock
    import ui_header_detector
    frame=np.full((576,960,3),125,np.uint8)
    app=computer.GameComputer(tmp_path,threading.Event())
    app.capture=lambda:({},frame)
    app.ready=lambda:True
    mock=Mock()
    monkeypatch.setattr(computer.bot,"call_worker",mock)
    monkeypatch.setattr(computer,"read_latest_zone_from_log",lambda p:"모래에 휩쓸린 습지")
    for panels in ({"inventory"},{"stash"},{"inventory","stash"}):
        monkeypatch.setattr(ui_header_detector,"detect_ui_headers",lambda f:ui_header_detector.UiHeaderState(panels))
        assert "stash_tab" in computer.PANEL_ACTIONS
        assert "error" in app.control("stash_tab",379,203)
    mock.assert_not_called()

def test_hovered_or_priced_tab_is_not_a_deposit_target(tmp_path,monkeypatch):
    from play_runtime import panels
    f=np.zeros((576,960,3),np.uint8)
    f[201:206,450:466,1]=112
    monkeypatch.setattr(panels,"storage_tab",lambda a:(379,203))
    assert not panels.personal_tab_selected(f)
    f[202:205,350:354,2]=123
    f[203,360:470,1]=100
    f[200:207,450:466,1]=100
    f[86:405:27,12:338]=35
    assert panels.personal_tab_selected(f)
    monkeypatch.setattr(panels,"storage_tab",lambda a:None)
    assert not panels.personal_tab_selected(f)


def test_storage_panel_actions_cannot_touch_equipment_or_merchant(tmp_path,monkeypatch):
    import ui_header_detector
    from unittest.mock import Mock
    app=computer.GameComputer(tmp_path,threading.Event())
    app.ready=lambda:True
    frame=np.zeros((576,960,3),np.uint8)
    app.capture=lambda:({},frame)
    app.gear_reference=frame.copy()
    app.deposit=Mock()
    monkeypatch.setattr(computer,"read_latest_zone_from_log",lambda p:"모래에 휩쓸린 습지")
    for panels in ({"inventory"},{"stash"},{"inventory","stash"}):
        monkeypatch.setattr(ui_header_detector,"detect_ui_headers",lambda f:ui_header_detector.UiHeaderState(panels))
        assert "store_cell" in computer.PANEL_ACTIONS
        for x,y in ((715,286),(669,162),(840,161),(932,120),(361,200),(907,318),(990,360)):
            assert "error" in app.control("store_cell",x,y)
    app.deposit.assert_not_called()

def test_stash_hover_changes_highlight_but_must_keep_the_same_item():
    from play_runtime.panels import same_bag_item
    rng=np.random.default_rng(5)
    first=np.zeros((20,20,3),np.uint8)
    first[::2,::2]=rng.integers(60,190,(10,10,3),dtype=np.uint8)
    second=first.copy()
    first[:,:,2]+=40
    second[:,:,1]+=30
    assert same_bag_item(first,second)
    assert not same_bag_item(first,np.roll(second,1,axis=1))
    assert not same_bag_item(first,np.zeros_like(first))

def test_check_tab_is_limited_to_the_header_strip(monkeypatch,tmp_path):
    import ui_header_detector
    from unittest.mock import Mock
    app=computer.GameComputer(tmp_path,threading.Event())
    app.ready=lambda:True
    frame=np.zeros((576,960,3),np.uint8)
    app.gear_reference=frame
    app.capture=lambda:({},frame)
    monkeypatch.setattr(computer,"read_latest_zone_from_log",lambda p:"습지")
    monkeypatch.setattr(ui_header_detector,"detect_ui_headers",lambda f:ui_header_detector.UiHeaderState({"stash","inventory"}))
    mock=Mock()
    monkeypatch.setattr(computer.bot,"call_worker",mock)
    assert "view_tab" in computer.PANEL_ACTIONS
    for x,y in ((220,102),(350,70),(640,72),(31,56)):
        assert "error" in app.control("view_tab",x,y)
    mock.assert_not_called()

def test_departure_cannot_run_without_a_visible_stash(monkeypatch,tmp_path):
    from unittest.mock import Mock
    from play_runtime import state
    monkeypatch.setattr(state,"ROOT",tmp_path)
    app=computer.GameComputer(tmp_path,threading.Event())
    app.ready=lambda:True
    app.safe_field=lambda f:True
    frame=np.full((576,960,3),120,np.uint8)
    app.capture=lambda:({},frame)
    monkeypatch.setattr(computer,"read_latest_zone_from_log",lambda p:"모래에 휩쓸린 습지")
    worker=Mock()
    monkeypatch.setattr(computer.bot,"call_worker",worker)
    assert "camp_depart" in computer.PANEL_ACTIONS
    assert "error" in app.control("camp_depart")
    worker.assert_not_called()

def test_portal_requires_a_ring_and_matching_destination():
    from play_runtime.panels import read_portal
    from unittest.mock import Mock
    ocr=Mock()
    ocr.recognize_bgr.return_value=[{"text":"모래에 휩쓸린 습지"}]
    frame=np.zeros((576,960,3),np.uint8)
    assert read_portal(frame,"return","모래에 휩쓸린 습지",ocr) is None
    cv2.ellipse(frame,(850,380),(50,53),0,0,360,(240,165,103),12)
    assert read_portal(frame,"return","모래에 휩쓸린 습지",ocr)
    assert not read_portal(frame,"return","다른 지역",ocr)
    assert not read_portal(frame,"enter_portal","모래에 휩쓸린 습지",ocr)
    ocr.recognize_bgr.return_value=[{"text":"거점"}]
    assert not read_portal(frame,"enter_portal","모래에 휩쓸린 습지",ocr)


def test_read_portal_handles_ocr_garbled_marsh_name_and_ignores_non_portal_labels():
    from play_runtime.panels import read_portal
    from unittest.mock import Mock
    ocr=Mock()
    frame=np.zeros((576,960,3),np.uint8)
    cv2.ellipse(frame,(470,220),(48,52),0,0,360,(240,165,103),12)
    for garbled in ("4 모래에 71열린 습지","모래에 71鶯<.| 습지","모래에 휩쓸린 습지"):
        ocr.recognize_bgr.return_value=[{"text":garbled}]
        assert read_portal(frame,"return","모래에 휩쓸린 습지",ocr),garbled
    for non_portal in ("거점","보관함","길드 보관함","마을 포털"):
        ocr.recognize_bgr.return_value=[{"text":non_portal}]
        assert not read_portal(frame,"return","모래에 휩쓸린 습지",ocr),non_portal

def test_unfinished_pick_needs_a_contiguous_space_and_keeps_click_and_pick_separate(tmp_path,monkeypatch):
    from play_runtime import state
    monkeypatch.setattr(state,"ROOT",tmp_path)
    monkeypatch.setattr(computer,"read_latest_zone_from_log",lambda p:"습지")
    app=computer.GameComputer(tmp_path,threading.Event())
    app.gear_reference=np.zeros((576,960,3),np.uint8)
    app.gear_reference[320:401,622:946]=120
    app.begin_storage()
    assert not app.storage
    app.begin_storage(needs_equipment_space=True)
    assert app.storage=="town_portal" and app.busy()
    assert app.space_needed==(2,4)


def test_storage_only_offers_non_sale_tab_and_releases_hunt_after_return(tmp_path,monkeypatch):
    from play_runtime import state
    import ui_header_detector as ui
    monkeypatch.setattr(state,"ROOT",tmp_path)
    app=computer.GameComputer(tmp_path,threading.Event())
    app.gear_reference=np.zeros((576,960,3),np.uint8)
    app.gear_reference[320:401,622:946]=120
    frame=app.gear_reference
    monkeypatch.setattr(computer,"read_latest_zone_from_log",lambda p:"습지")
    app.begin_storage(needs_equipment_space=True)
    app.safe_field=lambda _:True
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState({"inventory","stash"}))
    app.storage="open_stash"
    app.stash_opened=True
    monkeypatch.setattr(computer,"personal_tab_selected",lambda f:False)
    assert app.service_prompt(frame,10,"습지")
    assert all(action=="classify" for action,_ in app.service_cards.values())
    app.item_tabs={(x,y):"창고" for x in range(12) for y in range(3)}
    monkeypatch.setattr(computer.inventory,"tab_rows",lambda f:[("창고",203),("~price 1",215)])
    monkeypatch.setattr(computer.inventory,"selected_tab",lambda f:("창고",203))
    app.service_prompt(frame,24,"습지")
    assert all(action=="deposit" for action,_ in app.service_cards.values())
    assert "close_stash" not in [a for a,p in app.service_cards.values()]
    frame[320:455,622:946]=0
    app.service_prompt(frame,37,"습지")
    assert ("close_stash",None) in app.service_cards.values()
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState())
    app.storage="returning"
    app.service_prompt(frame,60,"습지")
    assert not app.storage


def test_ring_outlines_are_not_drop_labels():
    frame=np.full((576,960,3),30,np.uint8)
    for x in (277,306,366):
        cv2.ellipse(frame,(x,262),(12,6),10,0,360,(165,154,154),1)
    assert not computer.find_labels(frame)


def test_clicking_x_is_not_enough_if_the_inventory_is_still_open(tmp_path,monkeypatch):
    from unittest.mock import Mock
    import ui_header_detector as ui
    app=computer.GameComputer(tmp_path,threading.Event())
    field=np.full((576,960,3),20,np.uint8)
    inv=np.zeros_like(field)
    app.safe_field=lambda f:f is field
    app.ready=lambda:True
    app.stop.wait=lambda _:False
    app.panel_action=Mock(return_value={"state":"sent"})
    app.capture=Mock(side_effect=[({},field)]*2+[({},inv)]*30)
    monkeypatch.setattr(computer.bot,"call_worker",lambda *a:{"ok":True})
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState({"inventory"} if f is inv else set()))
    monkeypatch.setattr(computer,"close_point",lambda *a:True)
    assert app.read_bag() is None
    assert app.inventory_opened
    assert app.panel_action.call_count>=2

def test_rejected_white_labels_do_not_keep_interrupting_hunting(tmp_path):
    app=computer.GameComputer(tmp_path,threading.Event())
    frame=drop_test_frame("NORMAL",(185,185,185),(16,16,16))
    key=next(iter(app.offer(frame,10)))
    app.skip(11)
    assert not app.offer(np.roll(frame,21,axis=1),14)
    rare=drop_test_frame("rare",(0,255,255),(0,42,42))
    assert app.offer(rare,18)
    app.skip(19)
    assert app.offer(rare,23)
    app.skip(24)
    assert app.offer(frame,90)
    assert not app.pick(key,"rare",91)["ok"]


def test_temporary_read_collision_retries_but_stale_status_still_rejected(tmp_path,monkeypatch):
    from unittest.mock import Mock
    path=Mock()
    path.read_text.side_effect=[PermissionError("being replaced"),'{"running":true,"ts":11}']
    assert computer.bot.read_json_safe(path)=={"running":True,"ts":11}
    assert path.read_text.call_count==2
    hb=tmp_path/"hb.json"
    hb.write_text('{"running":true,"ts":11}')
    ok,why=computer.bot.check_all_modules_ready({"auto_detect_monsters":True},now=15,overlay_heartbeat_file=hb)
    assert not ok and why=="overlay_heartbeat_stale"

def test_muted_currency_bands_above_the_play_area_are_preserved():
    frame=np.full((576,960,3),104,np.uint8)
    for y in (89,105,121,137):
        cv2.rectangle(frame,(199,y-8),(254,y+8),(14,14,14),-1)
        cv2.putText(frame,"ORB ITEM",(201,y+3),cv2.FONT_HERSHEY_SIMPLEX,.34,(80,100,113),1,cv2.LINE_AA)
    boxes=computer.find_labels(frame)
    assert any(abs(y+h//2-89)<=2 and x<225<x+w for x,y,w,h in boxes)


def test_loot_hint_marks_orbs_and_uncut_gems_from_local_text():
    from unittest.mock import Mock
    reader=Mock()
    reader.recognize_bgr.return_value=[{"text":"역참터드 오브"}]
    crop=np.zeros((20,56,3),np.uint8)
    assert "currency" in computer.read_drop_text(reader,crop)
    reader.recognize_bgr.return_value=[{"text":"미가공 스길 짐 (9레떨)"}]
    assert "gem" in computer.read_drop_text(reader,crop)
    reader.recognize_bgr.return_value=[{"text":"15골드"}]
    assert computer.read_drop_text(reader,crop)=="gold"

def test_neversink_unique_variants_are_detected_and_not_marked_as_normal():
    for fg,bg in [((0,0,0),(37,96,188)),((37,96,188),(13,13,53)),((255,255,255),(37,96,188)),
                  ((0,0,255),(255,255,255)),((255,255,0),(255,0,255))]:
        frame=drop_test_frame("unique",fg,bg)
        x,y,w,h=computer.find_labels(frame)[0]
        hint=computer.label_hint(frame[y+2:y+h-2,x+2:x+w-2])
        assert not hint.startswith(("흰색","파랑"))


def test_stack_number_change_is_distinct_from_new_cell_or_replaced_icon():
    from play_runtime.panels import changed_stacks
    f=np.zeros((576,960,3),np.uint8)
    f[322:345,624:646]=65
    g=f.copy()
    g[324:330,625:628]=187
    assert changed_stacks(f,g)==[[0,0]]
    assert changed_stacks(f,f)==[]
    g[335:344,626:643]=160
    assert not changed_stacks(f,g)
    assert not changed_stacks(None,g)


def test_pickup_evidence_keeps_only_item_and_bag_crops_without_overwriting_other_categories(tmp_path):
    app=computer.GameComputer(tmp_path,threading.Event())
    frame=drop_test_frame("rare",(0,255,255),(0,42,42))
    app.gear_reference=frame
    receipt=app.save_pickup("rare",frame,(462,307,97,17),True)
    assert cv2.imread(str(tmp_path/receipt["label"])).shape[:2]==(25,107)
    assert cv2.imread(str(tmp_path/receipt["bag"])).shape[:2]==(135,324)
    for i in range(18):
        cash=app.save_pickup("currency",frame,(462,307,97,17),False)
        assert "bag" not in cash
    assert (tmp_path/receipt["label"]).exists()
    assert len(list((tmp_path/"drop_evidence").glob("currency_*_label.jpg")))<=16

def test_low_value_numeric_gold_label_not_mistaken_for_currency_or_gem(tmp_path):
    from unittest.mock import Mock
    for label in ("6 골드","11곰드","6 결드","123 골드"):
        reader=Mock()
        reader.recognize_bgr.return_value=[{"text":label}]
        assert computer.read_drop_text(reader,np.zeros((20,40,3),np.uint8))=="gold"


def test_gear_mismatch_rechecks_after_parking_without_ever_clicking_equipment(tmp_path,monkeypatch):
    import ui_header_detector
    from unittest.mock import Mock
    app=computer.GameComputer(tmp_path,threading.Event())
    base=np.zeros((576,960,3),np.uint8)
    hidden=base.copy()
    hidden[95:196,661:689]=170
    shot={"imageWidth":960,"imageHeight":576,"cropWidth":960,"cropHeight":576}
    app.gear_reference=base
    app.ready=lambda:True
    app.stop.wait=lambda _:False
    app.capture=lambda:(shot,base)
    monkeypatch.setattr(ui_header_detector,"detect_ui_headers",lambda f:ui_header_detector.UiHeaderState({"inventory"}))
    mock=Mock(return_value=(480,268))
    monkeypatch.setattr(computer.bot,"smooth_move_cursor",mock)
    monkeypatch.setattr(computer.bot,"smooth_click",Mock(side_effect=AssertionError))
    assert app.recheck_gear(shot,hidden,{"inventory"})[1] is base
    mock.assert_called_once()
    app.capture=lambda:(shot,hidden)
    assert app.recheck_gear(shot,hidden,{"inventory"})==(None,None)
    app.capture=lambda:(shot,base)
    assert app.recheck_gear(shot,hidden,{"inventory","stash"})==(None,None)

def test_bag_check_moves_off_gear_before_opening_and_rechecks_field(monkeypatch,tmp_path):
    app=computer.GameComputer(tmp_path,threading.Event())
    app.ready=lambda:True
    field=np.zeros((576,960,3),np.uint8)
    shot=dict(imageWidth=960,imageHeight=576,cropWidth=960,cropHeight=576)
    app.capture=lambda:(shot,field)
    from unittest.mock import Mock
    app.safe_field=Mock(side_effect=[True,False])
    mouse=Mock(return_value=(480,268))
    monkeypatch.setattr(computer.bot,"smooth_move_cursor",mouse)
    worker=Mock(return_value={"ok":False})
    monkeypatch.setattr(computer.bot,"call_worker",worker)
    assert app.read_bag() is None
    mouse.assert_called_once_with(worker,480,268,native=True)
    worker.assert_not_called()

def test_texture_with_orange_pixels_is_not_a_unique_item():
    from play_runtime.computer import label_bands
    frame=drop_test_frame("unique",(37,96,188),(13,13,53))
    assert label_bands(frame[307:324,462:559])
    stripes=np.zeros((13,43,3),np.uint8)
    stripes[:,:,2]=175
    stripes[:,:,1]=78
    stripes[:,1::3]=5
    assert not label_bands(stripes)
    stripes[:2]=5
    assert not label_bands(stripes)

def test_low_contrast_orange_ground_without_a_caption_is_not_a_label():
    rng=np.random.default_rng(42)
    value=rng.integers(22,75,size=(13,41),dtype=np.uint8)
    value[3:10]=rng.integers(33,85,size=(7,41),dtype=np.uint8)
    assert not computer.label_bands(value)

def test_expired_loot_visual_does_not_open_inventory(tmp_path,monkeypatch):
    from unittest.mock import Mock
    app=computer.GameComputer(tmp_path,threading.Event())
    before=drop_test_frame("unique",(255,255,255),(37,96,188))
    field=np.full_like(before,132)
    app.capture=lambda:({},field)
    app.safe_field=lambda frame:True
    app.read_bag=Mock(return_value=None)
    worker=Mock()
    monkeypatch.setattr(computer.bot,"call_worker",worker)
    result=app.send_click(before,(462,307,97,17))
    assert result.get("reason")=="label_moved_or_ambiguous"
    worker.assert_not_called()
    app.read_bag.assert_not_called()


def test_loot_is_rechecked_after_inventory_closes(tmp_path,monkeypatch):
    from unittest.mock import Mock
    app=computer.GameComputer(tmp_path,threading.Event())
    before=drop_test_frame("rare",(0,255,255),(0,75,75))
    stable=np.roll(before,-75,axis=1)
    gone=np.full_like(before,132)
    app.capture=Mock(side_effect=[({},stable),({},gone)])
    app.safe_field=lambda frame:True
    app.read_bag=Mock(return_value=np.zeros_like(before))
    worker=Mock()
    monkeypatch.setattr(computer.bot,"call_worker",worker)
    result=app.send_click(before,(462,307,97,17))
    assert result.get("reason")=="label_moved_or_ambiguous"
    app.read_bag.assert_called_once()
    worker.assert_not_called()

def test_gold_pickup_popup_is_excluded_even_with_trailing_symbol():
    from unittest.mock import Mock
    reader=Mock()
    tile=np.zeros((21,35,3),np.uint8)
    for text in ("+98 •","+98 -","+98","＋25"):
        reader.recognize_bgr.return_value=[{"text":text}]
        assert computer.read_drop_text(reader,tile)=="gold"
    for text,category in (("98", ""),("+1 확장의 오브","currency"),("미가공 스킬 젬 (9레벨)","gem")):
        reader.recognize_bgr.return_value=[{"text":text}]
        result=computer.read_drop_text(reader,tile)
        assert (category in result) if category else result==""

def test_skipped_magic_label_with_map_line_does_not_block_new_loot(tmp_path):
    app=computer.GameComputer(tmp_path,threading.Event())
    original=drop_test_frame("magic",(220,140,125),(7,7,7))
    assert app.offer(original,10)
    app.skip(11)
    overlap=original.copy()
    cv2.line(overlap,(466,307),(503,321),(215,220,215),2)
    assert computer.find_labels(overlap)
    assert not app.offer(overlap,14)
    for offset,(name,fg,bg) in enumerate([("unique",(255,255,255),(37,96,188)),
              ("rare",(0,255,255),(0,75,75)),("gem",(240,240,20),(40,40,10)),
              ("currency",(0,0,0),(180,206,245))]):
        assert app.offer(drop_test_frame(name,fg,bg),18+offset*4)
        app.skip(19+offset*4)
    assert app.offer(overlap,42)

def test_move_picks_clear_ground_beside_a_label_without_crossing_an_obstacle():
    from types import SimpleNamespace
    b=computer.bot
    f=drop_test_frame("NORMAL",(183,183,183),(10,10,10))
    mask=np.zeros(f.shape[:2],np.uint8)
    a=SimpleNamespace(navigation=dict(originImg=(480,271),mapScale=.125,
                      renderInfo=dict(wallMaskRoi=mask,roiRect=(0,0,960,576))),
                      zones=SimpleNamespace(forbidden=mask.copy(),transit_blocked=mask.copy()),
                      hazards=[],patterns=[],boxes=[])
    assert b.ground_label_at(f,(509,315))
    target=b.clear_move_target(f,a,(509,315))
    assert target and not b.ground_label_at(f,target)
    assert b.safe_move_point(a,target) and target[1]>271
    assert b.clear_move_target(f,a,target)==target
    a.zones.transit_blocked.fill(255)
    assert b.clear_move_target(f,a,(509,315)) is None


def test_chat_hud_region_excluded_from_drop_labels():
    assert computer.is_in_chat_hud_box((241, 399, 113, 13), 960, 576) is True
    assert computer.is_in_chat_hud_box((199, 411, 112, 13), 960, 576) is True
    assert computer.is_in_chat_hud_box((462, 307, 97, 17), 960, 576) is False
    assert computer.is_in_chat_hud_box((520, 410, 90, 14), 960, 576) is False


def test_send_click_retries_once_when_label_settles_after_move_blur(tmp_path, monkeypatch):
    from play_runtime import state
    import ui_header_detector
    from unittest.mock import Mock
    monkeypatch.setattr(state, "ROOT", tmp_path)
    monkeypatch.setattr(ui_header_detector, "detect_ui_headers", lambda f: ui_header_detector.UiHeaderState())
    app = computer.GameComputer(tmp_path, threading.Event())
    app.stop.wait = lambda t: False
    app.ready = lambda: True
    app.safe_field = lambda f: f is not None
    app.gear_reference = np.zeros((576, 960, 3), np.uint8)
    app.read_bag = Mock(return_value=app.gear_reference.copy())
    before = drop_test_frame("currency", (210, 190, 140), (30, 30, 20))
    blurred = np.full_like(before, 40)
    settled = np.roll(before, -40, axis=1)
    shot = {"imageWidth": 960, "imageHeight": 576, "cropWidth": 960, "cropHeight": 576}
    app.capture = Mock(side_effect=[(shot, blurred), (shot, settled), (shot, settled), (shot, settled), (shot, np.full_like(before, 132))])
    worker = Mock(return_value={"ok": True})
    monkeypatch.setattr(computer.bot, "call_worker", worker)
    monkeypatch.setattr(computer.bot, "smooth_click", lambda fn, x, y: fn("click", dict(x=x, y=y)))
    result = app.send_click(before, (462, 307, 97, 17))
    assert result["ok"] is True and result["clicked"] is True
    assert worker.call_count == 1

def test_stash_pair_is_not_a_path_or_drop_target(monkeypatch,tmp_path):
    from play_runtime import poe2_quest_goal_matcher as goal
    features=dict(goal._label_features())
    rng=np.random.default_rng(34)
    for key,width in (("guild",48),("stash",30)):
        features[key]=rng.integers(0,210,(12,width),np.uint8)
    monkeypatch.setattr(goal,"_label_features",lambda:features)
    frame=np.full((576,960,3),115,np.uint8)
    frame[240:252,378:426]=features["guild"][:,:,None]
    frame[277:289,398:428]=features["stash"][:,:,None]
    zone="모래에 휩쓸린 습지"
    z=computer.bot.build_interaction_zones_bgr(frame,zone_name=zone)
    assert z.forbidden[252,429] and z.forbidden[283,413]
    assert not z.forbidden[325,626]
    monkeypatch.setattr(computer,"find_labels",lambda f:[(378,240,48,12),(398,277,30,12),(275,124,43,12)])
    app=computer.GameComputer(tmp_path,threading.Event())
    assert not app.offer(frame,10)
    assert {p["text"] for p in goal._match_local_labels(frame)[1]}>={"길드 보관함","보관함"}
    frame[240:252,378:426]=115
    assert not computer.bot.build_interaction_zones_bgr(frame,zone_name=zone).forbidden[252,429]
    monkeypatch.setattr(computer,"find_labels",lambda f:[(275,124,43,12)])
    assert list(app.offer(frame,20).values())==[(275,124,43,12)]


def test_stash_title_needs_two_close_buttons_inventory_and_exact_text(monkeypatch):
    from unittest.mock import Mock
    import ui_header_detector as ui
    from play_runtime import panels,poe2_quest_goal_matcher as goals
    reader=Mock()
    monkeypatch.setattr(goals,"PersistentWinRtOcr",lambda lang:reader)
    frame=np.zeros((576,960,3),np.uint8)
    visible={"inventory","social"}
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState(visible))
    reader.recognize_bgr.return_value=[{"text":"길드 보관함"}]
    assert not panels.stash_title(frame)
    monkeypatch.setattr(panels,"close_point",lambda f,x,y:(x,y) in ((327,51),(938,51)))
    assert panels.stash_title(frame)=="guild_stash"
    for text in ("소셜","거래하기","길드","보관함","길드 보관함 기타"):
        reader.recognize_bgr.return_value=[{"text":text}]
        assert not panels.stash_title(frame)
    visible.clear()
    visible.update(("inventory","stash"))
    reader.recognize_bgr.return_value=[{"text":"보관함"}]
    assert panels.stash_title(frame)=="stash"
    visible.add("passive")
    assert not panels.stash_title(frame)


def test_auto_pause_only_closes_verified_unplanned_stash(monkeypatch,tmp_path):
    from unittest.mock import Mock
    from play_runtime import state
    monkeypatch.setattr(state,"ROOT",tmp_path)
    app=computer.GameComputer(tmp_path,threading.Event())
    frame=np.zeros((576,960,3),np.uint8)
    latest=frame.copy()
    shot=dict(imageWidth=960,imageHeight=576,cropWidth=960,cropHeight=576)
    monkeypatch.setattr(computer,"read",lambda _:dict(mode="UI_OPEN_SAFE_PAUSE"))
    monkeypatch.setattr(computer.bot,"game_window_matches",lambda _:True)
    monkeypatch.setattr(computer.bot,"smooth_click",lambda fn,x,y,**kw:fn("click",dict(x=x,y=y)))
    worker=Mock(return_value={"ok":True})
    monkeypatch.setattr(computer.bot,"call_worker",worker)
    monkeypatch.setattr(computer,"checkpoint_map",lambda f:False)
    monkeypatch.setattr(computer,"stash_title",lambda f:"guild_stash" if f is not None else "")
    app.ready=lambda:True
    app.capture=Mock(side_effect=[(shot,frame),(shot,latest)])
    app.inspect("")
    worker.assert_called_once_with("click",{"x":327,"y":51})
    worker.reset_mock()
    app.capture=lambda:(shot,latest)
    app.manual=True
    app.inspect("")
    app.manual=False
    app.gear_reference=frame.copy()
    latest[100:140,680:706]=123
    app.inspect("")
    worker.assert_not_called()


def test_unexpected_stash_rechecks_live_title_and_respects_manual_state(tmp_path,monkeypatch):
    from unittest.mock import Mock
    app=computer.GameComputer(tmp_path,threading.Event())
    frame=np.zeros((576,960,3),np.uint8)
    app.ready=lambda:True
    app.capture=lambda:({},frame)
    monkeypatch.setattr(computer.bot,"game_window_matches",lambda _:True)
    monkeypatch.setattr(computer.bot,"smooth_click",lambda fn,x,y,**kw:fn("click",dict(x=x,y=y)))
    worker=Mock(return_value={"ok":True})
    monkeypatch.setattr(computer.bot,"call_worker",worker)
    monkeypatch.setattr(computer,"stash_title",Mock(side_effect=["guild_stash","stash"]))
    assert not app.close_unplanned_stash({},frame)
    monkeypatch.setattr(computer,"stash_title",lambda f:"stash")
    app.storage="deposit"
    assert not app.close_unplanned_stash({},frame)
    app.storage=None
    app.stop.set()
    assert not app.close_unplanned_stash({},frame)
    worker.assert_not_called()

def test_stash_does_not_claim_closed_before_field_frame(monkeypatch,tmp_path):
    from unittest.mock import Mock
    import ui_header_detector as ui
    app=computer.GameComputer(tmp_path,threading.Event())
    frame=np.full((576,960,3),53,np.uint8)
    open_field=np.full_like(frame,124)
    app.ready=lambda:True
    app.capture=Mock(side_effect=[({},frame),({},frame),({},frame),({},frame),({},open_field)])
    monkeypatch.setattr(computer,"read",lambda _:{"mode":"UI_OPEN_SAFE_PAUSE"})
    monkeypatch.setattr(computer,"stash_title",lambda f:"guild_stash" if f is frame else None)
    monkeypatch.setattr(computer,"log_event",Mock())
    monkeypatch.setattr(computer.bot,"game_window_matches",lambda _:True)
    monkeypatch.setattr(computer.bot,"smooth_click",lambda fn,x,y,**kw:fn("click",dict(x=x,y=y)))
    monkeypatch.setattr(computer.bot,"call_worker",Mock(return_value={"ok":True}))
    monkeypatch.setattr(computer.bot,"is_active_ingame_hud_bgr",lambda f:f is open_field)
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState({"social","inventory"} if f is frame else set()))
    app.inspect("")
    assert not any(e.args[1]=="unexpected_stash_closed" for e in computer.log_event.call_args_list)
    app.inspect("")
    assert not app.manual and not (tmp_path/"panel_hold.flag").exists()
    app.inspect("")
    assert not app.inventory_opened and not app.manual
    assert computer.bot.call_worker.call_count==2
    assert sum(e.args[1]=="unexpected_stash_closed" for e in computer.log_event.call_args_list)==1


def test_unplanned_stash_rejects_gear_change_during_mouse_move(monkeypatch,tmp_path):
    from unittest.mock import Mock
    app=computer.GameComputer(tmp_path,threading.Event())
    base=np.full((576,960,3),54,np.uint8)
    changed=base.copy()
    changed[110:158,660:691]=210
    app.ready=lambda:True
    app.capture=lambda:({},changed)
    monkeypatch.setattr(computer,"stash_title",lambda f:"guild_stash")
    monkeypatch.setattr(computer.bot,"game_window_matches",lambda _:True)
    monkeypatch.setattr(computer.bot,"smooth_click",lambda fn,x,y,**kw:fn("click",dict(x=x,y=y)))
    monkeypatch.setattr(computer.bot,"call_worker",Mock())
    assert not app.close_unplanned_stash({},base)
    computer.bot.call_worker.assert_not_called()

def test_local_item_cleanup_uses_only_authorized_cards(tmp_path):
    from unittest.mock import Mock
    app=live.Live(tmp_path,threading.Event(),queue.Queue())
    c=app.computer
    c.service_cards={"unsafe":("move",None)}
    c.ready=Mock(return_value=True)
    c.storage_step=Mock()
    c.next_service=float("inf")
    app.local_storage(c)
    c.storage_step.assert_not_called()


def test_passive_never_applied_from_local_free_text(tmp_path):
    from unittest.mock import Mock
    app=live.Live(tmp_path,threading.Event(),queue.Queue())
    app.computer.inspect=Mock(return_value=None)
    app.messages.put((None,"패시브 변경"))
    app.tick("image")
    assert app.computer.passive_choice is None
    app.computer.inspect.assert_called_once()


def test_live_passive_requires_safe_town_verified_hover_and_one_user_choice(tmp_path,monkeypatch):
    from unittest.mock import Mock
    import ui_header_detector as ui
    app=computer.GameComputer(tmp_path,threading.Event())
    frame=np.zeros((576,960,3),np.uint8)
    app.capture=lambda:({},frame)
    app.ready=lambda:True
    app.safe_field=lambda f:True
    monkeypatch.setattr(computer,"read_latest_zone_from_log",lambda _:"습지")
    monkeypatch.setattr(computer,"find_poe2_log_path",lambda:None)
    monkeypatch.setattr(computer,"log_event",Mock())
    monkeypatch.setattr(computer.bot,"call_worker",Mock(return_value={"ok":True}))
    monkeypatch.setattr(computer.bot,"game_window_matches",lambda _:True)
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState())
    assert not app.passive_step("open")["ok"]
    app.passive_choice="원소 피해 및 감전 확률"
    app.storage="passive"
    assert not app.passive_step("open")["ok"]
    computer.bot.call_worker.assert_not_called()
    monkeypatch.setattr(computer,"read_latest_zone_from_log",lambda _:"아르듀라 카라반")
    assert app.passive_step("open")["ok"]
    computer.bot.call_worker.assert_called_once_with("game_panel",{"panel":"passives"})
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState({"passive"}))
    monkeypatch.setattr(computer.bot,"smooth_move_cursor",lambda fn,x,y,**kw:(x,y))
    monkeypatch.setattr(computer.bot,"smooth_click",lambda fn,x,y,**kw:fn("click",dict(x=x,y=y)))
    monkeypatch.setattr(computer,"passive_points",lambda f:1)
    monkeypatch.setattr(computer,"passive_tooltip",lambda *a:False)
    monkeypatch.setattr(computer,"passive_apply_point",lambda f:None)
    assert not app.passive_step("select",520,240)["ok"]
    assert not app.passive_step("hover",937,35)["ok"]
    assert app.passive_step("hover",520,240)["ok"]
    assert not app.passive_step("select",520,240)["ok"]
    assert not app.passive_step("apply")["ok"]
    assert not app.passive_step("ctrl_click",520,240)["ok"]
    monkeypatch.setattr(computer,"passive_tooltip",lambda f,x,y,n:n==app.passive_choice)
    assert not app.passive_step("select",580,289)["ok"]
    assert app.passive_step("select",520,240)["ok"]
    assert not app.passive_step("select",520,240)["ok"]
    assert not app.passive_step("apply")["ok"]
    monkeypatch.setattr(computer,"passive_apply_point",lambda f:(425,500))
    assert app.passive_step("apply")["ok"]
    assert not app.passive_step("apply")["ok"]
    assert not app.passive_step("select",520,240)["ok"]
    assert not app.manual and not (tmp_path/"panel_hold.flag").exists()

def test_passive_trip_waits_for_safety_and_never_enters_stash(monkeypatch,tmp_path):
    from unittest.mock import Mock
    import ui_header_detector as ui
    app=computer.GameComputer(tmp_path,threading.Event())
    frame=np.full((576,960,3),55,np.uint8)
    source=base64.b64encode(cv2.imencode(".jpg",frame)[1]).decode()
    agent=dict(mode="COMBAT",detectedMonsters=2,lastHpRatio=.9,currentZone="습지")
    monkeypatch.setattr(computer,"read",lambda path:agent)
    monkeypatch.setattr(computer,"log_event",Mock())
    monkeypatch.setattr(computer,"find_poe2_log_path",lambda:None)
    monkeypatch.setattr(computer,"read_latest_zone_from_log",lambda _:"습지")
    monkeypatch.setattr(computer,"marsh_camp",lambda *a:False)
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState())
    app.safe_field=lambda f:True
    app.passive_choice="원소 피해 및 감전 확률"
    app.inspect(source)
    assert not app.busy()
    agent.update(mode="MOVE",detectedMonsters=0,lastHpRatio=.4)
    app.inspect(source)
    assert not app.busy()
    agent.update(lastHpRatio=.9)
    trip=app.inspect(source)
    assert trip and "town_portal" in trip[0]["text"]
    assert app.storage=="town_portal" and not app.manual
    app.storage="enter_portal"
    app.next_service=0
    monkeypatch.setattr(computer,"marsh_camp",lambda *a:True)
    trip=app.inspect(source)
    assert app.storage=="passive" and not app.service_cards
    assert "computer_passive" in trip[0]["text"] and "원소 피해 및 감전 확률" in trip[0]["text"]


def test_passive_points_and_node_matching_cannot_use_a_similar_name(monkeypatch):
    from unittest.mock import Mock
    from play_runtime import panels,poe2_quest_goal_matcher as goal
    f=np.zeros((576,960,3),np.uint8)
    reader=Mock()
    monkeypatch.setattr(goal,"PersistentWinRtOcr",lambda lang:reader)
    reader.recognize_bgr.return_value=[dict(text="스킬 포인트",x=12),dict(text="2",x=100)]
    assert panels.passive_points(f)==2
    reader.recognize_bgr.return_value=[dict(text="12",x=4)]
    assert panels.passive_points(f) is None
    reader.recognize_bgr.return_value=[dict(text="원소 피해 및 감전 확률",x=107,y=45)]
    assert not panels.passive_tooltip(f,558,292,"원소 피해")
    assert not panels.passive_tooltip(f,558,292,"원소 피해 및 감전 확률")
    reader.recognize_bgr.return_value=[dict(text="취소",x=36,y=15,w=20,h=10)]
    assert panels.passive_apply_point(f) is None
    reader.recognize_bgr.return_value=[dict(text="적용",x=36,y=15,w=20,h=10)]
    assert panels.passive_apply_point(f)==(426,500)

def test_passive_gained_only_from_new_system_events(tmp_path):
    from log_watcher import LogEvent
    app=live.Live(tmp_path,threading.Event(),queue.Queue())
    app.passive_events([LogEvent("level",36,"[INFO Client 99] @From Someone: character is now level 36."),
                        LogEvent("quest","거점 활성화","[INFO Client 99] : 거점 활성화")])
    assert app.messages.empty()
    app.passive_events([LogEvent("level",36,"[INFO Client 99] : 토끼 님이 36레벨이 되었습니다.")])
    msg=app.events.get_nowait()
    assert msg[0]=="notice" and "36" in msg[1] and "패시브" in msg[1] and "토끼" not in msg[1]
    app.passive_events([LogEvent("quest","패시브 스킬 포인트 2포인트를 획득했습니다.","[INFO Client 99] : 패시브 스킬 포인트 2포인트를 획득했습니다.")])
    assert "패시브" in app.events.get_nowait()[1]
    assert app.computer.passive_choice is None and not app.computer.busy()


def test_passive_trip_confirms_once_before_close(monkeypatch,tmp_path):
    from unittest.mock import Mock
    import ui_header_detector as ui
    app=computer.GameComputer(tmp_path,threading.Event())
    app.passive_choice="정확한 이름"
    app.storage="passive"
    app.next_service=app.failures=0
    app.passive_open=app.applied=True
    app.points_before=2
    app.origin="아르듀라 카라반"
    frame=np.zeros((576,960,3),np.uint8)
    app.ready=lambda:True
    app.capture=lambda:({},frame)
    app.panel_action=Mock(return_value={"state":"sent"})
    monkeypatch.setattr(computer,"log_event",Mock())
    monkeypatch.setattr(computer,"read_latest_zone_from_log",lambda _:app.origin)
    monkeypatch.setattr(computer,"find_poe2_log_path",lambda:None)
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState({"passive"}))
    monkeypatch.setattr(computer,"passive_points",lambda _:2)
    monkeypatch.setattr(computer,"passive_apply_point",lambda _:None)
    assert not app.passive_step("close")["ok"]
    app.panel_action.assert_not_called()
    assert app.service_prompt(frame,10,app.origin) is None
    monkeypatch.setattr(computer,"passive_points",lambda _:1)
    assert "close" in app.service_prompt(frame,14,app.origin)[0]["text"]
    assert "close" in app.service_prompt(frame,27,app.origin)[0]["text"]
    assert app.passive_step("close")["ok"]
    assert not app.passive_choice and not app.storage
    assert sum(e.args[1]=="passive_verified" for e in computer.log_event.call_args_list)==1

def test_wrong_guild_panel_during_storage_never_becomes_deposit(tmp_path,monkeypatch):
    from unittest.mock import Mock
    import ui_header_detector as ui
    app=computer.GameComputer(tmp_path,threading.Event())
    frame=np.full((576,960,3),37,np.uint8)
    app.storage="open_stash"
    app.stash_opened=True
    app.next_service=app.failures=0
    app.gear_reference=frame.copy()
    shot=dict(imageWidth=960,imageHeight=576,cropWidth=960,cropHeight=576)
    app.capture=lambda:(shot,frame)
    app.ready=lambda:True
    monkeypatch.setattr(computer,"log_event",Mock())
    monkeypatch.setattr(computer.bot,"call_worker",Mock(return_value={"ok":True}))
    monkeypatch.setattr(computer.bot,"game_window_matches",lambda _:True)
    monkeypatch.setattr(computer.bot,"smooth_click",lambda fn,x,y,**kw:fn("click",dict(x=x,y=y)))
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState({"inventory","social"}))
    monkeypatch.setattr(computer,"stash_title",lambda f:"guild_stash")
    assert not app.service_prompt(frame,10,"습지")
    computer.bot.call_worker.assert_called_once_with("click",{"x":327,"y":51})
    assert app.storage=="open_stash" and not app.stash_opened and not app.service_cards


def test_stash_pair_offers_only_ocr_verified_personal_label(monkeypatch):
    from unittest.mock import Mock
    from play_runtime import panels,poe2_quest_goal_matcher as goals
    f=np.full((576,960,3),82,np.uint8)
    reader=Mock()
    monkeypatch.setattr(goals,"PersistentWinRtOcr",lambda lang:reader)
    monkeypatch.setattr(goals,"stash_pair",lambda _:((402,246),(413,283)))
    reader.recognize_bgr.side_effect=lambda img,upscale:([{"text":"보관함"}] if img.shape[:2]==(18,64) else [])
    assert panels.service_label(f,"open_stash","모래에 휩쓸린 습지")== (413,283)
    reader.recognize_bgr.side_effect=lambda *a,**k:[{"text":"길드 보관함"}]
    assert not panels.service_label(f,"open_stash","모래에 휩쓸린 습지")

def test_gemini_unique_claim_needs_filtered_item_colors_across_the_label(tmp_path,monkeypatch):
    from unittest.mock import Mock
    app=computer.GameComputer(tmp_path,threading.Event())
    monkeypatch.setattr(computer,"log_event",Mock())
    app.send_click=Mock(return_value={"ok":True})
    frame=np.full((576,960,3),24,np.uint8)
    frame[192:201,414:424]=(40,91,156)
    app.cards={"u":(400,190,42,13)}
    app.image=frame
    app.until=10
    assert not app.pick("u","unique",1)["ok"]
    app.send_click.assert_not_called()
    for fg,bg in [((0,0,0),(37,96,188)),((37,96,188),(13,13,53)),((255,255,255),(37,96,188)),
                  ((0,0,255),(255,255,255)),((255,255,0),(255,0,255))]:
        f=drop_test_frame("unique",fg,bg)
        app.cards={"u":computer.find_labels(f)[0]}
        app.image=f
        app.until=10
        assert app.pick("u","unique",1)["ok"]


def test_loot_receipt_preserves_before_and_after_stacks_as_bag_only(tmp_path):
    app=computer.GameComputer(tmp_path,threading.Event())
    before=np.zeros((576,960,3),np.uint8)
    before[321:345,623:646]=58
    after=before.copy()
    after[324:330,625:628]=195
    app.gear_reference=after
    receipt=app.save_pickup("currency",drop_test_frame("orb",(0,0,0),(180,206,245)),(462,307,97,17),True,before)
    a=cv2.imread(str(tmp_path/receipt["before"]))
    b=cv2.imread(str(tmp_path/receipt["bag"]))
    assert a.shape==b.shape==(135,324,3) and b[5,4,0]>a[5,4,0]+80

def test_no_audio_connection_on_start(tmp_path):
    app=live.Live(tmp_path,threading.Event(),queue.Queue())
    assert not hasattr(app,"session") and not hasattr(live,"websocket")

def test_scattered_ice_and_sand_edges_are_not_a_menu():
    f=np.full((576,960,3),90,np.uint8)
    for i in range(7):
        f[141+23*i:157+23*i,398:566:2]=160
        f[141+23*i:157+23*i,399:566:2]=30
    assert not computer.bot.detect_any_ui_panel_open_bgr(f)
    for i in range(7):
        f[141+23*i:157+23*i,398:566]=30
    assert computer.bot.detect_any_ui_panel_open_bgr(f)

def test_flask_excluded_even_if_rare_or_unique():
    from unittest.mock import Mock
    reader=Mock()
    for name in ("고급 생명력 플라스크","마나 플라스크","생명력 플라스 크","Ultimate Life Flask"):
        reader.recognize_bgr.return_value=[{"text":name}]
        assert computer.read_drop_text(reader,np.zeros((20,80,3),np.uint8))=="flask"


def test_wide_blue_item_cannot_be_clicked_as_currency_or_gem(tmp_path,monkeypatch):
    from unittest.mock import Mock
    app=computer.GameComputer(tmp_path,threading.Event())
    monkeypatch.setattr(computer,"log_event",Mock())
    app.send_click=Mock(return_value={"ok":True})
    for category in ("currency","gem","rare"):
        app.image=np.zeros((576,960,3),np.uint8)
        app.image[200:224,240:360]=(220,140,125)
        app.cards={"blue":(240,200,120,24)}
        app.until=20
        assert not app.pick("blue",category,10)["ok"]
    app.send_click.assert_not_called()

def test_checkpoint_map_recovers_truncated_title_only_after_full_match(monkeypatch):
    from unittest.mock import Mock
    from play_runtime import panels,poe2_quest_goal_matcher as goal
    reader=Mock()
    monkeypatch.setattr(goal,"PersistentWinRtOcr",lambda lang:reader)
    monkeypatch.setattr(panels,"close_point",lambda *a:True)
    f=np.zeros((576,960,3),np.uint8)
    reader.recognize_bgr.side_effect=lambda img,upscale:[dict(text="체크포인트" if upscale==5 else "크포인트")]
    assert panels.checkpoint_map(f)
    reader.recognize_bgr.side_effect=lambda img,upscale:[dict(text="크포인트")]
    assert not panels.checkpoint_map(f)

def test_checkpoint_resamples_delay_and_rechecks_screen_before_moving(tmp_path,monkeypatch):
    from unittest.mock import Mock
    app=computer.GameComputer(tmp_path,threading.Event())
    app.stop=Mock()
    app.stop.is_set.return_value=False
    app.stop.wait.side_effect=[False,False,True]
    app.ready=lambda:True
    frame=np.zeros((576,960,3),np.uint8)
    app.capture=Mock(side_effect=[({},frame),({},frame),({},None)])
    monkeypatch.setattr(computer,"checkpoint_map",lambda f:f is frame)
    monkeypatch.setattr(computer.bot,"human_delay",Mock(side_effect=[.36,.88,.53]))
    monkeypatch.setattr(computer.bot,"smooth_click",Mock(side_effect=lambda fn,*a,**kw:fn("click",{})))
    monkeypatch.setattr(computer.bot,"game_window_matches",lambda s:True)
    monkeypatch.setattr(computer.bot,"call_worker",Mock(return_value={"ok":True}))
    assert app.close_checkpoint({},frame)
    assert not app.close_checkpoint({},frame)
    assert not app.close_checkpoint({},frame)
    assert [a.args[0] for a in app.stop.wait.call_args_list]==[.36,.88,.53]
    computer.bot.smooth_click.assert_called_once()
    computer.bot.call_worker.assert_called_once()

def test_loot_receipt_distinguishes_missing_gear_and_schedules_early_cleanup(tmp_path,monkeypatch):
    from unittest.mock import Mock
    app=computer.GameComputer(tmp_path,threading.Event())
    monkeypatch.setattr(computer,"log_event",Mock())
    app.gear_reference=np.zeros((576,960,3),np.uint8)
    app.gear_reference[320:401,622:946]=110
    app.pick_baseline=app.gear_reference.copy()
    app.begin_storage=Mock()
    app.save_pickup=Mock(return_value={"label":"proof.jpg"})
    for category,gone,delta,stack,expected in [
        ("rare",False,0,[],"label_remains"),
        ("rare",True,0,[],"unverified"),
        ("currency",True,0,[[0,4]],"stack_changed"),
        ("rare",True,3,[],"new_cells")]:
        f=drop_test_frame("rare",(0,255,255),(0,42,42))
        app.cards={"a":computer.find_labels(f)[0]}
        app.image=f
        app.until=10
        app.send_click=Mock(return_value=dict(ok=True,clicked=True,labelGone=gone,stackChanges=stack,
            inventory=dict(newCells=delta,free=16,gearUnchanged=True)))
        result=app.pick("a",category,1)
        assert result["pickupStatus"]==expected
        assert result["roomForLargeItem"] is False
        app.begin_storage.assert_called_with(needs_equipment_space=category in ("rare","unique"))
    assert app.save_pickup.call_count==4

def test_gemini_field_bag_review_requires_matching_hold_and_verified_close(tmp_path,monkeypatch):
    import json,datetime,ui_header_detector as ui
    from unittest.mock import Mock
    flag=tmp_path/"panel_hold.flag"
    flag.touch()
    app=computer.GameComputer(tmp_path,threading.Event())
    assert not app.field_bag_hold()
    stamp=datetime.datetime.fromtimestamp(flag.stat().st_mtime).astimezone().isoformat()
    (tmp_path/"session.jsonl").write_text(json.dumps(dict(event="bag_blocked",time=stamp,
        reason="장착 상태를 확인할 수 없어 소지품을 열어 둡니다.")),encoding="utf8")
    assert app.field_bag_hold()
    frame=np.zeros((576,960,3),np.uint8)
    app.ready=lambda:True
    app.capture=lambda:({},frame)
    app.stop.wait=lambda _:False
    app.panel_action=Mock(return_value={"state":"sent"})
    field=np.ones_like(frame)
    monkeypatch.setattr(computer.bot,"is_active_ingame_hud_bgr",lambda f:f is field)
    monkeypatch.setattr(computer.bot,"detect_any_ui_panel_open_bgr",lambda f:f is frame)
    monkeypatch.setattr(ui,"detect_ui_headers",lambda f:ui.UiHeaderState({"inventory"} if f is frame else set()))
    monkeypatch.setattr(computer,"close_point",lambda *a:True)
    monkeypatch.setattr(computer,"log_event",Mock())
    assert not app.finish_bag_review(False)["ok"]
    app.panel_action.assert_not_called()
    assert not app.finish_bag_review(True)["ok"] and flag.exists()
    app.capture=Mock(side_effect=[({},frame),({},field)])
    assert app.finish_bag_review(True)["ok"] and not flag.exists() and not app.manual

def test_portal_backoff_applies_to_loot_trigger_too(tmp_path,monkeypatch):
    from unittest.mock import Mock
    app=computer.GameComputer(tmp_path,threading.Event())
    app.gear_reference=np.full((576,960,3),100,np.uint8)
    app.portal_retry_at=150
    monkeypatch.setattr(computer.time,"monotonic",lambda:120)
    monkeypatch.setattr(computer,"find_poe2_log_path",lambda:None)
    monkeypatch.setattr(computer,"read_latest_zone_from_log",lambda _: "field")
    monkeypatch.setattr(computer,"log_event",Mock())
    app.begin_storage(True)
    assert app.storage is None
    monkeypatch.setattr(computer.time,"monotonic",lambda:151)
    app.begin_storage(True)
    assert app.storage=="town_portal"


def test_passive_tooltip_matches_korean_stat_with_ocr_allocate_and_rejects_similar(monkeypatch):
    from unittest.mock import Mock
    from play_runtime import panels, poe2_quest_goal_matcher as goal
    f = np.zeros((576, 960, 3), np.uint8)
    reader = Mock()
    monkeypatch.setattr(goal, "PersistentWinRtOcr", lambda lang: reader)

    reader.recognize_bgr.return_value = [
        {"text": "동결 축적 15% 증가"},
        {"text": "클릭하여 할당"},
    ]
    assert panels.passive_tooltip(f, 400, 260, "동결 축적")
    assert panels.passive_tooltip(f, 400, 260, "동결축적")
    assert panels.passive_tooltip(f, 20, 60, "동결 축적")

    reader.recognize_bgr.return_value = [{"text": "동결 축적 15% 증가"}]
    assert not panels.passive_tooltip(f, 400, 260, "동결 축적")

    reader.recognize_bgr.return_value = [
        {"text": "원소 피해 및 감전 확률"},
        {"text": "클릭하여 할당"},
    ]
    assert not panels.passive_tooltip(f, 400, 260, "원소 피해")
    assert panels.passive_tooltip(f, 400, 260, "원소 피해 및 감전 확률")


def test_passive_tooltip_matches_prefixed_conditional_freeze_and_compound_suffix(monkeypatch):
    from unittest.mock import Mock
    from play_runtime import panels, poe2_quest_goal_matcher as goal

    f = np.zeros((576, 960, 3), np.uint8)
    reader = Mock()
    monkeypatch.setattr(goal, "PersistentWinRtOcr", lambda lang: reader)

    # Title + conditional stat line + allocate prompt
    reader.recognize_bgr.return_value = [
        {"text": "강화된 공격 동결 축적"},
        {"text": "강화된 공격 시 동결 축적 20% 증가"},
        {"text": "클릭하여 할당"},
    ]
    assert panels.passive_tooltip(f, 596, 201, "동결 축적")

    # Conditional stat line only + allocate prompt
    reader.recognize_bgr.return_value = [
        {"text": "강화된 공격 시 동결 축적 20% 증가"},
        {"text": "클릭하여 할당"},
    ]
    assert panels.passive_tooltip(f, 596, 201, "동결 축적")

    # Title only + allocate prompt
    reader.recognize_bgr.return_value = [
        {"text": "강화된 공격 동결 축적"},
        {"text": "클릭하여 할당"},
    ]
    assert panels.passive_tooltip(f, 596, 201, "동결 축적")

    # Compound node title ending with target after "및"
    for title in ("공격 냉기 피해 및 동결 축적", "원소 피해 및 동결 축적"):
        reader.recognize_bgr.return_value = [
            {"text": title},
            {"text": "클릭하여 할당"},
        ]
        assert panels.passive_tooltip(f, 596, 201, "동결 축적")

    # Unallocatable (no allocate prompt) must still be rejected
    reader.recognize_bgr.return_value = [
        {"text": "강화된 공격 동결 축적"},
        {"text": "강화된 공격 시 동결 축적 20% 증가"},
    ]
    assert not panels.passive_tooltip(f, 596, 201, "동결 축적")

    # Existing rejection cases remain rejected
    reader.recognize_bgr.return_value = [
        {"text": "원소 피해 및 감전 확률"},
        {"text": "클릭하여 할당"},
    ]
    assert not panels.passive_tooltip(f, 400, 260, "원소 피해")
    assert panels.passive_tooltip(f, 400, 260, "원소 피해 및 감전 확률")

    reader.recognize_bgr.return_value = [
        {"text": "동결 한계치 15% 증가"},
        {"text": "클릭하여 할당"},
    ]
    assert not panels.passive_tooltip(f, 400, 260, "동결 축적")


def test_live_local_passive_end_to_end_camp_zero_points_and_not_found(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import ui_header_detector as ui
    from play_runtime import panels, poe2_quest_goal_matcher as goal

    client = live.Live(tmp_path, threading.Event(), queue.Queue())
    app = client.computer
    frame = np.zeros((576, 960, 3), np.uint8)
    shot = {"imageWidth": 960, "imageHeight": 576, "cropWidth": 960, "cropHeight": 576}
    source = base64.b64encode(cv2.imencode(".jpg", frame)[1]).decode()

    agent = {"mode": "MOVE", "detectedMonsters": 0, "bossPattern": False, "lastHpRatio": 0.95, "currentZone": "모래에 휩쓸린 습지"}
    monkeypatch.setattr(computer, "read", lambda p: agent)
    monkeypatch.setattr(computer, "find_poe2_log_path", lambda: None)
    monkeypatch.setattr(computer, "read_latest_zone_from_log", lambda p: "모래에 휩쓸린 습지")
    monkeypatch.setattr(computer, "marsh_camp", lambda f, z: True)
    monkeypatch.setattr(computer, "close_point", lambda f, x, y: (x, y) == (612, 32))
    monkeypatch.setattr(computer, "log_event", Mock())
    monkeypatch.setattr(live, "log_event", computer.log_event)

    app.ready = lambda: True
    app.safe_field = lambda f: True
    app.capture = lambda: (shot, frame)

    worker = Mock(return_value={"ok": True})
    monkeypatch.setattr(computer.bot, "call_worker", worker)
    monkeypatch.setattr(computer.bot, "game_window_matches", lambda s: True)
    monkeypatch.setattr(computer.bot, "smooth_move_cursor", lambda fn, x, y, **kw: (x, y))
    monkeypatch.setattr(computer.bot, "smooth_click", lambda fn, x, y, **kw: fn("click", {"x": x, "y": y}))

    visible = set()
    monkeypatch.setattr(ui, "detect_ui_headers", lambda f: ui.UiHeaderState(set(visible)))

    points_state = {"val": 2}
    apply_pt_state = {"val": None}
    reader = Mock()
    monkeypatch.setattr(goal, "PersistentWinRtOcr", lambda lang: reader)
    monkeypatch.setattr(panels, "passive_points", lambda f: points_state["val"])
    monkeypatch.setattr(computer, "passive_points", lambda f: points_state["val"])
    monkeypatch.setattr(panels, "passive_apply_point", lambda f: apply_pt_state["val"])
    monkeypatch.setattr(computer, "passive_apply_point", lambda f: apply_pt_state["val"])
    monkeypatch.setattr(panels, "passive_tooltip", lambda f, x, y, n: n == "동결 축적" and (x, y) == (400, 260))
    monkeypatch.setattr(computer, "passive_tooltip", lambda f, x, y, n: n == "동결 축적" and (x, y) == (400, 260))

    # Fixed transform projecting node (-10954.12, -597.77) to (400, 260)
    fake_tf = SimpleNamespace(tree_to_img=lambda rx, ry: (400.0, 260.0) if abs(rx - (-10954.12)) < 1.0 else (10.0, 10.0))
    client.passive_tracker = SimpleNamespace(
        estimate_transform=lambda f: fake_tf,
        build_node_response_map=lambda f: np.zeros((576, 960), np.float32),
    )

    clock = [100.0]
    monkeypatch.setattr(live.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(computer.time, "monotonic", lambda: clock[0])

    # Free/blocked commands must not set passive_choice
    for bad in ("패시브 변경", "패시브 초기화", "패시브 환불"):
        client.messages.put((None, bad))
        client.tick(source)
        assert app.passive_choice is None

    # Valid command -> camp direct open (no portal)
    client.messages.put((None, "패시브 동결 축적"))
    client.tick(source)
    assert app.passive_choice == "동결 축적"
    assert app.storage == "passive"
    assert not app.passive_portaled
    worker.assert_called_with("game_panel", {"panel": "passives"})

    # Panel opens -> search first, then hover candidate
    visible.add("passive")
    clock[0] += 1.0
    client.tick(source)
    assert client.passive_searched
    assert (tmp_path / "passive_open_latest.jpg").is_file()
    assert any(e.args[1] == "passive_search_typed" for e in computer.log_event.call_args_list)
    assert app.hover is None

    clock[0] += 0.5
    client.tick(source)
    assert app.hover[:2] == (400, 260)

    # Hover verified -> select
    clock[0] += 0.5
    client.tick(source)
    assert app.selected and app.points_before == 2

    # Selected -> apply
    apply_pt_state["val"] = (425, 500)
    clock[0] += 0.6
    client.tick(source)
    assert app.applied

    # Applied -> service_prompt verifies point decrement & apply button gone, then closes with (612, 32)
    points_state["val"] = 1
    apply_pt_state["val"] = None
    # Verify service_prompt never triggers block_storage even when called >5 times while passive_open
    for _ in range(7):
        app.next_service = 0.0
        app.service_prompt(frame, clock[0], "모래에 휩쓸린 습지")
    assert not app.manual

    clock[0] += 0.7
    client.tick(source)
    assert app.points_before is None
    assert app.storage is None
    assert not app.in_camp
    assert not app.passive_choice
    assert not app.manual and not (tmp_path / "panel_hold.flag").exists()
    assert any(e.args[1] == "passive_verified" for e in computer.log_event.call_args_list)
    assert ("click", {"x": 612, "y": 32}) in [(c.args[0], c.args[1]) for c in worker.call_args_list]

    # Case: 0 points -> safe close without panel_hold
    visible.clear()
    app.passive_open = False
    points_state["val"] = 0
    clock[0] += 2.0
    client.messages.put((None, "패시브 동결 축적"))
    client.tick(source)
    visible.add("passive")
    clock[0] += 1.0
    client.tick(source)
    assert app.storage is None
    assert not app.manual and not (tmp_path / "panel_hold.flag").exists()

    # Case: node not found after 3 zoom_outs -> passive_not_found + safe close without panel_hold
    visible.clear()
    app.passive_open = False
    points_state["val"] = 1
    client.passive_tracker = False
    monkeypatch.setattr("passive_vision.PassiveVisionTracker.detect_node_peaks", staticmethod(lambda r, max_peaks=45: np.zeros((0, 3))))
    clock[0] += 2.0
    client.messages.put((None, "패시브 없는노드"))
    client.tick(source)
    visible.add("passive")
    for _ in range(5):
        clock[0] += 1.0
        client.tick(source)
    assert client.passive_zooms == 0
    assert not client.passive_searched
    assert (tmp_path / "passive_not_found_latest.jpg").is_file()
    assert app.storage is None
    assert not app.manual and not (tmp_path / "panel_hold.flag").exists()
    assert any(e.args[1] == "passive_not_found" for e in computer.log_event.call_args_list)


def test_passive_step_search_requires_open_passive_panel_and_types_query(tmp_path, monkeypatch):
    from unittest.mock import Mock
    import ui_header_detector as ui

    app = computer.GameComputer(tmp_path, threading.Event())
    frame = np.zeros((576, 960, 3), np.uint8)
    shot = {"imageWidth": 960, "imageHeight": 576, "cropWidth": 960, "cropHeight": 576}
    app.capture = lambda: (shot, frame)
    app.ready = lambda: True
    app.stop.wait = lambda _: False
    app.passive_choice = "동결 축적!"
    app.storage = "passive"
    app.origin = "아르듀라 카라반"

    monkeypatch.setattr(computer, "find_poe2_log_path", lambda: None)
    monkeypatch.setattr(computer, "read_latest_zone_from_log", lambda _: "아르듀라 카라반")
    monkeypatch.setattr(computer, "log_event", Mock())
    worker = Mock(return_value={"ok": True})
    monkeypatch.setattr(computer.bot, "call_worker", worker)
    monkeypatch.setattr(computer.bot, "game_window_matches", lambda _: True)
    monkeypatch.setattr(computer.bot, "smooth_click", lambda fn, x, y, **kw: fn("click", {"x": x, "y": y}))

    visible = set()
    monkeypatch.setattr(ui, "detect_ui_headers", lambda f: ui.UiHeaderState(set(visible)))

    # Rejected when passive panel is closed or header mismatch
    assert not app.passive_step("search")["ok"]
    app.passive_open = True
    assert not app.passive_step("search")["ok"]
    visible.add("inventory")
    assert not app.passive_step("search")["ok"]
    worker.assert_not_called()

    # Accepted when passive_open=True and panels == {"passive"}
    visible.clear()
    visible.add("passive")
    app.hover = (400, 260, 1.0)
    res = app.passive_step("search")
    assert res == {"ok": True, "sent": "search"}
    assert app.hover is None
    assert [(c.args[0], c.args[1]) for c in worker.call_args_list] == [
        ("click", {"x": 885, "y": 133}),
        ("market_text", {"text": "동결 축적"}),
    ]

    # Rejected when query is shorter than 2 characters after sanitization
    app.passive_choice = "!"
    assert not app.passive_step("search")["ok"]


def test_local_passive_search_ring_priority_and_zoom_out_failure_preserves_tried(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import ui_header_detector as ui
    from play_runtime import panels

    client = live.Live(tmp_path, threading.Event(), queue.Queue())
    app = client.computer
    frame = np.zeros((576, 960, 3), np.uint8)
    # Draw gold connection near (300, 250) and bright search ring around (300, 250)
    cv2.circle(frame, (340, 250), 10, (40, 150, 210), -1)  # gold in 14..95 donut of (300, 250)
    cv2.circle(frame, (300, 250), 10, (180, 180, 180), 2)  # bright ring in 5..18 donut
    shot = {"imageWidth": 960, "imageHeight": 576, "cropWidth": 960, "cropHeight": 576}
    source = base64.b64encode(cv2.imencode(".jpg", frame)[1]).decode()

    monkeypatch.setattr(computer, "find_poe2_log_path", lambda: None)
    monkeypatch.setattr(computer, "read_latest_zone_from_log", lambda _: "아르듀라 카라반")
    monkeypatch.setattr(computer, "log_event", Mock())
    monkeypatch.setattr(live, "log_event", computer.log_event)
    monkeypatch.setattr(computer, "close_point", lambda f, x, y: (x, y) == (612, 32))

    app.ready = lambda: True
    app.capture = lambda: (shot, frame)
    app.stop.wait = lambda _: False
    app.passive_choice = "동결 축적"
    app.storage = "passive"
    app.passive_open = True

    zoom_ok = {"val": False}

    def fake_worker(action, params):
        if action == "tree_zoom":
            return {"ok": zoom_ok["val"]}
        return {"ok": True}

    worker = Mock(side_effect=fake_worker)
    monkeypatch.setattr(computer.bot, "call_worker", worker)
    monkeypatch.setattr(computer.bot, "game_window_matches", lambda _: True)
    monkeypatch.setattr(computer.bot, "smooth_move_cursor", lambda fn, x, y, **kw: (x, y))
    monkeypatch.setattr(computer.bot, "smooth_click", lambda fn, x, y, **kw: fn("click", {"x": x, "y": y}))
    monkeypatch.setattr(ui, "detect_ui_headers", lambda f: ui.UiHeaderState({"passive"}))
    monkeypatch.setattr(panels, "passive_points", lambda f: 1)
    monkeypatch.setattr(panels, "passive_tooltip", lambda *a: False)

    fake_tf = SimpleNamespace(
        method="constellation",
        tree_to_img=lambda rx, ry: (520.0, 260.0) if abs(rx - (-10954.12)) < 1.0 else (10.0, 10.0),
    )
    client.passive_tracker = SimpleNamespace(
        estimate_transform=lambda f: fake_tf,
        build_node_response_map=lambda f: np.zeros((576, 960), np.float32),
    )
    peaks_state = {"val": np.array([[300.0, 250.0, 10.0]], dtype=np.float64)}
    monkeypatch.setattr("passive_vision.PassiveVisionTracker.detect_node_peaks", staticmethod(lambda r, max_peaks=60: peaks_state["val"]))

    clock = [100.0]
    monkeypatch.setattr(live.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(computer.time, "monotonic", lambda: clock[0])

    # Tick 1: initial search runs once and saves passive_open_latest.jpg
    client.tick(source)
    assert client.passive_searched
    assert (tmp_path / "passive_open_latest.jpg").is_file()
    assert any(e.args[1] == "passive_search_typed" and e.kwargs["ok"] for e in computer.log_event.call_args_list)

    # Tick 2: Priority 0 bright-ring peak (300, 250) chosen before Priority 1 transform (520, 260)
    clock[0] += 0.5
    client.tick(source)
    assert client.passive_tried == [(300, 250)]

    # Tick 3: Priority 1 transform candidate (520, 260) chosen next
    clock[0] += 0.5
    client.tick(source)
    assert client.passive_tried == [(300, 250), (520, 260)]

    # Tick 4: No more candidates -> zoom_out fails (ok=False) -> passive_tried must NOT be cleared!
    clock[0] += 0.5
    client.tick(source)
    assert client.passive_zooms == 1
    assert client.passive_tried == [(300, 250), (520, 260)]

    # Tick 5: Still no untried candidates -> no duplicate hover; tries zoom_out again with ok=True -> passive_tried cleared!
    zoom_ok["val"] = True
    clock[0] += 0.6
    client.tick(source)
    assert client.passive_zooms == 2
    assert client.passive_tried == []

    # Tick 6: Now cleared, can hover (300, 250) again on the new zoom level
    clock[0] += 0.6
    client.tick(source)
    assert client.passive_tried == [(300, 250)]
    tf_events = [e for e in computer.log_event.call_args_list if e.args[1] == "passive_transform"]
    assert [(e.kwargs["zoom"], e.kwargs["method"]) for e in tf_events] == [
        (0, "constellation"),
        (1, "constellation"),
        (2, "constellation"),
    ]


def test_local_passive_prioritizes_search_diff_over_static_bright_and_logs_hover_tooltip(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    import ui_header_detector as ui
    from play_runtime import panels, poe2_quest_goal_matcher as goal

    client = live.Live(tmp_path, threading.Event(), queue.Queue())
    app = client.computer

    pre_frame = np.zeros((576, 960, 3), np.uint8)
    # Static bright keystone/node at (400, 200) with gold neighbor at (440, 200)
    cv2.circle(pre_frame, (440, 200), 10, (40, 150, 210), -1)
    cv2.circle(pre_frame, (400, 200), 12, (200, 200, 200), 3)
    # Gold neighbor near (596, 201) at (609, 187), distance ~19.2 (inside 14..85)
    cv2.circle(pre_frame, (609, 187), 5, (40, 150, 210), -1)

    post_frame = pre_frame.copy()
    # Search highlight ring turns on around (596, 201) after search
    cv2.circle(post_frame, (596, 201), 10, (170, 170, 170), 2)

    shot = {"imageWidth": 960, "imageHeight": 576, "cropWidth": 960, "cropHeight": 576}
    cur = {"frame": pre_frame}

    monkeypatch.setattr(computer, "find_poe2_log_path", lambda: None)
    monkeypatch.setattr(computer, "read_latest_zone_from_log", lambda _: "아르듀라 카라반")
    monkeypatch.setattr(computer, "log_event", Mock())
    monkeypatch.setattr(live, "log_event", computer.log_event)

    app.ready = lambda: True
    app.capture = lambda: (shot, cur["frame"])
    app.stop.wait = lambda _: False
    app.passive_choice = "동결 축적"
    app.storage = "passive"
    app.passive_open = True

    worker = Mock(return_value={"ok": True})
    monkeypatch.setattr(computer.bot, "call_worker", worker)
    monkeypatch.setattr(computer.bot, "game_window_matches", lambda _: True)
    monkeypatch.setattr(computer.bot, "smooth_move_cursor", lambda fn, x, y, **kw: (x, y))
    monkeypatch.setattr(computer.bot, "smooth_click", lambda fn, x, y, **kw: fn("click", {"x": x, "y": y}))
    monkeypatch.setattr(ui, "detect_ui_headers", lambda f: ui.UiHeaderState({"passive"}))
    monkeypatch.setattr(panels, "passive_points", lambda f: 1)
    monkeypatch.setattr(computer, "passive_points", lambda f: 1)
    monkeypatch.setattr(panels, "passive_apply_point", lambda f: None)
    monkeypatch.setattr(computer, "passive_apply_point", lambda f: None)

    reader = Mock()
    reader.recognize_bgr.return_value = [
        {"text": "강화된 공격 동결 축적"},
        {"text": "강화된 공격 시 동결 축적 20% 증가"},
        {"text": "클릭하여 할당"},
    ]
    monkeypatch.setattr(goal, "PersistentWinRtOcr", lambda lang: reader)

    client.passive_tracker = SimpleNamespace(
        estimate_transform=lambda f: None,
        build_node_response_map=lambda f: np.zeros((576, 960), np.float32),
    )
    peaks = np.array([[400.0, 200.0, 20.0], [596.0, 201.0, 10.0]], dtype=np.float64)
    monkeypatch.setattr("passive_vision.PassiveVisionTracker.detect_node_peaks", staticmethod(lambda r, max_peaks=60: peaks))

    clock = [100.0]
    monkeypatch.setattr(live.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(computer.time, "monotonic", lambda: clock[0])

    # Tick 1: pre-search saved and search typed
    client.local_passive(app)
    assert client.passive_searched
    assert client.passive_pre_search is not None and client.passive_pre_search.shape == pre_frame.shape

    # Switch to post-search frame -> priority_diff hovers (596, 201) ahead of static bright (400, 200)
    cur["frame"] = post_frame
    clock[0] += 0.5
    client.local_passive(app)
    assert client.passive_tried == [(596, 201)]
    assert app.hover[:2] == (596, 201)

    # Hover cooldown is 0.38s: at +0.30s it must still wait
    clock[0] += 0.30
    client.local_passive(app)
    assert not app.selected

    # At +0.38s total, tooltip OCR runs, logs passive_hover_tooltip, and selects (596, 201)
    clock[0] += 0.10
    client.local_passive(app)
    assert app.selected
    hover_events = [e for e in computer.log_event.call_args_list if e.args[1] == "passive_hover_tooltip"]
    assert len(hover_events) == 1
    assert hover_events[0].kwargs == {
        "x": 596,
        "y": 201,
        "matched": True,
        "lines": ["강화된 공격 동결 축적", "강화된 공격 시 동결 축적 20% 증가", "클릭하여 할당"],
    }


def test_marsh_camp_stash_pair_opens_passive_directly_without_town_portal(tmp_path, monkeypatch):
    from unittest.mock import Mock
    import ui_header_detector as ui

    app = computer.GameComputer(tmp_path, threading.Event())
    frame = np.full((576, 960, 3), 55, np.uint8)
    shot = {"imageWidth": 960, "imageHeight": 576, "cropWidth": 960, "cropHeight": 576}
    source = base64.b64encode(cv2.imencode(".jpg", frame)[1]).decode()
    agent = {
        "mode": "MOVE",
        "detectedMonsters": 0,
        "bossPattern": False,
        "lastHpRatio": 0.95,
        "currentZone": "모래에 휩쓸린 습지",
    }

    monkeypatch.setattr(computer, "read", lambda path: agent)
    monkeypatch.setattr(computer, "find_poe2_log_path", lambda: None)
    monkeypatch.setattr(computer, "read_latest_zone_from_log", lambda _: "모래에 휩쓸린 습지")
    monkeypatch.setattr(computer, "log_event", Mock())
    monkeypatch.setattr(computer, "marsh_camp", lambda f, z: False)
    monkeypatch.setattr(computer.inventory, "in_marsh_camp", lambda f: True)
    monkeypatch.setattr(ui, "detect_ui_headers", lambda f: ui.UiHeaderState())
    worker = Mock(return_value={"ok": True})
    monkeypatch.setattr(computer.bot, "call_worker", worker)
    monkeypatch.setattr(computer.bot, "game_window_matches", lambda s: True)

    app.ready = lambda: True
    app.safe_field = lambda f: True
    app.capture = lambda: (shot, frame)
    app.passive_choice = "동결 축적"

    trip = app.inspect(source)
    assert app.storage == "passive"
    assert app.in_camp is True
    assert app.passive_portaled is False
    assert trip and "town_portal" not in trip[0]["text"] and "computer_passive" in trip[0]["text"]

    res = app.passive_step("open")
    assert res["ok"] is True
    worker.assert_called_once_with("game_panel", {"panel": "passives"})


def test_passive_portal_timeout_switches_in_camp_or_defers_without_hold(tmp_path, monkeypatch):
    from unittest.mock import Mock
    import ui_header_detector as ui

    frame = np.zeros((576, 960, 3), np.uint8)
    monkeypatch.setattr(ui, "detect_ui_headers", lambda f: ui.UiHeaderState())
    monkeypatch.setattr(computer, "marsh_camp", lambda f, z: False)

    # Case 1: in_marsh_camp is True -> switches directly to passive in camp without panel_hold.flag
    camp_dir = tmp_path / "camp"
    camp_dir.mkdir()
    app = computer.GameComputer(camp_dir, threading.Event())
    app.safe_field = lambda f: True
    app.passive_trip = True
    app.passive_portaled = True
    app.passive_choice = "동결 축적"
    app.storage = "enter_portal"
    app.failures = 5
    app.next_service = 0
    app.origin = "모래에 휩쓸린 습지"

    monkeypatch.setattr(computer.inventory, "in_marsh_camp", lambda f: True)
    monkeypatch.setattr(computer, "log_event", Mock())
    res = app.service_prompt(frame, 100.0, "모래에 휩쓸린 습지")
    assert res and "computer_passive" in res[0]["text"]
    assert app.storage == "passive"
    assert app.passive_portaled is False
    assert app.in_camp is True
    assert not app.manual and not (camp_dir / "panel_hold.flag").exists()

    # Case 2: normal field (in_marsh_camp=False, town=False) -> defers without panel_hold.flag
    field_dir = tmp_path / "field"
    field_dir.mkdir()
    app = computer.GameComputer(field_dir, threading.Event())
    app.safe_field = lambda f: True
    app.passive_trip = True
    app.passive_portaled = True
    app.passive_choice = "동결 축적"
    app.storage = "enter_portal"
    app.failures = 5
    app.next_service = 0
    app.origin = "습지"

    monkeypatch.setattr(computer.inventory, "in_marsh_camp", lambda f: False)
    log_mock = Mock()
    monkeypatch.setattr(computer, "log_event", log_mock)
    res = app.service_prompt(frame, 100.0, "습지")
    assert res is None
    assert not app.manual and not (field_dir / "panel_hold.flag").exists()
    assert app.storage is None
    assert app.passive_choice == "동결 축적"
    assert any(e.args[1] == "passive_trip_deferred" for e in log_mock.call_args_list)


def test_field_travel_hold_recovers_enter_portal_wait_without_touching_open_stash_hold(tmp_path, monkeypatch):
    import datetime
    import os
    from unittest.mock import Mock
    import ui_header_detector as ui

    flag = tmp_path / "panel_hold.flag"
    flag.touch()
    stamp = datetime.datetime.fromtimestamp(flag.stat().st_mtime).astimezone().isoformat()
    pid = os.getpid()

    def write_session(phase):
        rows = [
            {"event": "session_started", "time": stamp, "pid": pid},
            {"event": "service_wait", "time": stamp, "pid": pid, "phase": phase, "panels": [], "attempt": 5},
            {
                "event": "bag_blocked",
                "time": stamp,
                "pid": pid,
                "reason": "보관함 또는 포털 위치를 확인할 수 없어 임의 입력을 중지했습니다.",
            },
        ]
        (tmp_path / "session.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf8",
        )

    app = computer.GameComputer(tmp_path, threading.Event())
    app.manual = True
    app.ready = lambda: True
    hud_frame = np.zeros((576, 960, 3), np.uint8)
    app.capture = lambda: ({}, hud_frame)
    visible = set()
    monkeypatch.setattr(ui, "detect_ui_headers", lambda f: ui.UiHeaderState(set(visible)))
    monkeypatch.setattr(computer.bot, "is_active_ingame_hud_bgr", lambda f: f is hud_frame)
    monkeypatch.setattr(computer, "log_event", Mock())

    # open_stash wait must NOT be treated as field_travel_hold (keeps automatic_stash_hold intact)
    write_session("open_stash")
    assert app.automatic_stash_hold() is True
    assert app.field_travel_hold() is False
    assert app.recover_field_travel_hold() == {"ok": False}
    assert flag.exists() and app.manual

    # enter_portal wait IS recovered by recover_field_travel_hold only when no UI panels are open
    write_session("enter_portal")
    assert app.automatic_stash_hold() is False
    assert app.field_travel_hold() is True

    visible.add("inventory")
    assert app.recover_field_travel_hold() == {"ok": False}
    assert flag.exists() and app.manual

    visible.clear()
    assert app.recover_field_travel_hold() == {"ok": True}
    assert not flag.exists() and not app.manual


def test_enter_portal_clicks_over_bright_halo_and_refreshes_shifted_label(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from play_runtime import panels

    frame = np.full((576, 960, 3), 135, np.uint8)  # bright sunlit desert sand > 108 mean
    cv2.putText(frame, "TOWN", (458, 204), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 2)
    before = frame.copy()
    # Simulate slightly shifted portal frame on action capture
    shifted = np.full((576, 960, 3), 135, np.uint8)
    cv2.putText(shifted, "TOWN", (472, 204), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (25, 25, 25), 2)

    app = computer.GameComputer(tmp_path, threading.Event())
    app.ready = lambda: True
    app.safe_field = lambda f: True
    app.capture = lambda: ({"gameHwnd": 1}, shifted)
    app.storage = "enter_portal"
    app.origin = "모래에 휩쓸린 습지"
    monkeypatch.setattr(computer, "read_latest_zone_from_log", lambda p: "모래에 휩쓸린 습지")
    monkeypatch.setattr(computer.bot, "game_window_matches", lambda s: True)
    monkeypatch.setattr(computer.bot, "img_to_screen_xy", lambda x, y, s: (x, y))
    monkeypatch.setattr(computer.bot, "smooth_click", lambda g, x, y: {"ok": True, "clicked": (x, y)})
    monkeypatch.setattr(panels, "service_label", lambda f, a, o: (485, 200))
    monkeypatch.setattr(computer, "log_event", Mock())

    res = app.storage_action("enter_portal", before, (470, 200))
    assert res == {"ok": True}

