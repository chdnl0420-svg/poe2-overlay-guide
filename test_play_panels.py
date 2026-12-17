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
    schemas={t["name"]:set(t["parameters"]["properties"]) for t in live.TOOLS}
    assert schemas.get("computer_storage")=={"target_id"}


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
