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
