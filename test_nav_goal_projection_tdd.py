from __future__ import annotations

import math

import cv2
import numpy as np

from play_runtime import poe2_local_reflex_bot as bot
from play_runtime import poe2_monster_debug_overlay as ov
from play_runtime import tab_atlas


def _corridor_walls(w: int = 360, h: int = 240) -> np.ndarray:
    mask = np.zeros((h, w), np.uint8)
    cv2.rectangle(mask, (20, 40), (340, 200), 255, 2)
    cv2.line(mask, (110, 40), (110, 105), 255, 2)
    cv2.line(mask, (220, 135), (220, 200), 255, 2)
    return mask


def _game_frame_with_tab_corridor(offset_x: int = 0, offset_y: int = 0) -> np.ndarray:
    h, w = 576, 960
    img = np.full((h, w, 3), (28, 30, 32), np.uint8)
    x0, x1, y0, y1 = bot._map_bounds(w, h)
    roi = img[y0:y1, x0:x1]
    cx, cy = (x1 - x0) // 2 + offset_x, (y1 - y0) // 2 + offset_y
    cv2.rectangle(roi, (cx - 210, cy - 80), (cx + 260, cy + 80), (235, 190, 95), 2)
    cv2.line(roi, (cx - 60, cy - 80), (cx - 60, cy - 22), (235, 190, 95), 2)
    cv2.line(roi, (cx + 75, cy + 22), (cx + 75, cy + 80), (235, 190, 95), 2)
    cv2.circle(roi, (cx + 245, cy), 10, (24, 150, 255), -1)
    cv2.drawMarker(img, (w // 2, round(h * 0.47)), (80, 220, 255), cv2.MARKER_CROSS, 10, 2)
    return img


def test_case1_camera_shift_canvas_expansion_and_wall_adjacent_terminal_preserve_destination_id_and_projection(monkeypatch):
    events = []
    monkeypatch.setattr(tab_atlas, "log_event", lambda src, evt, **kw: events.append((evt, kw)))
    atlas = tab_atlas.TabAtlas()
    walls = _corridor_walls()
    fog = np.zeros_like(walls)
    cv2.circle(fog, (326, 120), 8, 255, -1)

    assert atlas.observe(walls, (80, 120), None, 1.0, fog)
    assert atlas.observe(walls, (80, 120), (0, 0), 1.5, fog)
    atlas.plan(1.5, bot._trace_grid_path, "local", "습지", "stage_1")

    assert atlas.goal is not None
    orig_goal = atlas.goal
    orig_pos = atlas.position
    rel_vec = (orig_goal[0] - orig_pos[0], orig_goal[1] - orig_pos[1])

    gx_wall, gy_wall = orig_goal
    cv2.circle(atlas.walls, (gx_wall, gy_wall), 2, 255, -1)
    atlas.replan()
    atlas.plan(2.0, bot._trace_grid_path, "local", "습지", "stage_1")

    assert atlas.goal == orig_goal
    dest_id_initial = getattr(atlas, "destination_id", None)
    assert dest_id_initial is not None
    assert getattr(atlas, "route_terminal", None) is not None
    assert atlas.path and atlas.path[-1] == atlas.route_terminal

    edge_mask = np.zeros((180, 240), np.uint8)
    cv2.rectangle(edge_mask, (10, 20), (230, 160), 255, 2)
    atlas.position = (24, 120)
    atlas.bounds = (0, 20, 360, 220)
    atlas.goal = (24 + rel_vec[0], 120 + rel_vec[1])
    atlas.walls[20:200, 0:240] = np.maximum(atlas.walls[20:200, 0:240], edge_mask)
    assert atlas.observe(edge_mask, (20, 100), (-12, 0), 3.0)

    assert getattr(atlas, "destination_id", None) == dest_id_initial
    expand_evts = [kw for evt, kw in events if evt == "atlas_expanded"]
    assert expand_evts and expand_evts[-1].get("destinationId") == dest_id_initial
    assert expand_evts[-1].get("reason") == "canvas_border_expand"

    vision = bot.ReflexVision()
    try:
        f1 = _game_frame_with_tab_corridor(0, 0)
        f2 = _game_frame_with_tab_corridor(-20, -12)
        goal_state = {"currentZone": "습지", "goalText": "지구라트 찾기", "questStageId": "act3_find_ziggurat"}
        vision.analyze(f1, cv2.cvtColor(f1, cv2.COLOR_BGR2HSV), goal_state, 10.0, True, False, True)
        p2 = vision.analyze(f2, cv2.cvtColor(f2, cv2.COLOR_BGR2HSV), goal_state, 10.8, True, False, True)
        assert vision.atlas.goal is not None
        g2_unclamped = p2.navigation.get("goalProjectedImg")
        assert g2_unclamped is not None
        ox2, oy2 = p2.navigation["originImg"]
        ax2, ay2 = p2.navigation["atlasPosition"]
        gx_w, gy_w = vision.atlas.goal
        assert g2_unclamped == (int(round(gx_w - ax2 + ox2)), int(round(gy_w - ay2 + oy2)))
    finally:
        vision.close()


def test_case2_detour_pause_ui_combat_and_alignment_loss_never_disguise_route_end_as_goal(monkeypatch):
    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **k: None)
    vision = bot.ReflexVision()
    try:
        f1 = _game_frame_with_tab_corridor(0, 0)
        hsv1 = cv2.cvtColor(f1, cv2.COLOR_BGR2HSV)
        goal_state = {"currentZone": "습지", "goalText": "지구라트 찾기", "questStageId": "act3_find_ziggurat"}
        vision.analyze(f1, hsv1, goal_state, 1.0, False, False, True)
        p_ready = vision.analyze(f1, hsv1, goal_state, 1.9, False, False, True)

        world_goal = vision.atlas.goal
        assert world_goal is not None
        steady_goal_px = p_ready.navigation.get("goalImg")
        assert steady_goal_px is not None

        trunc_route = [p_ready.navigation["originImg"], (496, 270), (512, 270)]
        p_ready.navigation["atlasPath"] = trunc_route
        p_ready.navigation["temporaryBarrier"] = False
        _ = vision.explore_point(p_ready, 1.9)
        assert p_ready.navigation["goalImg"] == steady_goal_px
        assert p_ready.navigation["goalImg"] != trunc_route[-1]

        dest_id = getattr(vision.atlas, "destination_id", None)
        assert dest_id is not None

        vision.stuck_count = 4
        p_ready.navigation["revisiting"] = True
        route_dir = bot._nearest_explore_dir_idx(trunc_route[2][0] - p_ready.navigation["originImg"][0], trunc_route[2][1] - p_ready.navigation["originImg"][1])
        vision.blocked_until[route_dir] = 99.0
        _ = vision.explore_point(p_ready, 2.0)
        assert p_ready.navigation["goalImg"] == steady_goal_px

        blank = np.zeros_like(f1)
        vision.atlas.command((120, 0), 2.1)
        p_lost = vision.analyze(blank, cv2.cvtColor(blank, cv2.COLOR_BGR2HSV), goal_state, 2.6, False, False, True)
        assert vision.atlas.goal == world_goal
        assert getattr(vision.atlas, "destination_id", None) == dest_id
        assert p_lost.navigation.get("alignmentStatus") in ("lost_hold", "relocalizing")
        assert not vision.atlas.blocks

        p_rec = vision.analyze(f1, hsv1, goal_state, 3.1, True, False, True)
        assert vision.atlas.goal == world_goal
        assert getattr(vision.atlas, "destination_id", None) == dest_id
        assert p_rec.navigation.get("alignmentStatus") == "aligned"

        shot = {"cropX": 0, "cropY": 0, "cropWidth": 960, "cropHeight": 576, "imageWidth": 960, "imageHeight": 576}
        nav_dbg = bot.build_nav_debug_payload(shot, p_rec.navigation, (540, 270))
        assert nav_dbg["destinationId"] == dest_id
        assert nav_dbg["worldGoal"] == {"x": world_goal[0], "y": world_goal[1]}
        assert "goalProjected" in nav_dbg and "goalClamped" in nav_dbg
    finally:
        vision.close()


def test_case3_repeated_plan_with_same_ocr_sample_does_not_advance_observation_or_clear_avoid_history(monkeypatch):
    events = []
    monkeypatch.setattr(tab_atlas, "log_event", lambda src, evt, **kw: events.append((evt, kw)))
    atlas = tab_atlas.TabAtlas()
    walls = _corridor_walls()
    fog = np.zeros_like(walls)
    cv2.circle(fog, (326, 120), 8, 255, -1)

    assert atlas.observe(walls, (80, 120), None, 1.0, fog)
    assert atlas.observe(walls, (80, 120), (0, 0), 1.5, fog)
    if "objective_seq" in atlas.plan.__code__.co_varnames:
        atlas.plan(1.5, bot._trace_grid_path, "local", "습지", "지구라트 찾기", objective_seq=10, stage_id="stage_ziggurat")
    else:
        atlas.plan(1.5, bot._trace_grid_path, "local", "습지", "지구라트 찾기")
    initial_goal = atlas.goal
    initial_obs = getattr(atlas, "objective_obs_count", 0)
    atlas.avoid.append(((200, 120), 999.0))
    atlas.failed_branches.append(((200, 120), 1.5))

    if "objective_seq" in atlas.plan.__code__.co_varnames:
        atlas.plan(1.6, bot._trace_grid_path, "local", "습지", "지구라트 잦기", objective_seq=10, stage_id="stage_ziggurat")
        atlas.plan(1.7, bot._trace_grid_path, "local", "습지", "지구라트 잦기", objective_seq=10, stage_id="stage_ziggurat")
        assert getattr(atlas, "objective_obs_count", 0) == initial_obs
        atlas.plan(2.3, bot._trace_grid_path, "local", "습지", "지구라트 찾기?", objective_seq=11, stage_id="stage_ziggurat")
        atlas.plan(2.9, bot._trace_grid_path, "local", "습지", "", objective_seq=12, stage_id="stage_ziggurat")
    else:
        atlas.plan(1.6, bot._trace_grid_path, "local", "습지", "지구라트 잦기")
        atlas.plan(1.7, bot._trace_grid_path, "local", "습지", "지구라트 잦기")

    obj_changed = [kw for evt, kw in events if evt == "destination" and kw.get("reason") == "objective_changed"]
    assert obj_changed == []
    assert atlas.goal == initial_goal
    assert len(atlas.avoid) == 1 and len(atlas.failed_branches) == 1

    if "objective_seq" in atlas.plan.__code__.co_varnames:
        atlas.plan(3.5, bot._trace_grid_path, "local", "습지", "마틀란 수로 찾기", objective_seq=13, stage_id="stage_matlan")
        obj_changed_after = [kw for evt, kw in events if evt == "destination" and kw.get("reason") == "objective_changed"]
        assert len(obj_changed_after) == 1


def test_case4_single_block_detours_sustained_block_switches_once_with_reason_and_arrival_retires_cleanly(monkeypatch):
    events = []
    monkeypatch.setattr(tab_atlas, "log_event", lambda src, evt, **kw: events.append((evt, kw)))
    atlas = tab_atlas.TabAtlas()
    walls = np.zeros((260, 380), np.uint8)
    cv2.rectangle(walls, (20, 20), (360, 240), 255, 2)
    cv2.rectangle(walls, (120, 95), (250, 165), 255, 2)
    fog = np.zeros_like(walls)
    cv2.circle(fog, (344, 60), 10, 255, -1)
    cv2.circle(fog, (344, 205), 10, 255, -1)

    assert atlas.observe(walls, (60, 130), None, 1.0, fog)
    assert atlas.observe(walls, (60, 130), (0, 0), 1.5, fog)
    atlas.plan(1.5, bot._trace_grid_path, "local", "습지", "stage_a")
    first_goal = atlas.goal
    assert first_goal is not None

    atlas.record_obstruction(atlas.position, (40, 0), 2.0)
    atlas.plan(2.1, bot._trace_grid_path, "local", "습지", "stage_a")
    assert atlas.goal == first_goal

    gx, gy = first_goal
    cv2.rectangle(atlas.baked_walls, (gx - 28, gy - 28), (gx + 28, gy + 28), 255, 4)
    for step_i in range(1, 5):
        atlas.frames += 1
        atlas.plan(2.1 + step_i * 1.4, bot._trace_grid_path, "local", "습지", "stage_a")
    dest_evts = [kw for evt, kw in events if evt == "destination"]
    retire_evts = [kw for kw in dest_evts if kw.get("previous") == first_goal and kw.get("goal") is None]
    assert len(retire_evts) == 1
    assert retire_evts[0]["reason"] == "unreachable"
    assert retire_evts[0].get("previousDestinationId") is not None
    assert retire_evts[0].get("codePath") is not None
    assert atlas.goal is not None and atlas.goal != first_goal
    second_goal = atlas.goal
    second_id = getattr(atlas, "destination_id", None)
    assert second_id is not None and second_id != retire_evts[0]["previousDestinationId"]

    atlas.position = (second_goal[0] - 4, second_goal[1])
    atlas.frames += 1
    atlas.plan(12.0, bot._trace_grid_path, "local", "습지", "stage_a")
    arrived_evts = [kw for evt, kw in events if evt == "destination" and kw.get("reason") == "arrived"]
    assert len(arrived_evts) == 1
    assert arrived_evts[0].get("previousDestinationId") == second_id


def test_case5_roi_edge_clamping_records_unclamped_and_clamped_coordinates_and_overlay_alignment_state(monkeypatch):
    monkeypatch.setattr(tab_atlas, "log_event", lambda *a, **k: None)
    vision = bot.ReflexVision()
    try:
        f1 = _game_frame_with_tab_corridor(0, 0)
        hsv1 = cv2.cvtColor(f1, cv2.COLOR_BGR2HSV)
        goal_state = {"currentZone": "습지", "goalText": "지구라트 찾기", "questStageId": "act3_find_ziggurat"}
        vision.analyze(f1, hsv1, goal_state, 1.0, False, False, True)
        vision.analyze(f1, hsv1, goal_state, 1.9, False, False, True)

        ax, ay = vision.atlas.position
        bx0, by0, bx1, by1 = vision.atlas.bounds
        vision.atlas.bounds = (min(bx0, ax - 800), min(by0, ay - 600), max(bx1, ax + 800), max(by1, ay + 600))
        cv2.line(vision.atlas.walls, (ax, ay - 30), (ax + 720, ay - 530), 255, 2)
        cv2.line(vision.atlas.walls, (ax, ay + 30), (ax + 720, ay - 470), 255, 2)
        cv2.circle(vision.atlas.fog, (ax + 700, ay - 500), 8, 255, -1)
        vision.atlas.set_destination((ax + 700, ay - 500), 2.0, "frontier", code_path="test:far_world_goal")
        p_far = vision.analyze(f1, hsv1, goal_state, 2.8, True, False, True)
        nav = p_far.navigation
        assert nav["goalClamped"] is True
        ox, oy = nav["originImg"]
        ax2, ay2 = nav["atlasPosition"]
        assert nav["goalProjectedImg"] == (int(round((ax + 700) - ax2 + ox)), int(round((ay - 500) - ay2 + oy)))
        rx0, ry0, rx1, ry1 = nav["renderInfo"]["roiRect"]
        assert nav["goalImg"] == (rx1 - 1, ry0)

        ui_frame = f1.copy()
        monkeypatch.setattr(
            "ui_header_detector.detect_ui_headers",
            lambda _img: type("H", (), {"visible_panels": {"inventory"}})(),
        )
        p_ui = vision.analyze(ui_frame, cv2.cvtColor(ui_frame, cv2.COLOR_BGR2HSV), goal_state, 3.2, False, False, True)
        assert p_ui.navigation["alignmentStatus"] == "ui_open_hold"
        assert p_ui.navigation["worldGoal"] == (ax + 700, ay - 500)
        assert p_ui.navigation["destinationId"] == vision.atlas.destination_id
        assert p_ui.navigation["moveImg"] is None

        shot = {"cropX": 100, "cropY": 50, "cropWidth": 960, "cropHeight": 576, "imageWidth": 960, "imageHeight": 576}
        dbg = bot.build_nav_debug_payload(shot, nav, (620, 220))
        assert dbg["goalClamped"] is True
        assert dbg["goalProjected"] != dbg["goal"]
        assert dbg["worldGoal"] == {"x": ax + 700, "y": ay - 500}
        assert dbg["goalCodePath"] == "apply_nav_atlas:aligned_projection"

        view_aligned = bot.render_nav_debug_view_bgr(f1, nav, move_xy_img=(620, 220), zone_name="습지", goal_text="지구라트 찾기")
        nav_lost = dict(nav, alignmentStatus="lost_hold")
        view_lost = bot.render_nav_debug_view_bgr(f1, nav_lost, move_xy_img=(620, 220), zone_name="습지", goal_text="지구라트 찾기")
        assert view_aligned.shape == (216, 360, 3) and view_lost.shape == (216, 360, 3)
        assert not np.array_equal(view_aligned, view_lost)
    finally:
        vision.close()


def test_case6_town_exit_pin_guidance_suppresses_fake_player_walls_and_locks_forward_exit():
    from play_runtime.poe2_quest_goal_matcher import build_goal_profile, classify_label_target, parse_quest_and_zone_from_ocr_lines

    ocr_rows = [
        {"text": "바알의 유산", "y": 86},
        {"text": "• 밀림 유적에 들어가서 마틀란 수로 찾기", "y": 103},
        {"text": "• 보급품을 모은 후 바릭과 대화하여 위험에 처한 야영지로 이동하기", "y": 136},
        {"text": "(225/225)", "y": 146},
    ]
    _, parsed_obj = parse_quest_and_zone_from_ocr_lines(ocr_rows, 190)
    assert "밀림 유적" in parsed_obj and "위험에 처한" not in parsed_obj
    prof = build_goal_profile("지구라트 야영지", parsed_obj, ["모래에 휩쓸린 습지"])
    assert "밀림 유적" in prof["goalKeywords"]
    assert classify_label_target("밀림 유적", prof) == "goal"
    assert classify_label_target("모래에 휩쓸린 습지", prof) == "avoid"

    vision = bot.ReflexVision()
    try:
        town_img = np.full((576, 960, 3), (42, 46, 44), np.uint8)
        cv2.circle(town_img, (427, 252), 2, (16, 130, 245), -1)
        cv2.circle(town_img, (408, 368), 2, (16, 130, 245), -1)
        cv2.line(town_img, (490, 275), (520, 305), (240, 190, 80), 3)
        goal_dict = dict(prof, currentZone="지구라트 야영지", goalText=prof["goalSummary"], stageId="지구라트야영지:find:밀림유적에")
        p1 = vision.analyze(town_img, cv2.cvtColor(town_img, cv2.COLOR_BGR2HSV), goal_dict, 10.0, True, True, True)
        town_img2 = town_img.copy()
        cv2.line(town_img2, (500, 260), (535, 290), (240, 190, 80), 3)
        p2 = vision.analyze(town_img2, cv2.cvtColor(town_img2, cv2.COLOR_BGR2HSV), goal_dict, 10.6, True, True, True)

        assert p1.boxes == [] and p2.boxes == []
        assert p1.navigation["goalKind"] == "town_exit_pin"
        assert p1.navigation["goalImg"] == p2.navigation["goalImg"]
        assert abs(p1.navigation["goalImg"][0] - 427) <= 2 and abs(p1.navigation["goalImg"][1] - 252) <= 2
        assert p1.navigation["moveImg"] is not None
        assert p1.navigation["moveImg"][0] < 480 and p1.navigation["moveImg"][1] < 270
        assert vision.atlas.frames == 0
    finally:
        vision.close()


def test_case7_alive_worker_transient_http_busy_does_not_kill_overlay_or_write_stop_flags(tmp_path, monkeypatch):
    import json
    import os
    import sys
    from unittest.mock import Mock
    from play_runtime import poe2_monster_debug_overlay as dbg

    worker_file = tmp_path / "worker.json"
    worker_file.write_text(json.dumps({"pid": os.getpid(), "port": 19999, "token": "tok"}), encoding="utf-8")
    stop_overlay = tmp_path / "debug_overlay_stop.flag"
    stop_stream = tmp_path / "continuous_stream_stop.flag"

    monkeypatch.setattr(bot, "WORKER_FILE", worker_file)
    monkeypatch.setattr(dbg, "WORKER_FILE", worker_file)

    shut1, streak1, _ = bot.is_worker_shutdown_signal({"ok": False, "error": "HTTP_ERROR"}, 0)
    shut2, streak2, _ = bot.is_worker_shutdown_signal({"ok": False, "error": "HTTP_ERROR"}, streak1)
    shut3, streak3, _ = bot.is_worker_shutdown_signal({"ok": False, "error": "HTTP_ERROR"}, streak2)
    assert shut1 is False and shut2 is False and shut3 is False
    assert streak3 == 3

    q1, o_streak1 = dbg.should_overlay_quit({"ok": False, "error": "HTTP_ERROR"}, 0, stop_flag=stop_overlay)
    q2, o_streak2 = dbg.should_overlay_quit({"ok": False, "error": "HTTP_ERROR"}, o_streak1, stop_flag=stop_overlay)
    q3, o_streak3 = dbg.should_overlay_quit({"ok": False, "error": "HTTP_ERROR"}, o_streak2, stop_flag=stop_overlay)
    assert q1 is False and q2 is False and q3 is False
    assert o_streak3 == 3

    worker_file.write_text(json.dumps({"pid": 99999999, "port": 19999, "token": "tok"}), encoding="utf-8")
    dead_shut, _, dead_reason = bot.is_worker_shutdown_signal({"ok": False, "error": "HTTP_ERROR"}, 1)
    dead_quit, _ = dbg.should_overlay_quit({"ok": False, "error": "HTTP_ERROR"}, 1, stop_flag=stop_overlay)
    assert dead_shut is True and dead_reason == "HTTP_ERROR"
    assert dead_quit is True

    for name in ("STOP_FLAG", "PAUSE_FLAG", "STREAM_STATUS_FILE", "STATUS_FILE", "TOOLS_STATE_FILE", "OVERLAY_STOP_FLAG", "STREAM_STOP_FLAG", "DEBUG_BOXES_FILE"):
        monkeypatch.setattr(bot, name, tmp_path / name)
    monkeypatch.setattr(sys, "argv", ["main", "--managed"])
    monkeypatch.setattr(bot, "QuestGoalTracker", Mock(return_value=Mock(log_path=None)))
    monkeypatch.setattr(bot, "load_tuning", lambda: dict(bot.DEFAULT_TUNING))
    monkeypatch.setattr(bot, "call_worker", Mock(return_value={"ok": False, "error": "NO_WORKER"}))
    monkeypatch.setattr(bot, "write_debug_boxes", Mock())
    bot.main()
    assert not (tmp_path / "OVERLAY_STOP_FLAG").exists()
    assert not (tmp_path / "STREAM_STOP_FLAG").exists()
    assert not stop_overlay.exists()
    assert not stop_stream.exists()


def test_case8_inventory_close_falls_back_to_i_toggle_after_repeated_unresponsive_clicks(tmp_path, monkeypatch):
    import base64
    import threading
    from play_runtime import computer
    import ui_header_detector as ui

    shot_windowed = {
        "ok": True,
        "gameHwnd": 19861320,
        "cropX": 1165,
        "cropY": 1429,
        "cropWidth": 2582,
        "cropHeight": 1550,
        "imageWidth": 960,
        "imageHeight": 576,
    }
    app = computer.GameComputer(tmp_path, threading.Event())
    inv_frame = np.full((576, 960, 3), 40, np.uint8)
    _, buf = cv2.imencode(".jpg", inv_frame)
    b64_img = base64.b64encode(buf.tobytes()).decode("ascii")
    app.gear_reference = inv_frame.copy()
    app.inventory_opened = True
    app.ready = lambda: True
    app.capture = lambda: (shot_windowed, inv_frame.copy())
    app.recheck_gear = lambda s, f, p: (s, f)
    monkeypatch.setattr(ui, "detect_ui_headers", lambda _: ui.UiHeaderState({"inventory"}))
    monkeypatch.setattr(computer, "close_point", lambda f, x, y: (x, y) == (938, 51))
    monkeypatch.setattr(computer, "bag_mask", lambda _: np.zeros((5, 12), bool))

    actions = []
    app.panel_action = lambda act, x, y, f, s, p: actions.append((act, x, y)) or {"state": "sent"}
    worker_calls = []
    monkeypatch.setattr(computer.bot, "game_window_matches", lambda s: True)
    monkeypatch.setattr(computer.bot, "call_worker", lambda act, params=None, **kw: worker_calls.append((act, params)) or {"ok": True})
    (tmp_path / "reflex_bot_status.json").write_text('{"running":true,"mode":"UI_OPEN_SAFE_PAUSE","detectedMonsters":0,"currentZone":"밀림 유적","lastHpRatio":0.95}', encoding="utf-8")

    app.inspect(b64_img)
    app.inspect(b64_img)
    assert actions == [("close_panel", 938, 51), ("close_panel", 938, 51)]
    assert ("game_panel", {"panel": "inventory"}) not in worker_calls

    app.inspect(b64_img)
    assert ("game_panel", {"panel": "inventory"}) in worker_calls



