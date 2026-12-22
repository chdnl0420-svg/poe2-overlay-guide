import json
import time
from PySide6 import QtWidgets

from local_play import PlayChat, snapshot


def save(root, name, **data):
    (root / (name+'.json')).write_text(json.dumps(data), encoding='utf-8')


def running(root):
    save(root, 'reflex_bot_status', running=True, mode='MOVE', currentZone='습지', moves=17, attacks=4)
    save(root, 'continuous_stream_status', running=True, live=dict(state='local', lastFrameAt=time.time()*1000))
    save(root, 'overlay_heartbeat', running=True, ts=time.time())


def test_heartbeat(tmp_path):
    assert not snapshot(tmp_path)['running']
    running(tmp_path)
    assert snapshot(tmp_path)['online']
    save(tmp_path, 'overlay_heartbeat', running=False)
    assert not snapshot(tmp_path)['online']


def test_one_failed_read_does_not_restart_healthy_modules():
    from play_runtime.controller import Heartbeats
    watch = Heartbeats(0)
    assert watch.check(11, True, True) == []
    assert watch.check(11.1, False, True) == []
    assert watch.check(11.2, True, True) == []
    assert watch.check(14, False, False) == []
    assert watch.check(14.3, False, True) == ["오버레이"]
    assert watch.check(14.5, True, True) == []
    assert watch.check(18, True, False) == ["플레이"]


def test_focus_retries_after_start_and_resets_on_success():
    from play_runtime.controller import FocusRecovery
    focus = FocusRecovery()
    assert not focus.due(200, True)
    assert focus.due(201, False)
    assert not focus.due(201.1, False)
    assert focus.due(203, False)
    assert focus.due(205, False)
    assert not focus.due(210, False)
    assert focus.due(215, False)
    assert not focus.due(216, True)
    assert focus.due(217, False)


def test_transient_snapshot_blocks_input_without_restart(tmp_path, monkeypatch):
    import queue
    from unittest.mock import Mock
    from play_runtime import controller as c
    monkeypatch.setattr(c, "log_event", Mock())
    monkeypatch.setattr(c, "ROOT", tmp_path)
    session = c.Session(queue.Queue())
    session.flags = [tmp_path / 'stop']
    session.worker = Mock(poll=lambda: None)
    session.spawn = Mock(side_effect=[Mock(pid=1, poll=lambda: None), Mock(pid=2, poll=lambda: None)])
    session.live.connected = True
    session.tools = Mock()
    monkeypatch.setattr(c.bot, 'call_worker', lambda *a, **k: {'ok': True})
    monkeypatch.setattr(c.bot, 'foreground_game_hwnd', lambda: 7)
    monkeypatch.setattr(c.bot, 'write_json_safe', lambda *a: True)
    monkeypatch.setattr(c.bot, 'load_tuning', lambda: c.bot.DEFAULT_TUNING)
    monkeypatch.setattr(c.psutil, 'pid_exists', lambda pid: True)
    monkeypatch.setattr(c.time, 'monotonic', Mock(side_effect=[0, 11, 11.1, 11.2]))
    session.stop_event.wait = Mock(side_effect=[False, False, False, True])
    def read_file(path):
        if path == c.bot.STATUS_FILE:
            return dict(pid=2, running=True, updatedAt=time.time(), currentZone="습지", mode="MOVE")
        return next(samples)
    valid = dict(pid=1, running=True, captureExcluded=True, ts=time.time())
    samples = iter([valid, {}, valid])
    monkeypatch.setattr(c, 'read', read_file)
    assert session.cycle(7, 3) is False
    assert [call.args for call in session.tools.call_args_list] == [
        (True, False), (True, True), (True, False), (True, True)]
    assert session.last_fault is None


def test_chat_controls(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    running(tmp_path)
    tab = PlayChat(tmp_path)
    tab.send("상태")
    assert "습지" in tab.log.toPlainText() and "17" in tab.log.toPlainText()
    tab.send("정지")
    assert (tmp_path/'continuous_stream_stop.flag').exists()
    tab.close()


def test_missing_runtime(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    tab = PlayChat(tmp_path)
    assert not snapshot(tmp_path)['online']
    assert tab.start_button.text() == '실행'
    assert tab.stop_button.text() == '정지'
    tab.close()


def test_choice_requires_confirmation_and_rejects_old_session():
    from play_runtime.live import Decisions
    choices = Decisions()
    choices.ask("a", "진행 방향", ["동쪽", "북쪽"])
    assert choices.answer("a", "서쪽") is None
    assert choices.answer("a", "동쪽") == {"approved": True, "choice": "동쪽"}
    assert choices.answer("a", "동쪽") is None
    choices.ask("b", "변경할까요?", [])
    assert choices.answer("a", "승인") is None
    assert choices.answer("b", None) == {"approved": False}


def test_seed_preserves_personal_tuning(tmp_path):
    from play_runtime.state import initialize
    initialize(tmp_path)
    tuning = tmp_path / 'reflex_tuning.json'
    assert json.loads(tuning.read_text())['hp_flask_threshold'] == .72
    tuning.write_text('{"custom": true}')
    initialize(tmp_path)
    assert json.loads(tuning.read_text()) == {"custom": True}


def test_ui_does_not_choose_for_the_user(tmp_path):
    from queue import Queue
    from types import SimpleNamespace
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    view = PlayChat(tmp_path)
    messages = Queue()
    view.session = SimpleNamespace(live=SimpleNamespace(connected=True, messages=messages), is_alive=lambda: False)
    view.ask(("one", "어디로 갈까요?", ["동쪽", "북쪽"]))
    assert view.options.currentIndex() == -1
    assert not view.accept.isEnabled() and messages.empty()
    view.options.setCurrentIndex(1)
    view.accept.click()
    view.answer(True)
    assert messages.get_nowait() == ("one", "북쪽") and messages.empty()
    view.ask(("two", "방어를 시작할까요?", ["승인"]))
    view.reject.click()
    assert messages.get_nowait() == ("two", None)
    view.ask(("three", "방어를 시작할까요?", ["승인"]))
    view.events.put(("cancel", None))
    view.refresh()
    view.answer(True)
    assert messages.empty()
    view.close()


def test_ignore_existing_keys_without_copying_them(tmp_path, monkeypatch):
    from play_runtime import state
    monkeypatch.setattr(state, "STATE_FILE", tmp_path / "user_state.json")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(state.Path, "home", lambda: tmp_path)
    fallback = tmp_path / ".gemini/antigravity/computer-use"
    fallback.mkdir(parents=True)
    save(fallback, "settings", geminiApiKey="local-test")
    assert not hasattr(state,"api_key")
    save(tmp_path, "user_state", dubbing_api_key="guide-test")
    state.initialize(tmp_path / "play")
    assert all("guide-test" not in f.read_text(encoding="utf-8") for f in (tmp_path / "play").glob("*.*"))


def test_embedded_worker_is_game_only():
    from play_runtime.state import ASSETS
    source = (ASSETS / "game_worker.ps1").read_text(encoding="utf-8-sig")
    assert "IsGame($GameHwnd, $GamePid)" in source
    assert "IsGame($shots.Hwnd, $shots.Pid)" in source
    assert "INVALID_KEY" in source and "OUTSIDE_GAME" in source
    assert all(x not in source for x in ("/fill_secret", "TypeText(", "'drag' {", "'batch' {", "$p.savePath"))

def test_navigation_stall_and_revisit():
    import numpy as np
    from play_runtime.poe2_local_reflex_bot import ReflexVision

    vision = ReflexVision()
    try:
        vision.record_block(10, 2)
        vision.record_block(10.1, 2)
        assert vision.stuck_count == 1
        vision.record_block(11, 2)
        assert vision.stuck_count == 2 and vision.blocked_until[2] > 11
        vision.reset()
        scene = np.zeros((180, 320, 3), np.uint8)
        scene[:, :160, 2] = 200
        vision.remember_route(scene, 2, 20)
        vision.remember_route(scene, 2, 21)
        assert not vision.blocked_until
        vision.remember_route(scene[:, ::-1], 4, 24)
        vision.remember_route(scene, 1, 28)
        assert vision.blocked_until[2] > 28
        vision.reset()
        assert not vision.blocked_until and not vision.routes
    finally:
        vision.close()


def test_local_hunt_never_invokes_remote_choices(tmp_path):
    from play_runtime.live import Live
    from unittest.mock import Mock
    import threading,queue
    client=Live(tmp_path,threading.Event(),queue.Queue())
    client.computer.inspect=Mock(return_value=None)
    client.tick("image")
    assert client.decisions.pending is None
    client.computer.inspect.assert_called_once_with("image")


def test_long_stride_respects_walls_and_checkpoint():
    import numpy as np
    from types import SimpleNamespace
    from play_runtime.poe2_local_reflex_bot import ReflexVision

    vision = ReflexVision()
    mask = np.zeros((576, 960), np.uint8)
    info = dict(usedTabRidge=True, wallGrid=mask.copy(), wallMaskRoi=mask.copy(), roiRect=(0, 0, 960, 576))
    nav = dict(originImg=(480, 271), moveImg=(502, 271), renderInfo=info)
    zones = SimpleNamespace(forbidden=mask.copy(), transit_blocked=mask.copy())
    frame = SimpleNamespace(hsv=np.full((576, 960, 3), 130, np.uint8), navigation=nav,
                            zones=zones, hazards=[], patterns=[], boxes=[])
    try:
        assert vision.detour(frame, 10, forward=True)[0] > 610
        info["wallMaskRoi"][:, 525] = 255
        assert vision.detour(frame, 10, forward=True) is None
        info["wallMaskRoi"].fill(0)
        zones.transit_blocked[:, 525] = 255
        assert vision.detour(frame, 10, forward=True) is None
        zones.transit_blocked.fill(0)
        frame.hazards = [dict(x=525, y=0, w=10, h=576)]
        assert vision.detour(frame, 10, forward=True) is None
    finally:
        vision.close()


def test_walk_out_of_checkpoint_label_without_clicking_or_crossing_it():
    import numpy as np
    from play_runtime import poe2_local_reflex_bot as bot

    image = np.zeros((576, 960, 3), np.uint8)
    label = dict(label="체크포인트", x=419, y=323, w=50, h=12, cx=444, cy=329)
    zones = bot.build_interaction_zones_bgr(image, avoid_boxes=[label])
    assert zones.forbidden[271, 480] and zones.forbidden[329, 444]
    assert not zones.forbidden[357, 566]
    assert bot._clear_segment((480, 271), (566, 357), zones.transit_blocked)
    assert not bot._clear_segment((480, 271), (420, 411), zones.transit_blocked)
    other = dict(label="거점", x=578, y=389, w=50, h=12, cx=603, cy=395)
    zones = bot.build_interaction_zones_bgr(image, avoid_boxes=[label, other])
    assert not bot._clear_segment((480, 271), (650, 441), zones.transit_blocked)
    assert zones.forbidden[357, 566]


def test_repeated_exploration_prefers_progress_without_overriding_quest_targets():
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import poe2_local_reflex_bot as bot

    vision = bot.ReflexVision()
    mask = np.zeros((576, 960), np.uint8)
    info = dict(usedTabRidge=True, wallGrid=mask.copy(), wallMaskRoi=mask.copy(), roiRect=(0, 0, 960, 576))
    nav = dict(originImg=(480, 271), moveImg=(370, 271), goalKind="corridor", renderInfo=info)
    zones = SimpleNamespace(forbidden=mask.copy(), transit_blocked=mask.copy())
    a = SimpleNamespace(hsv=np.full((576, 960, 3), 130, np.uint8), navigation=nav,
                        zones=zones, hazards=[], patterns=[], boxes=[])
    try:
        vision.travel_direction = 2
        assert vision.explore_point(a, 20)[0] > 480
        nav["goalKind"] = "label"
        assert vision.explore_point(a, 21) == (370, 271)
        nav["goalKind"] = "corridor"
        info["wallMaskRoi"][:, 500] = 255
        assert vision.explore_point(a, 22)[0] < 500
        vision.reset()
        assert vision.travel_direction is None
    finally:
        vision.close()


def test_fog_frontier_requires_confirmation_and_releases_a_dead_end():
    from play_runtime.poe2_local_reflex_bot import ReflexVision

    vision = ReflexVision()
    try:
        origin = (480, 271)
        assert vision.track_frontier([(650, 280)], origin, 576, 1) is None
        assert vision.track_frontier([(643, 282), (269, 270)], origin, 576, 1.3) == (643, 282)
        assert vision.track_frontier([(265, 266)], origin, 576, 1.5) == (643, 282)
        for i in range(2, 11):
            current = vision.track_frontier([(643, 282)], origin, 576, i)
        assert current is None
        assert vision.track_frontier([(643, 282), (268, 260)], origin, 576, 11) is None
        assert vision.track_frontier([(643, 282), (270, 260)], origin, 576, 11.3) == (270, 260)
        vision.reset()
        assert vision.track_frontier([(643, 282)], origin, 576, 12) is None
    finally:
        vision.close()


def test_ocr_and_blue_checkpoint_guard_allow_the_same_exit():
    import numpy as np
    from play_runtime import poe2_local_reflex_bot as bot

    label = dict(label="체크포인트", x=421, y=264, w=50, h=12, cx=446, cy=270)
    image = np.zeros((576, 960, 3), np.uint8)
    zones = bot.build_interaction_zones_bgr(image, avoid_boxes=[label])
    assert zones.forbidden[271, 480]
    assert bot._clear_segment((480, 271), (454, 160), zones.transit_blocked)
    assert not bot._clear_segment((480, 271), (430, 386), zones.transit_blocked)


def test_fog_progress_wins_over_a_return_to_the_checkpoint():
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import poe2_local_reflex_bot as bot

    vision = bot.ReflexVision()
    mask = np.zeros((576, 960), np.uint8)
    info = dict(usedTabRidge=True, wallGrid=mask.copy(), movementGrid=mask.copy(),
                wallMaskRoi=mask.copy(), roiRect=(0, 0, 960, 576))
    info["wallGrid"][:, 490:] = 1
    nav = dict(originImg=(480, 271), moveImg=(370, 271), goalKind="corridor",
               frontierImg=(642, 286), renderInfo=info)
    zones = SimpleNamespace(forbidden=mask.copy(), transit_blocked=mask.copy())
    a = SimpleNamespace(hsv=np.full((576, 960, 3), 130, np.uint8), navigation=nav,
                        zones=zones, hazards=[], patterns=[], boxes=[])
    try:
        assert vision.explore_point(a, 10)[0] > 590
        info["wallMaskRoi"][:, 490] = 255
        assert vision.explore_point(a, 11) is None
        nav["frontierImg"] = None
        assert vision.explore_point(a, 13)[0] < 480
    finally:
        vision.close()


def test_map_wall_and_screen_obstacle_use_different_distances():
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import poe2_local_reflex_bot as bot

    mask = np.zeros((576, 960), np.uint8)
    walls = mask.copy()
    nav = dict(originImg=(480, 271), mapScale=.125, renderInfo=dict(wallMaskRoi=walls, roiRect=(0, 0, 960, 576)))
    zones = SimpleNamespace(forbidden=mask.copy(), transit_blocked=mask.copy())
    a = SimpleNamespace(navigation=nav, zones=zones, hazards=[], patterns=[], boxes=[])
    walls[:, 540] = 255
    assert bot.safe_move_point(a, (640, 271))
    walls[:, 495] = 255
    assert not bot.safe_move_point(a, (640, 271))
    walls.fill(0)
    zones.transit_blocked[:, 540] = 255
    assert not bot.safe_move_point(a, (640, 271))
    zones.transit_blocked.fill(0)
    zones.forbidden[271, 640] = 255
    assert not bot.safe_move_point(a, (640, 271))


def test_side_exit_does_not_force_a_turn_back_towards_the_fence():
    import numpy as np
    from play_runtime import poe2_local_reflex_bot as bot

    image = np.zeros((576, 960, 3), np.uint8)
    label = dict(label="체크포인트", x=417, y=252, w=50, h=12, cx=442, cy=258)
    zones = bot.build_interaction_zones_bgr(image, avoid_boxes=[label])
    assert zones.forbidden[271, 480]
    assert bot._clear_segment((480, 271), (594, 385), zones.transit_blocked)
    assert not bot._clear_segment((480, 271), (402, 245), zones.transit_blocked)


def test_brief_heartbeat_gap_drops_inputs_but_not_the_route():
    import numpy as np
    from play_runtime.poe2_local_reflex_bot import ReflexVision

    vision = ReflexVision()
    try:
        vision.visited_grid[33, 52] = 1
        vision.previous_move = vision.previous = np.zeros((576, 960, 3), np.uint8)
        vision.track_frontier([(653, 290)], (480, 271), 576, 10)
        vision.track_frontier([(651, 291)], (480, 271), 576, 10.3)
        vision.reset(keep_route=True)
        assert vision.previous_move is None and vision.previous is None
        assert vision.visited_grid[33, 52] == 1
        assert vision.track_frontier([], (480, 271), 576, 10.6) == (651, 291)
        vision.reset()
        assert not vision.visited_grid.any() and vision.frontier is None
    finally:
        vision.close()


def test_forbidden_start_does_not_allow_bfs_to_cross_a_portal_guard():
    import cv2
    import numpy as np
    from play_runtime import poe2_local_reflex_bot as bot

    image = np.full((576, 960, 3), (100, 95, 98), np.uint8)
    zones = bot.build_interaction_zones_bgr(image)
    cv2.circle(zones.forbidden, (480, 271), 17, 255, -1)
    zones.goals = [(600, 271, "목표")]
    nav = bot.choose_bfs_frontier_direction_from_map_bgr(image, 2, {}, 100, return_debug=True, zones=zones)[4]
    assert nav["goalImg"] is not None
    assert nav["moveImg"] is None
    assert all(not zones.forbidden[y, x] for x, y in nav["pathImg"][1:])


def test_near_frontier_keeps_its_course_across_the_player_and_into_the_next_opening():
    from play_runtime.poe2_local_reflex_bot import ReflexVision

    vision = ReflexVision()
    origin = (480, 271)
    try:
        vision.track_frontier([(531, 291)], origin, 576, 0)
        assert vision.track_frontier([(521, 296), (298, 259)], origin, 576, .3) == (521, 296)
        assert vision.track_frontier([(277, 252)], origin, 576, 1.8) == (521, 296)
        assert vision.track_frontier([(277, 252), (630, 287)], origin, 576, 2.1) == (630, 287)
        assert vision.track_frontier([(285, 252), (615, 285)], origin, 576, 2.4) == (615, 285)
    finally:
        vision.close()


def test_combat_does_not_consume_the_frontier_progress_timeout():
    from play_runtime.poe2_local_reflex_bot import ReflexVision

    vision = ReflexVision()
    origin = (480, 271)
    try:
        vision.track_frontier([(616, 282)], origin, 576, 0)
        vision.track_frontier([(610, 282)], origin, 576, .2)
        for i in range(1, 17):
            vision.track_frontier([(609, 280), (305, 249)], origin, 576, i, fighting=True)
        assert vision.track_frontier([(609, 280), (305, 249)], origin, 576, 16.1) == (609, 280)
    finally:
        vision.close()


def test_progress_survives_occlusion_before_reaching_the_fog():
    from play_runtime.poe2_local_reflex_bot import ReflexVision

    vision = ReflexVision()
    origin = (480, 271)
    try:
        vision.track_frontier([(655, 290)], origin, 576, 0)
        for i, x in enumerate([640, 620, 600, 579], 1):
            assert vision.track_frontier([(x, 280)], origin, 576, i) == (x, 280)
        assert vision.track_frontier([(333, 243)], origin, 576, 5.8) == (579, 280)
        assert vision.track_frontier([(332, 244), (558, 281)], origin, 576, 6) == (558, 281)
    finally:
        vision.close()


def test_blood_streak_and_broken_dark_tail_do_not_trigger_continuous_fire():
    import numpy as np
    from play_runtime import poe2_local_reflex_bot as bot

    for width, color in ((11, (33, 30, 83)), (19, (30, 30, 63)), (22, (29, 30, 63))):
        image = np.full((576, 960, 3), 125, np.uint8)
        image[246:254, 380:380+width] = 36
        image[250:252, 380:380+width] = color
        image[250:252, 380+width:380+width+round((30-width)*.65)] = 32
        assert not bot.detect_monsters_bgr(image)
    image = np.full((576, 960, 3), 125, np.uint8)
    image[250:254, 380:410] = 22
    image[250:254, 380:391] = (24, 27, 117)
    assert len(bot.detect_monsters_bgr(image)) == 1


def test_unconfirmed_frontier_does_not_send_an_opposing_click():
    from types import SimpleNamespace
    import numpy as np
    from play_runtime.poe2_local_reflex_bot import ReflexVision

    vision = ReflexVision()
    origin = (480, 271)
    frame = SimpleNamespace(hsv=np.zeros((576, 960, 3), np.uint8), patterns=[],
                            navigation=dict(originImg=origin, moveImg=(330, 271), goalKind="corridor"))
    try:
        assert vision.track_frontier([(653, 282)], origin, 576, 10) is None
        assert vision.explore_point(frame, 10) is None
        frame.navigation["goalKind"] = "label"
        assert vision.explore_point(frame, 10) == (330, 271)
    finally:
        vision.close()


def test_zone_survives_long_log_and_misread_monster_level(tmp_path):
    import numpy as np
    from play_runtime.poe2_quest_goal_matcher import QuestGoalTracker, read_latest_zone_from_log

    path = tmp_path / "KakaoClient.txt"
    entry = "[SCENE] Set Source [모래에 휩쓸린 습지]\r\n"
    path.write_bytes((entry + "일반 기록\r\n"*6500).encode())
    assert read_latest_zone_from_log(path) == "모래에 휩쓸린 습지"
    assert read_latest_zone_from_log(path, tail_bytes=17) == "모래에 휩쓸린 습지"
    frame = np.zeros((576, 960, 3), np.uint8)
    def text(crop):
        return [{"text": "스니 33", "y": 30}] if crop.shape[1] < 300 else []
    tracker = QuestGoalTracker(path, ocr_fn=text, enable_async_ocr=False)
    try:
        first = tracker.step(frame, now=1, sync_ocr=True)
        assert first["zoneChanged"] and first["currentZone"] == "모래에 휩쓸린 습지"
        with path.open("ab") as log:
            log.write(b"noise\n"*13000)
        same = tracker.step(frame, now=4, sync_ocr=True)
        assert not same["zoneChanged"] and same["currentZone"] == first["currentZone"]
        with path.open("ab") as log:
            log.write("[SCENE] Set Source [다음 지역]\n".encode() + b"noise\n"*13000)
        after = tracker.step(None)
        assert after["zoneChanged"] and after["currentZone"] == "다음 지역"
        assert not tracker.step(None)["zoneChanged"]
        path.write_text("[SCENE] Set Source [새로운 구역]\n", encoding="utf-8")
        assert tracker.step(None)["currentZone"] == "새로운 구역"
    finally:
        tracker.close()


def test_ocr_level_text_does_not_become_a_zone():
    from play_runtime.poe2_quest_goal_matcher import parse_quest_and_zone_from_ocr_lines

    for raw in ("스니 33", "2! 33", "•'일물 33", "몬스터 레벨 33"):
        assert parse_quest_and_zone_from_ocr_lines([dict(text=raw, y=30)], 190)[0] == ""
    assert parse_quest_and_zone_from_ocr_lines([dict(text="모래에 휩쓸린 습지", y=25)], 190)[0] == "모래에 휩쓸린 습지"


def test_revival_uses_supervisor_heartbeat_and_validates_worker_pid(tmp_path, monkeypatch):
    import os
    from unittest.mock import Mock
    from play_runtime import poe2_checkpoint as cp, state
    monkeypatch.setattr(state, "ROOT", tmp_path)

    processes = [Mock(pid=pid, poll=lambda: None) for pid in (11, 22, 33)]
    for attr, pid in zip(("OVERLAY_HEARTBEAT_FILE", "STREAM_STATUS_FILE", "STATUS_FILE"), (11, os.getpid(), 33)):
        save(tmp_path, attr, pid=pid, running=True)
        monkeypatch.setattr(cp.bot, attr, tmp_path / (attr + ".json"))
    for flag in ("STOP_FLAG", "STREAM_STOP_FLAG", "OVERLAY_STOP_FLAG", "PAUSE_FLAG"):
        monkeypatch.setattr(cp.bot, flag, tmp_path / flag)
    monkeypatch.setattr(cp.bot, "foreground_game_hwnd", lambda: 99)
    monkeypatch.setattr(cp.bot, "load_tools_state", lambda: dict(auto_attack=False, auto_move=False))
    monkeypatch.setattr(cp, "return_to_checkpoint", lambda worker, capture, ready: ready())
    status = dict(ok=True, pid=22, mouseX=3, mouseY=4)
    assert cp.recover(lambda *a, **kw: status, 99, processes)
    status["pid"] = 55
    assert not cp.recover(lambda *a, **kw: status, 99, processes)
    status["pid"] = 22
    save(tmp_path, "STREAM_STATUS_FILE", pid=22, running=True)
    assert not cp.recover(lambda *a, **kw: status, 99, processes)


def test_resume_once_on_app_launch_and_cancel_on_stop(tmp_path, monkeypatch):
    from unittest.mock import Mock
    import local_play
    from play_runtime import controller
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    session = Mock()
    session.is_alive.return_value = True
    factory = Mock(return_value=session)
    monkeypatch.setattr(controller, "Session", factory)
    tab = PlayChat(tmp_path)
    assert not tab.resume_on_launch()
    (tmp_path / "resume_play.flag").touch()
    assert tab.resume_on_launch()
    assert not tab.resume_on_launch()
    session.start.assert_called_once()
    tab.send("정지")
    assert not (tmp_path / "resume_play.flag").exists()
    tab.close()


def test_app_exit_keeps_resume_but_manual_and_emergency_clear_it(tmp_path, monkeypatch):
    import queue
    from play_runtime import controller as c
    from play_runtime import state
    monkeypatch.setattr(state, "ROOT", tmp_path)
    monkeypatch.setattr(c, "ROOT", tmp_path)
    monkeypatch.setattr(c.bot, "STOP_FLAG", tmp_path / "stop")
    for reason in ("app_exit", "manual", "emergency"):
        s = c.Session(queue.Queue())
        s.flags = (tmp_path / "stop",)
        s.flags[0].unlink(missing_ok=True)
        flag = tmp_path / "resume_play.flag"
        flag.touch()
        def simulate():
            if reason == "app_exit":
                s.stop(closing=True)
            elif reason == "manual":
                s.stop()
                s.stop(closing=True)
            elif reason == "emergency":
                s.stop(reason="emergency_stop")
                s.stop(closing=True)
        monkeypatch.setattr(s, "_run_session", simulate)
        s.run()
        assert flag.exists() == (reason == "app_exit")


def test_observed_bar_width_and_log_output(tmp_path, monkeypatch):
    import numpy as np
    from play_runtime import poe2_local_reflex_bot as bot, state
    monkeypatch.setattr(state, "ROOT", tmp_path)
    image = np.full((576, 960, 3), 125, np.uint8)
    image[250:254, 380:410] = 22
    image[250:254, 380:391] = (24, 27, 117)
    boxes = bot.detect_monsters_with_boxes_bgr(image)[1]
    tracker = bot.MonsterTracker()
    start = tracker.update(boxes)[0]
    image[250:254, 391:398] = (24, 27, 117)
    end = tracker.update(bot.detect_monsters_with_boxes_bgr(image)[1])[0]
    assert start["trackId"] == end["trackId"]
    assert 0 < start["barPixels"] < end["barPixels"]
    state.log_event("agent", "input", target=end["trackId"], barPixels=end["barPixels"])
    row = json.loads((tmp_path / "agent.jsonl").read_text(encoding="utf-8"))
    assert row["event"] == "input" and row["barPixels"] == end["barPixels"]
    assert row["time"] and row["pid"]


def test_surrounded_uses_map_projection_for_a_verified_exit():
    from types import SimpleNamespace
    import cv2
    import numpy as np
    from play_runtime import poe2_local_reflex_bot as bot

    mask = np.zeros((576, 960), np.uint8)
    walls = mask.copy()
    cv2.circle(walls, (480, 271), 50, 255, 3)
    nav = dict(originImg=(480, 271), fogTargets=[(200, 210)],
               renderInfo=dict(usedTabRidge=True, roiRect=(0, 0, 960, 576),
                               wallMaskRoi=walls, wallGrid=mask.copy()))
    a = SimpleNamespace(hsv=np.full((576, 960, 3), 130, np.uint8), navigation=nav,
                        zones=SimpleNamespace(forbidden=mask.copy(), transit_blocked=mask.copy()),
                        hazards=[], patterns=[], boxes=[], danger=None)
    group = [(480, 210), (540, 290), (420, 290)]
    assert bot.surrounded_exit(a, group) is not None
    assert a.danger.kind == "surrounded"
    assert nav["mapScale"] == .125
    a.zones.transit_blocked.fill(255)
    assert bot.surrounded_exit(a, group) is None
    assert a.danger is None and "mapScale" not in nav


def test_bar_sample_does_not_claim_a_hit_from_a_missing_target(tmp_path, monkeypatch):
    from play_runtime import state, poe2_local_reflex_bot as bot
    monkeypatch.setattr(state, "ROOT", tmp_path)
    bot.log_bar_sample((21, 7, 28), [{"trackId": 7, "barPixels": 18}], 21.4)
    bot.log_bar_sample((22, 7, 18), [{"trackId": 8, "barPixels": 5}], 22.4)
    rows = [json.loads(line) for line in (tmp_path / "agent.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[0]["before"] == 28 and rows[0]["after"] == 18
    assert rows[1]["after"] is None
    assert all("hit" not in row for row in rows)


def test_restart_waits_for_game_and_honors_escape(tmp_path, monkeypatch):
    from queue import Queue
    from types import SimpleNamespace
    from unittest.mock import Mock
    from play_runtime import state, controller as c

    monkeypatch.setattr(c, "ROOT", tmp_path)
    monkeypatch.setattr(state, "ROOT", tmp_path)
    monkeypatch.setattr(c, "game_target", lambda: None)
    monkeypatch.setattr(c, "ctypes", SimpleNamespace(windll=SimpleNamespace(
        user32=SimpleNamespace(GetAsyncKeyState=lambda key: 0x8000))))
    session = c.Session(Queue(), resuming=True)
    session.resume_file.touch()
    session.start_worker = Mock()
    session.run()
    session.start_worker.assert_not_called()
    assert not session.resume_file.exists()


def test_session_shutdown_and_actual_emergency_use_different_restore_rules(tmp_path, monkeypatch):
    import os
    from queue import Queue
    from unittest.mock import Mock
    from play_runtime import controller as c, state
    monkeypatch.setattr(state, "ROOT", tmp_path)
    monkeypatch.setattr(c, "ROOT", tmp_path)
    monkeypatch.setattr(c, "game_target", lambda: (7, os.getpid()))
    monkeypatch.setattr(c, "read", lambda path: {})
    for name in ("STOP_FLAG", "OVERLAY_STOP_FLAG", "STREAM_STOP_FLAG", "STREAM_STATUS_FILE", "TOOLS_STATE_FILE"):
        monkeypatch.setattr(c.bot, name, tmp_path / name)
    for emergency in (False, True):
        session = c.Session(Queue())
        session.worker = Mock(poll=lambda: None)
        session.start_worker = Mock(return_value=True)
        session.live.start = Mock()
        session.spawn = Mock(return_value=Mock(poll=lambda: 0))
        def status(*args, **kwargs):
            assert session.resume_file.is_file()
            if not emergency:
                session.stop(closing=True)
            return dict(ok=True, emergencyStopped=emergency)
        monkeypatch.setattr(c.bot, "call_worker", status)
        session.run()
        assert session.resume_file.is_file() == (not emergency)
    entries = [json.loads(s) for s in (tmp_path / "session.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["resume"] for row in entries if row["event"] == "end"] == [True, False]
    assert any(row["event"] == "emergency_stop" for row in entries)


def test_dead_frames_do_not_count_again_before_living_hud(tmp_path, monkeypatch):
    import numpy as np
    from unittest.mock import Mock
    from play_runtime import poe2_local_reflex_bot as bot

    for name in ("STOP_FLAG", "PAUSE_FLAG", "STREAM_STATUS_FILE", "STATUS_FILE", "TOOLS_STATE_FILE"):
        monkeypatch.setattr(bot, name, tmp_path / name)
    monkeypatch.setattr(bot, "call_worker", Mock(side_effect=[dict(ok=True)]*7 + [dict(ok=False, emergencyStopped=True)]))
    monkeypatch.setattr(bot, "load_tools_state", lambda: dict(auto_detect_monsters=True, auto_move=False, auto_attack=False))
    monkeypatch.setattr(bot, "check_all_modules_ready", lambda cfg: (True, ""))
    monkeypatch.setattr(bot, "load_tuning", lambda: dict(bot.DEFAULT_TUNING))
    monkeypatch.setattr(bot, "shutdown_all_linked_tools", Mock(return_value={}))
    monkeypatch.setattr(bot, "write_debug_boxes", Mock())
    monkeypatch.setattr(bot, "QuestGoalTracker", Mock(return_value=Mock(log_path=None)))
    monkeypatch.setattr(bot, "log_event", Mock())
    monkeypatch.setattr(bot, "diagnose_and_tune_on_death", Mock())
    monkeypatch.setattr(bot, "estimate_hp_mp_ratio_bgr", lambda frame: (0, .5))
    monkeypatch.setattr(bot.time, "sleep", lambda seconds: None)
    image = np.zeros((576, 960, 3), np.uint8)
    image[353:395, 421:538, 2] = 200
    monkeypatch.setattr(bot, "capture_game_frame", lambda live: (dict(ok=True, path="dead.jpg"), image, None, "LOADING_SAFE_PAUSE"))
    bot.main()
    assert bot.read_json_safe(bot.STATUS_FILE)["deaths"] == 1
    bot.diagnose_and_tune_on_death.assert_not_called()


def test_target_status_effect_icon_is_not_a_portal():
    import cv2
    import numpy as np
    from play_runtime import poe2_local_reflex_bot as bot
    image = np.zeros((576, 960, 3), np.uint8)
    cv2.rectangle(image, (459, 64), (467, 74), (0, 108, 220), -1)
    cv2.rectangle(image, (550, 280), (558, 290), (0, 108, 220), -1)
    assert bot.detect_zone_portal_exits_bgr(image) == [(554, 285)]
    zones = bot.build_interaction_zones_bgr(image)
    assert zones.forbidden[285, 554]
    assert not zones.forbidden[190, 385]


def test_smooth_aim_does_not_wait_twice_for_slow_mouse_worker(monkeypatch):
    from play_runtime import poe2_local_reflex_bot as bot
    elapsed = 0.
    moves = []
    waits = []
    def worker(event, args):
        nonlocal elapsed
        elapsed += .04
        moves.append(args)
        return {"ok": True}
    monkeypatch.setattr(bot.time, "perf_counter", lambda: elapsed)
    monkeypatch.setattr(bot, "_LAST_CURSOR_XY", None)
    result = bot.smooth_move_cursor(worker, 300, 140, start_xy=(10, 30), settle_fn=waits.append)
    assert result == (300, 140)
    assert len(moves) >= 5 and moves[-1] == {"x": 300, "y": 140}
    assert not waits


def test_dense_pack_can_force_distance_before_surrounding():
    from play_runtime.poe2_local_reflex_bot import _surrounding_enemies
    def enemies(points):
        return [dict(kind="hp_bar", aimX=x, aimY=y) for x, y in points]
    crowd = enemies([(526, 271), (555, 285), (582, 265), (600, 295), (613, 253)])
    assert len(_surrounding_enemies(crowd, 960, 576)) == 5
    assert not _surrounding_enemies(crowd[:3], 960, 576)
    assert not _surrounding_enemies(enemies([(670, 240), (671, 260), (673, 270), (675, 285), (677, 296)]), 960, 576)


def test_skill_keys_follow_game_mapping_without_using_system_shortcuts():
    from play_runtime.skill_bar import bindings
    config = """[ACTION_KEYS]
use_bound_skill1=1
use_bound_skill2=4
use_bound_skill3=2
use_bound_skill4=81
use_bound_skill5=87
use_bound_skill6=69
use_bound_skill7=82
use_bound_skill8=84
use_bound_skill9=81 2
use_bound_skill10=87 2
use_bound_skill11=69 2
use_bound_skill12=82 2
use_bound_skill13=84 2
use_dodge_roll=32
[WASD_ACTION_KEYS]
use_bound_skill5=69
"""
    keys = bindings(config)
    assert [keys[i] for i in range(1, 14)] == ["LMB", "MMB", "RMB", "Q", "W", "E", "R", "T",
                                             "Ctrl+Q", "Ctrl+W", "Ctrl+E", "Ctrl+R", "Ctrl+T"]
    assert bindings(config.replace("skill7=82", "skill7=70"))[7] == "F"
    assert 7 not in bindings(config.replace("skill7=82", "skill7=27"))
    assert 7 not in bindings(config.replace("skill7=82", "skill7=91"))


def test_skill_policy_follows_icon_not_key_and_obeys_availability():
    from play_runtime.skill_bar import SkillBar
    bar = SkillBar()
    bar.slots = {"RMB": "Ice_Shot", "R": "Escape_Shot", "Q": "Snipers_Mark", "W": "Barrage", "E": "Snipe"}
    bar.ready = set(bar.slots)
    assert bar.choose(10, .10, 2, .8, .8, True, True) == "R"
    bar.slots["T"] = bar.slots.pop("R")
    bar.ready = set(bar.slots)
    assert bar.choose(10, .10, 2, .8, .8, True, True) == "T"
    bar.ready.remove("T")
    assert bar.choose(10, .10, 2, .8, .8, True, True) == "RMB"
    bar.ready = {"Q", "E", "RMB", "W"}
    assert bar.choose(11, .34, 1, .9, .9, True, False) == "Q"
    bar.used("Q", 11)
    assert bar.choose(12, .34, 1, .9, .9, True, False) == "RMB"
    assert bar.choose(12, .34, 1, .9, .9, True, False, frozen=True) == "W"
    bar.used("W", 12)
    assert bar.choose(13, .34, 1, .9, .9, True, False, frozen=True) == "E"
    bar.used("E", 13)
    assert bar.choose(13.5, .34, 1, .9, .9, True, False) == "RMB"
    bar.slots = {"T":"Lightning_Arrow", "Ctrl+Q":"Rain_of_Arrows"}
    bar.ready = set(bar.slots)
    assert bar.choose(25, .28, 4, .8, .8, True, False) == "Ctrl+Q"
    bar.ready.clear()
    assert bar.choose(26, .28, 2, .9, .9, True, False) is None


def test_safely_lowered_hotbar_and_unsupported_keys():
    from play_runtime import poe2_local_reflex_bot as bot
    from unittest.mock import Mock
    worker = Mock(return_value={"ok": True, "mouseX": 1, "mouseY": 2})
    for key in ("R", "T", "E", "Ctrl+Q", "Ctrl+T", "F"):
        result = bot.aim_and_fire_target(worker, 260, 220, action=key, jitter_px=0, settle_fn=lambda _: None)
        assert result["ok"]
        assert worker.call_args.args[1]["keys"] == key
    for key in ("Esc", "Alt+F4", "Win+R", "Tab", "Enter"):
        assert not bot.aim_and_fire_target(worker, 260, 220, action=key)["ok"]


def test_worker_supports_configured_skills_and_always_releases_alt_bar():
    from play_runtime.state import ASSETS
    source = (ASSETS / "game_worker.ps1").read_text(encoding="utf-8-sig")
    assert "use_bound_skill" in source and "capture_secondary" in source
    assert "finally" in source.split("'capture_secondary' {", 1)[1].split("'mouse_move' {", 1)[0]
    assert "INVALID_KEY" in source and "IsGame($GameHwnd, $GamePid)" in source


def test_icon_replacement_empty_bar_and_cooldown(tmp_path, monkeypatch):
    import numpy as np
    from play_runtime import skill_bar as sb

    rng = np.random.default_rng(14)
    icons = [rng.integers(0, 255, size=(22, 22, 3), dtype=np.uint8) for _ in range(3)]
    names = ["Ice_Shot", "Escape_Shot", "Arc"]
    meta = dict(zip(names, [("얼음 화살", "primary"), ("탈출 사격", "retreat"), ("연쇄 번개", "primary")]))
    refs = sb.fingerprints(icons)
    monkeypatch.setattr(sb, "catalog", lambda: (names, meta, refs, np.array([i.mean() for i in icons])))
    ini = tmp_path / "game.ini"
    ini.write_text("[ACTION_KEYS]\nuse_bound_skill7=82\nuse_bound_skill8=84\nuse_bound_skill13=84 2\n")
    im = np.zeros((576, 960, 3), np.uint8)
    im[541:563, 785:807] = icons[1]
    bar = sb.SkillBar(ini)
    bar.scan(im, 1)
    assert bar.slots == {"R": "Escape_Shot"}
    im[541:563, 785:807] = icons[0]
    im[541:563, 812:834] = icons[1]
    assert not bar.confirm(im, "R")
    bar.scan(im, 2)
    assert bar.slots == {"R": "Ice_Shot", "T": "Escape_Shot"}
    im[541:563, 812:834] = icons[2]
    assert not bar.confirm(im, "T")
    bar.scan(im, 3, secondary=True)
    assert bar.slots["Ctrl+T"] == "Arc"
    im[541:563, 785:807] = icons[0] // 2
    im[541:563, 812:834] = 0
    bar.scan(im, 4)
    assert "R" not in bar.ready and "T" not in bar.ready


def test_gemini_header_shows_recognized_skills(tmp_path):
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    tab = PlayChat(tmp_path)
    save(tmp_path, "reflex_bot_status", running=True,
         skills={"R": {"name":"탈출 사격", "role":"retreat", "ready":True}})
    tab.refresh()
    assert "R" in tab.skills.text() and "탈출 사격" in tab.skills.text()
    tab.close()


def test_loot_is_a_gemini_click_and_rejects_equipment_and_stale_labels(tmp_path, monkeypatch):
    import threading
    import cv2
    import numpy as np
    from unittest.mock import Mock
    from play_runtime import computer, state
    monkeypatch.setattr(state, "ROOT", tmp_path)
    frame = np.full((576, 960, 3), 137, np.uint8)
    for x in (510, 740):
        cv2.rectangle(frame, (x, 298), (x+96, 314), (16, 16, 16), -1)
        cv2.putText(frame, "SKILL GEM", (x+4, 310), cv2.FONT_HERSHEY_SIMPLEX, .36, (145, 177, 193), 1)
    controls = computer.GameComputer(tmp_path, threading.Event())
    click = Mock(return_value={"ok": True})
    controls.send_click = click
    cards = controls.offer(frame, 100)
    assert len(cards) == 1
    key = next(iter(cards))
    assert not click.called
    assert not controls.pick("not-offered", "gem", 101)["ok"]
    assert not controls.pick(key, "equipment_slot", 101)["ok"]
    assert controls.pick(key, "gem", 102)["ok"]
    assert not controls.pick(key, "gem", 103)["ok"]
    click.assert_called_once()
    cards = controls.offer(frame, 200)
    assert not controls.pick(next(iter(cards)), "gem", 215)["ok"]
    assert click.call_count == 1


def test_loot_guard_detects_changed_nameplate():
    import numpy as np
    from play_runtime.computer import same_label
    original = np.full((576,960,3), 128, np.uint8)
    original[241:254, 470:530] = 17
    original[244:251, 475:525:3] = 175
    box = (470,241,60,13)
    assert same_label(original, original.copy(), box)
    changed = original.copy()
    changed[241:254, 470:530] = 80
    assert not same_label(original, changed, box)


def test_local_commands_do_not_expose_mouse_or_keyboard():
    from play_runtime import live
    assert not hasattr(live,"TOOLS") and not hasattr(live.Live,"session")


def test_manual_session_start_clears_stale_panel_hold_flag(tmp_path, monkeypatch):
    import queue
    from play_runtime import controller as c, state
    monkeypatch.setattr(state, "ROOT", tmp_path)
    monkeypatch.setattr(c, "ROOT", tmp_path)
    monkeypatch.setattr(c, "game_target", lambda: None)
    flag = tmp_path / "panel_hold.flag"
    flag.touch()
    s = c.Session(queue.Queue(), resuming=False)
    assert s.live.computer.manual is True
    s._run_session()
    assert not flag.exists()
    assert s.live.computer.manual is False


def test_resumed_session_clears_stale_panel_hold_in_active_field_mode(tmp_path, monkeypatch):
    import queue
    import time as _t
    from unittest.mock import Mock
    from play_runtime import controller as c, state
    monkeypatch.setattr(state, "ROOT", tmp_path)
    monkeypatch.setattr(c, "ROOT", tmp_path)
    flag = tmp_path / "panel_hold.flag"
    flag.touch()
    s = c.Session(queue.Queue(), resuming=True)
    assert s.live.computer.manual is True
    s.worker = Mock()
    s.worker.poll.return_value = None
    s.worker.pid = 999
    s.live.connected = True
    monkeypatch.setattr(c.psutil, "pid_exists", lambda pid: True)
    monkeypatch.setattr(c.bot, "call_worker", lambda name, *a, **kw: {"ok": True})
    monkeypatch.setattr(c.bot, "foreground_game_hwnd", lambda: 12345)
    monkeypatch.setattr(c.bot, "write_json_safe", lambda *a, **kw: None)
    monkeypatch.setattr(c.bot, "load_tuning", lambda: {"hp_flask_threshold": 0.5, "mp_flask_threshold": 0.3})
    fake_overlay = Mock(pid=101)
    fake_overlay.poll.return_value = None
    fake_bot = Mock(pid=102)
    fake_bot.poll.return_value = None
    procs = iter([fake_overlay, fake_bot])
    monkeypatch.setattr(s, "spawn", lambda args: next(procs))
    now_wall = _t.time()
    monkeypatch.setattr(
        c,
        "read",
        lambda p: (
            {"pid": 101, "running": True, "ts": now_wall, "captureExcluded": True}
            if p == c.bot.OVERLAY_HEARTBEAT_FILE
            else {"pid": 102, "running": True, "updatedAt": now_wall, "mode": "MOVE", "currentZone": "모래에 휩쓸린 습지", "lastHpRatio": 0.9, "lastMpRatio": 0.9}
        ),
    )
    armed_calls = []
    orig_tools = s.tools
    def record_tools(detect, enabled):
        armed_calls.append((detect, enabled))
        if enabled or len(armed_calls) >= 5:
            s.stop_event.set()
    monkeypatch.setattr(s, "tools", record_tools)
    s.flags = (tmp_path / "stop",)
    s.cycle(12345, 777)
    assert not flag.exists()
    assert s.live.computer.manual is False
    assert (True, True) in armed_calls


def test_bfs_move_point_recovers_when_center_has_wall_noise_pixels():
    import time as _t
    import cv2
    import numpy as np
    from play_runtime import poe2_local_reflex_bot as bot
    h, w = 576, 960
    img = np.full((h, w, 3), (45, 50, 52), dtype=np.uint8)
    cx, cy = round(w * 0.50), round(h * 0.47)
    x0, x1, y0, y1 = bot._map_bounds(w, h)
    walls = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    fog = np.zeros_like(walls)
    cv2.circle(walls, (cx - x0, cy - y0), 4, 255, -1)
    cv2.circle(fog, (cx - x0 + 130, cy - y0 + 60), 22, 255, -1)
    zones = bot.InteractionZones(
        waypoints=[],
        exits=[],
        goals=[],
        waypoint_mask=np.zeros((h, w), dtype=np.uint8),
        forbidden=np.zeros((h, w), dtype=np.uint8),
        transit_blocked=np.zeros((h, w), dtype=np.uint8),
    )
    res = bot.choose_bfs_frontier_direction_from_map_bgr(
        img,
        current_dir_idx=1,
        blocked_until={},
        now=_t.time(),
        return_debug=True,
        zones=zones,
        prepared_walls=walls,
        prepared_fog=fog,
    )
    assert res is not None
    assert res[4]["moveImg"] is not None


def test_rest_scheduler_random_window_combat_defer_and_resume():
    import random
    from play_runtime.controller import RestScheduler

    sched = RestScheduler(rng=random.Random(42))
    assert 50 * 60 <= sched.play_target <= 60 * 60

    t = 1000.0
    hold, evt = sched.update(t, mode="MOVE", detected_monsters=0, in_field=True)
    assert not hold and evt is None

    # Simulate active play up to play_target in 2s ticks
    steps = int(sched.play_target // 2.0) + 2
    for _ in range(steps):
        t += 2.0
        hold, evt = sched.update(t, mode="COMBAT", detected_monsters=2, in_field=True)
        # Must NOT start resting while in combat!
        assert not hold and evt is None
    assert not sched.resting

    # Combat ends -> wait quiet window (2.0s) -> enters rest for 5..10 min
    t += 1.0
    hold, evt = sched.update(t, mode="MOVE", detected_monsters=0, in_field=True)
    assert not hold and evt is None
    t += 1.5
    hold, evt = sched.update(t, mode="MOVE", detected_monsters=0, in_field=True)
    assert hold is True and evt is not None and evt[0] == "rest_start"
    assert 5.0 <= evt[1]["restMinutes"] <= 10.0
    st = sched.status(t)
    assert st["resting"] is True and 295 <= st["restRemainingSec"] <= 605 and st["nextRestInSec"] == 0

    # If a monster approaches during rest, yield hold temporarily for defense without resetting rest
    t += 10.0
    hold_combat, evt_combat = sched.update(t, mode="COMBAT", detected_monsters=1, in_field=True)
    assert hold_combat is False and evt_combat is None and sched.resting is True

    # After rest duration elapses -> resumes automatically and picks a new 50..60m target
    t = sched.rest_end_at + 0.5
    hold, evt = sched.update(t, mode="MOVE", detected_monsters=0, in_field=True)
    assert hold is False and evt is not None and evt[0] == "rest_end"
    assert sched.resting is False
    assert 50 * 60 <= sched.play_target <= 60 * 60
    st2 = sched.status(t)
    assert st2["resting"] is False and st2["restRemainingSec"] == 0 and st2["nextRestInSec"] >= 2990


def test_mcp_play_status_exposes_rest_fields(tmp_path, monkeypatch):
    import json
    from play_runtime import state
    from mcp_server import Poe2GuideMCPServer

    monkeypatch.setattr(state, "ROOT", tmp_path)
    (tmp_path / "continuous_stream_status.json").write_text(
        json.dumps({"running": True, "live": {"state": "streaming", "frames": 10}, "resting": True, "restRemainingSec": 420, "nextRestInSec": 0}),
        encoding="utf-8",
    )
    (tmp_path / "reflex_bot_status.json").write_text(json.dumps({"running": True, "mode": "MOVE"}), encoding="utf-8")
    (tmp_path / "overlay_heartbeat.json").write_text(json.dumps({"running": True}), encoding="utf-8")
    srv = Poe2GuideMCPServer()
    st = srv._play_status()
    assert st["resting"] is True
    assert st["restRemainingSec"] == 420
    assert st["nextRestInSec"] == 0


def test_fallback_farm_tracker_triggers_on_repeated_deaths_and_instance_reset():
    from play_runtime.controller import FallbackFarmTracker, previous_combat_zone

    assert previous_combat_zone("모래에 휩쓸린 습지") == "드레드노트"
    assert previous_combat_zone("오검 마을") == "오검 농지"

    tracker = FallbackFarmTracker(death_threshold=3, death_window_sec=900.0, map_clear_stall_sec=20.0)
    assert tracker.record_death("모래에 휩쓸린 습지", 100.0) is None
    assert tracker.record_death("모래에 휩쓸린 습지", 200.0) is None
    evt = tracker.record_death("모래에 휩쓸린 습지", 300.0)
    assert evt is not None and evt[0] == "fallback_farming_start"
    assert evt[1]["originZone"] == "모래에 휩쓸린 습지"
    assert evt[1]["fallbackZone"] == "드레드노트"
    assert tracker.status("모래에 휩쓸린 습지")["farmingFallback"] is True

    # Farming in previous zone until fog/monsters exhausted -> requests instance reset
    tracker.update_progress("드레드노트", 400.0, mode="MOVE", detected_monsters=0, has_frontier=False)
    assert tracker.instance_reset_needed is False
    tracker.update_progress("드레드노트", 425.0, mode="MOVE", detected_monsters=0, has_frontier=False)
    assert tracker.instance_reset_needed is True

    reset_evt = tracker.mark_instance_reset("드레드노트", 430.0)
    assert reset_evt[0] == "map_instance_reset"
    assert tracker.instance_resets == 1
    assert tracker.instance_reset_needed is False

    # Level-up completes fallback farming and returns to origin zone
    tracker.start_level = 33
    done_evt = tracker.update_progress("드레드노트", 500.0, mode="MOVE", detected_monsters=0, has_frontier=True, level=34)
    assert done_evt is not None and done_evt[0] == "fallback_farming_complete"
    assert tracker.active is False


def test_guide_control_and_worker_support_ctrl_click():
    from pathlib import Path
    from play_runtime import guide_control
    assert "ctrl_click" in guide_control.PANEL_ACTIONS
    ps1 = Path("play_runtime/game_worker.ps1").read_text(encoding="utf-8")
    assert "'ctrl_click'" in ps1

def test_local_expired_offer_is_never_sent(tmp_path):
    from play_runtime.live import Live
    import threading,queue
    from unittest.mock import Mock
    app=Live(tmp_path,threading.Event(),queue.Queue())
    app.computer.service_cards={"old":("check_bag",None)}
    app.computer.ready=Mock(return_value=True)
    app.computer.next_service=0
    app.computer.storage_step=Mock()
    app.local_storage(app.computer)
    app.computer.storage_step.assert_not_called()

def test_damage_tracking_does_not_credit_disappearance_or_another_target(tmp_path,monkeypatch):
    from play_runtime import play_audit as pa
    import numpy as np
    monkeypatch.setattr(pa,"log_event",lambda *a,**k:None)
    a=pa.PlayAudit(tmp_path)
    f=np.zeros((576,960,3),np.uint8)
    b=dict(trackId=1,kind="hp_bar",barPixels=28,aimX=210,aimY=280)
    a.shot(f,b,"Ice_Shot",10)
    a.observe(f,[dict(b,trackId=2,barPixels=5)],10.5,(0,0))
    a.observe(f,[],13,(0,0))
    assert a.counts["unknown"]==1 and not a.counts["hit"] and not a.counts["kill"]
    a.shot(f,b,"Ice_Shot",15)
    a.observe(f,[dict(b,barPixels=6)],15.4,(0,0))
    for t in (15.6,15.9,16.1,16.6):
        a.observe(f,[],t,(0,0))
    assert a.counts["hit"]==1 and a.counts["kill"]==1
    assert len(list((tmp_path/"combat_evidence").glob("*.jpg")))==2
    a.shot(f,b,"Ice_Shot",20)
    a.observe(f,[dict(b,barPixels=8)],20.4,(0,0))
    a.observe(f,[],20.7,(30,30))
    a.observe(f,[],23,(0,0))
    assert a.counts["kill"]==1


def test_motion_repeated_without_hp_is_suspect_not_a_kill(tmp_path,monkeypatch):
    from play_runtime import play_audit as pa
    import numpy as np
    monkeypatch.setattr(pa,"log_event",lambda *a,**k:None)
    a=pa.PlayAudit(tmp_path)
    f=np.zeros((576,960,3),np.uint8)
    b=dict(trackId=3,kind="motion",aimX=300,aimY=200,barPixels=None)
    a.shot(f,b,"Ice_Shot",1)
    a.observe(f,[b],1.5,(0,0))
    a.shot(f,b,"Ice_Shot",1.6)
    for t in (2,2.5,3,3.7):
        a.observe(f,[b],t,(0,0))
    assert a.counts["suspect"]==1 and not a.counts["kill"] and not a.counts["hit"]
    a.shot(f,b,"Ice_Shot",5)
    a.observe(f,[dict(b,kind="hp_bar",barPixels=30)],5.3,(0,0))
    a.observe(f,[],7.3,(0,0))
    assert a.counts["suspect"]==1


def test_quest_stall_distinguishes_no_path_from_combat(tmp_path,monkeypatch):
    from play_runtime import play_audit as pa
    monkeypatch.setattr(pa,"log_event",lambda *a,**k:None)
    a=pa.PlayAudit(tmp_path)
    for t in range(130):
        status=a.progress("습지","지구라트 찾기",t,(100,100),"MOVE",True)
    assert status["reason"]=="no_path" and status["goalSeconds"]>=120
    assert a.progress("습지","지구라트 찾기",131,(100,100),"COMBAT",False)["reason"]=="combat"
    assert a.progress("습지","지구라트 찾기",132,(200,100),"MOVE",False)["reason"]=="exploring"
    assert a.progress("다음 지역","새 목표",133,None,"MOVE",False)["goalSeconds"]==0

def test_audit_ui_describes_uncertain_outcomes_and_no_path():
    from local_play import audit_text
    text=audit_text(dict(questAudit=dict(reason="no_path",goal="지구라트 찾기",goalSeconds=270),
                         combatAudit=dict(hit=4,kill=1,suspect=2,unknown=3,unchanged=5,detected=8),
                         detectedMonsters=2))
    for label in ("지구라트 찾기","경로 없음","체력 감소 4","처치 추정 1","오탐 의심 2","판정 보류 3"):
        assert label in text

def test_audit_flags_prolonged_target_without_attack(tmp_path,monkeypatch):
    from play_runtime import play_audit as pa
    import numpy as np
    monkeypatch.setattr(pa,"log_event",lambda *a,**k:None)
    a=pa.PlayAudit(tmp_path)
    f=np.zeros((576,960,3),np.uint8)
    b=dict(trackId=1,kind="hp_bar",barPixels=28,aimX=210,aimY=280)
    for t in range(8):
        a.observe(f,[b],t,(0,0))
    assert a.summary()["targetWait"]==7
    a.shot(f,b,"Ice_Shot",8)
    assert a.summary()["targetWait"]==0
    a.observe(f,[],9,(0,0))
    assert not a.summary()["targetWait"]

def test_audit_real_log_signature_and_saved_image(tmp_path,monkeypatch):
    from play_runtime import play_audit as pa,state
    from local_play import audit_rows
    import os,time,numpy as np
    monkeypatch.setattr(state,"ROOT",tmp_path)
    a=pa.PlayAudit(tmp_path)
    f=np.zeros((576,960,3),np.uint8)
    b=dict(trackId=1,kind="hp_bar",barPixels=27,aimX=420,aimY=287)
    now=time.time()
    a.shot(f,b,"Ice_Shot",now)
    a.shot(f,b,"Ice_Shot",now+.45)
    a.interrupt()
    rows=audit_rows(tmp_path,os.getpid())
    assert len(rows)==2 and rows[1]["targetKind"]=="hp_bar"
    assert (a.folder/rows[1]["image"]).exists()
    for handler in state._event_logger(tmp_path/"audit.jsonl").handlers:
        handler.close()

def test_combat_evidence_keeps_damage_frame_when_target_vanishes(tmp_path,monkeypatch):
    import numpy as np,cv2
    from play_runtime import play_audit as pa
    monkeypatch.setattr(pa,"log_event",lambda *a,**kw:None)
    audit=pa.PlayAudit(tmp_path)
    f=np.zeros((576,960,3),np.uint8)
    b=dict(trackId=2,kind="hp_bar",barPixels=25,aimX=350,aimY=280)
    audit.shot(f,b,"Ice_Shot",1)
    audit.observe(f+200,[dict(b,barPixels=13)],1.4,(0,0))
    audit.observe(f,[],3,(0,0))
    proof=cv2.imread(str(audit.folder/audit.last["image"]))
    assert proof[40,230,1]>180 and audit.last["after"]==13
    assert "damageTile" not in audit.last

def test_elite_hud_requires_coloured_name_and_matching_bar_damage(tmp_path,monkeypatch):
    import numpy as np,cv2
    from play_runtime import play_audit as pa
    monkeypatch.setattr(pa,"log_event",lambda *a,**k:None)
    def frame(x,width,colour,word="BOSS"):
        f=np.zeros((576,960,3),np.uint8)
        f[29:41,x:x+width]=(22,20,110)
        cv2.putText(f,word,(464,38),0,.35,colour,1)
        return f
    white=frame(386,165,(255,255,255))
    rare=frame(386,165,(10,190,230))
    boss=frame(293,320,(32,124,230))
    assert pa.special_bar(white) is None
    assert pa.special_bar(rare)[0]=="rare"
    assert pa.special_bar(boss)[0]=="boss"
    b=dict(trackId=2,kind="hp_bar",barPixels=26,aimX=420,aimY=320)
    a=pa.PlayAudit(tmp_path)
    a.shot(boss,b,"Ice_Shot",10)
    a.observe(frame(293,240,(32,124,230)),[dict(b,barPixels=19)],10.5,(0,0))
    a.observe(white,[],12,(0,0))
    assert a.last["special"]=="boss" and a.last["specialDamage"]
    assert a.counts["bossDamage"]==1
    a.shot(rare,b,"Ice_Shot",15)
    a.observe(frame(386,90,(10,190,230),"OTHER"),[dict(b,barPixels=12)],15.5,(0,0))
    a.observe(white,[],17,(0,0))
    assert not a.last["specialDamage"]
    a.shot(boss,b,"Ice_Shot",20)
    a.observe(boss,[dict(b,barPixels=3)],20.4,(0,0))
    a.observe(white,[],22,(0,0))
    assert not a.last["specialDamage"] and a.counts["bossDamage"]==1
    assert a.counts["bossShots"]==2

def test_combat_rhythm_depends_on_approach_pressure_and_damage():
    from play_runtime import poe2_local_reflex_bot as b
    enemy=dict(aimX=700,aimY=270,vx=0,vy=0)
    calm=b.burst_limit([enemy],960,576,.95,.83,True)
    incoming=b.burst_limit([dict(enemy,vx=-35)],960,576,.95,.83,False)
    crowd=b.burst_limit([enemy,dict(enemy,aimX=384),dict(enemy,aimY=320)],960,576,.6,.2,False)
    assert calm>incoming>=crowd==1
    assert b.burst_limit([enemy],960,576,.95,.83,False)<calm
    assert b.burst_limit([enemy],960,576,.95,.1,True)<calm


def test_strafe_uses_open_side_and_never_crosses_a_wall():
    from types import SimpleNamespace
    import numpy as np
    from play_runtime import poe2_local_reflex_bot as b
    z=np.zeros((576,960),np.uint8)
    zones=SimpleNamespace(forbidden=z.copy(),transit_blocked=z.copy())
    nav=dict(originImg=(480,271),renderInfo=dict(wallMaskRoi=z.copy(),roiRect=(0,0,960,576)))
    a=SimpleNamespace(hsv=np.full((576,960,3),120,np.uint8),zones=zones,navigation=nav,hazards=[],patterns=[],boxes=[dict(aimX=590,aimY=271,x=576,y=220,w=44,h=70)])
    zones.forbidden[:272]=255
    point=b.combat_step(a,(590,271),None)
    assert point and point[1]>271 and point[0]<480
    zones.transit_blocked[272,:]=255
    assert not b.combat_step(a,(590,271),None)

def test_automatic_play_has_no_trade_search_tool():
    from play_runtime import live
    assert not hasattr(live,"boot_offers")


def test_boss_full_frame_saved_with_time_and_without_an_attack(tmp_path,monkeypatch):
    import numpy as np,cv2,time
    from play_runtime import play_audit as pa
    monkeypatch.setattr(pa,"log_event",lambda *a,**k:None)
    f=np.zeros((576,960,3),np.uint8)
    f[29:41,293:622]=(22,20,110)
    cv2.putText(f,"Boss",(464,38),0,.35,(32,124,230),1)
    a=pa.PlayAudit(tmp_path)
    a.observe(f,[],time.time(),(0,0))
    files=list((tmp_path/"encounters").glob("*.jpg"))
    assert len(files)==1 and cv2.imread(str(files[0])).shape==f.shape
    assert a.counts["bossShots"]==0

def test_death_chart_not_spectate_and_no_blind_click(monkeypatch):
    import numpy as np
    from play_runtime import poe2_checkpoint as cp
    for x,revive in [(409,480),(337,551)]:
        f=np.zeros((576,960,3),np.uint8)
        monkeypatch.setattr(cp,"revive_point",lambda img:(revive,430))
        assert cp.chart_point(f) is None
        for dx,h in [(-5,6),(-2,11),(1,3),(5,8)]:
            f[435-h:435,x+dx:x+dx+2]=190
        assert cp.chart_point(f)==(x,430)
        monkeypatch.setattr(cp,"revive_point",lambda _:None)
        assert not cp.chart_point(f)


def test_record_stats_before_revive_only_once_per_death(tmp_path,monkeypatch):
    import numpy as np,cv2
    from play_runtime import poe2_checkpoint as cp
    monkeypatch.setattr(cp,"log_event",lambda *a,**kw:None)
    report=cp.DeathRecap(tmp_path)
    before=np.zeros((576,960,3),np.uint8)
    stats=before.copy()
    stats[95:354,150:820]=125
    monkeypatch.setattr(cp,"chart_point",lambda f:(409,430))
    monkeypatch.setattr(cp,"revive_point",lambda f, **kwargs:(480,430))
    actions=[]
    def click(xy,check):
        assert check(before)
        actions.append(xy)
        return True
    assert not report.advance(before,click,1)
    assert not report.advance(before,click,1.15)
    assert report.advance(stats,click,2)
    assert len(actions)==1
    assert report.saved and np.array_equal(cv2.imread(str(report.saved)),stats)
    assert report.advance(stats,click,4)
    assert len(actions)==1


def test_missing_death_chart_falls_back_without_an_unverified_click(tmp_path,monkeypatch):
    import numpy as np
    from play_runtime import poe2_checkpoint as cp
    monkeypatch.setattr(cp,"log_event",lambda *a,**kw:None)
    report=cp.DeathRecap(tmp_path)
    monkeypatch.setattr(cp,"chart_point",lambda f:None)
    monkeypatch.setattr(cp,"revive_point",lambda f, **kwargs:(480,430))
    f=np.zeros((576,960,3),np.uint8)
    assert report.advance(f,None,1) is False
    assert report.advance(f,None,3.5) is True
    assert report.saved is None

def test_farm_trip_requires_arrival_and_one_level_then_verified_return():
    from play_runtime.controller import FallbackFarmTracker
    t=FallbackFarmTracker()
    zone="모래에 휩쓸린 습지"
    for n in (10,150,310):
        t.record_death(zone,n)
    def step(place,level):
        return t.update_progress(place,400,mode="MOVE",detected_monsters=0,has_frontier=True,level=level)
    step(zone,37)
    assert t.start_level is None and t.destination()=="드레드노트"
    step("드레드노트",37)
    assert t.start_level==37 and not t.destination()
    step("아르듀라 카라반",38)
    assert t.active
    step("드레드노트",38)
    assert t.destination()==zone
    assert step(zone,38)[0]=="fallback_return_verified"
    assert not t.destination() and not t.active
    assert not t.record_death(zone,500)

def test_farm_travel_blocks_wrong_or_unverified_destination(monkeypatch):
    import numpy as np
    from play_runtime import farm_travel as travel
    f=np.zeros((576,960,3),np.uint8)
    monkeypatch.setattr(travel,"passive_text",lambda p:[dict(text="드레드노트 선봉대",x=120,y=80,w=50,h=10)])
    assert not travel.destination_visible(f,"드레드노트",(400,260))
    monkeypatch.setattr(travel,"passive_text",lambda p:[dict(text="드레드노트",x=120,y=80,w=50,h=10)])
    assert travel.destination_visible(f,"드레드노트",(400,260))
    assert not travel.destination_visible(f,"모래에 휩쓸린 습지",(400,260))


def test_tabs_route_kept_items_only_to_correct_tab():
    from play_runtime.inventory import tab_kind
    assert tab_kind("미가공 스킬 젬")=="스킬"
    assert tab_kind("화폐")=="화폐"
    assert tab_kind("에센스")=="에센스"
    assert tab_kind("지도")=="지도"
    assert tab_kind("활")=="창고"
    assert tab_kind("퀘스트 아이템") is None
    assert not tab_kind("알 수 없음")

def test_actual_level_for_farming_excludes_chat_and_monster_level(tmp_path):
    from play_runtime.controller import latest_player_level
    f=tmp_path/"KakaoClient.txt"
    f.write_text("[INFO Client 4] : 레인저 님이 37레벨이 되었습니다.\n[INFO Client 4] @상인: 99레벨이 되었습니다.\n[DEBUG Client 1] Generating level 33 area X\n",encoding="utf8")
    assert latest_player_level(f)==37

def test_fifteen_minutes_force_reset_only_for_active_farming():
    from play_runtime.controller import FallbackFarmTracker
    t=FallbackFarmTracker()
    origin="모래에 휩쓸린 습지"
    zone="드레드노트"
    def tick(at,where=zone,mode="MOVE",paused=False,level=37):
        return t.update_progress(where,at,mode=mode,detected_monsters=int(mode=="COMBAT"),
                                 has_frontier=True,level=level,paused=paused)
    tick(0,origin)
    tick(1800,origin)
    assert not t.instance_reset_needed and not t.destination()
    for ts in (1810,1820,1830):
        t.record_death(origin,ts)
    tick(1840,origin)
    tick(2000)
    tick(2450)
    tick(2450,paused=True)
    tick(3000,paused=True)
    tick(3000)
    tick(3200)
    tick(3200,"아르듀라 카라반")
    tick(4000)
    tick(4249)
    assert not t.instance_reset_needed
    assert t.status(zone)["farmRemainingSec"]==1
    tick(4250,mode="COMBAT")
    assert t.instance_reset_needed and t.status(zone)["resetReason"]=="time_limit"
    assert t.instance_resets==0
    assert not t.confirm_instance(zone,"G2_12__42",4252)
    assert not t.confirm_instance(zone,"G2_12__42",4253)
    assert not t.confirm_instance(zone,"G3_1__43",4254)
    assert t.confirm_instance(zone,"G2_12__43",4255)[0]=="map_instance_reset"
    assert t.instance_resets==1 and not t.instance_reset_needed
    assert t.status(zone)["farmRemainingSec"]==900
    tick(5155,level=38)
    assert not t.instance_reset_needed and t.destination()==origin
    tick(5160,origin,level=38)
    tick(8060,origin,level=38)
    assert not t.instance_reset_needed and not t.destination()


def test_farm_clear_timer_does_not_reset_on_short_lull_or_in_quest():
    from play_runtime.controller import FallbackFarmTracker
    t=FallbackFarmTracker()
    def idle(at):
        t.update_progress("드레드노트",at,mode="MOVE",detected_monsters=0,has_frontier=False)
    idle(0)
    idle(500)
    assert not t.instance_reset_needed
    for n in (501,502,503):
        t.record_death("모래에 휩쓸린 습지",n)
    idle(505)
    idle(529)
    assert not t.instance_reset_needed
    t.update_progress("드레드노트",530,mode="COMBAT",detected_monsters=1,has_frontier=False)
    idle(600)
    idle(625)
    assert t.instance_reset_needed and t.status()["resetReason"]=="area_clear"

def test_escape_followup_needs_visible_hazard_and_records_damage(tmp_path,monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import play_audit as pa
    monkeypatch.setattr(pa,"log_event",lambda *a,**kw:None)
    a=pa.PlayAudit(tmp_path)
    f=np.zeros((576,960,3),np.uint8)
    area=np.int32([[447,210],[530,210],[530,330],[447,330]])
    poison=SimpleNamespace(kind="poison",area=area)
    for n,patterns,result in [(1,[poison],"inside"),(4,[],"unknown"),(7,[SimpleNamespace(kind="poison",area=area+180)],"clear")]:
        a.escape(f,"Space","poison",.9,n)
        a.check_escape(f,patterns,[],[],.79,n+.55)
        a.check_escape(f,patterns,[],[],.7,n+1.2)
        assert a.summary()["lastEscape"]["position"]==result
    assert a.summary()["escapeDamage"]==3
    assert a.summary()["escapeClear"]==1
    assert a.summary()["escapeInside"]==1
    assert len(list((tmp_path/"escape_evidence").glob("*.jpg")))==3

def test_ice_volley_needs_same_title_and_living_target_before_strafe():
    import cv2,numpy as np
    from play_runtime import poe2_local_reflex_bot as bot
    f=np.zeros((576,960,3),np.uint8)
    f[29:41,386:550]=(12,14,110)
    cv2.putText(f,"Monster",(453,38),0,.35,(244,244,244),1)
    b=dict(trackId=8,kind="hp_bar",barPixels=24,x=400,y=150,w=60,h=90)
    v=bot.IceVolley()
    v.start(b,(432,206),10)
    assert v.update(f,b,10.1) and not v.locked
    assert v.update(f,b,10.24) and v.locked
    changed=f.copy()
    changed[29:41,386:550]=(12,14,110)
    cv2.putText(changed,"Other",(453,38),0,.35,(244,244,244),1)
    assert not v.matches(changed)
    assert not v.update(changed,b,10.3)
    assert not v.update(f,dict(b,trackId=9),10.4)
    assert not v.update(f,dict(b,barPixels=0),10.4)
    assert not v.update(f,None,10.4)


def test_ice_volley_releases_once_and_does_not_fabricate_shots(monkeypatch):
    from unittest.mock import Mock
    from play_runtime import poe2_local_reflex_bot as bot
    worker=Mock(return_value={"ok":True})
    monkeypatch.setattr(bot,"call_worker",worker)
    monkeypatch.setattr(bot,"log_event",Mock())
    v=bot.IceVolley()
    v.start({"trackId":7},(404,239),10)
    v.release("evade")
    v.release("stopped")
    worker.assert_called_once_with("ice_release",{})
    assert not v.active and not v.locked


def test_ice_worker_has_independent_release_and_scoped_input():
    from pathlib import Path
    text=Path("play_runtime/game_worker.ps1").read_text(encoding="utf-8-sig")
    assert "WatchIce" in text and "MOUSEEVENTF_RIGHTUP" in text
    assert "ice_start" in text and "ice_keep" in text and "ice_release" in text
    assert text.index("[AgComputerUseNative]::ReleaseIce()",text.index("function Handle-Action"))<text.index("throw 'GAME_NOT_FOREGROUND'",text.index("function Handle-Action"))

def test_boss_patch_needs_recent_matching_evidence_and_survives_restart(tmp_path):
    import numpy as np
    from play_runtime import play_audit as a
    title=np.zeros((11,352),np.uint8)
    title[:,40:60]=255
    bar=("boss",80,title,None)
    p=a.BossPolicy(tmp_path)
    for t,hp in [(10,.8),(10.3,.55)]:
        p.observe("A",bar,"charge",hp,t)
    assert not p.learn(17)
    assert p.learn(11)
    assert not p.apply("bogus","early")
    assert not p.apply(p.pending["id"],"code")
    assert p.apply(p.pending["id"],"early")
    q=a.BossPolicy(tmp_path)
    assert q.match("A",bar)=={"charge":.1}
    assert not q.match("B",bar)
    similar=title.copy()
    similar[:,54:56]=0
    assert not q.match("A",("boss",80,similar,None))
    q.observe("A",bar,"charge",.8,15)
    q.observe("A",("boss",80,similar,None),"charge",.5,15.2)
    assert not q.learn(16)
    assert not q.match("A",("rare",*bar[1:]))
    assert not q.match("A",("boss",80,np.roll(title,30,1),None))
    assert not q.pending
    q.observe("A",bar,"charge",.8,20)
    q.observe("A",bar,"charge",.79,20.2)
    assert not q.learn(21)

def test_boss_review_update_button_only_once_after_safe_resume(tmp_path):
    import json,threading,time
    from unittest.mock import Mock
    from types import SimpleNamespace
    from play_runtime.live import Live
    from overlay_ui import Poe2OverlayWindow
    live=Live.__new__(Live)
    live.root=tmp_path
    live.review_id=live.applied_id=None
    live.policy_update=threading.Event()
    prompt=Mock()
    def frame(**kwargs):
        (tmp_path/"reflex_bot_status.json").write_text(json.dumps(dict(updatedAt=time.time(),lastHpRatio=.91,**kwargs)))
        live.review_policy(prompt)
    frame(mode="COMBAT",bossReview=dict(id="1",kind="charge",drop=.2))
    prompt.assert_called_once()
    frame(mode="COMBAT",policyUpdate="1")
    assert not live.policy_update.is_set()
    frame(mode="MOVE",policyUpdate="1",detectedMonsters=0)
    session=SimpleNamespace(live=live,is_alive=lambda:True,stop_event=threading.Event())
    w=SimpleNamespace(_mcp_cmd_path=tmp_path/"empty.json",_handle_play_command=Mock(),
        play_chat=SimpleNamespace(session=session),auto_update_enabled=True,_quitting=False,
        _update_downloading=False,btn_check_update=Mock())
    session.stop_event.set()
    Poe2OverlayWindow._poll_mcp_commands(w)
    w.btn_check_update.click.assert_not_called()
    session.stop_event.clear()
    Poe2OverlayWindow._poll_mcp_commands(w)
    frame(mode="MOVE",policyUpdate="1",detectedMonsters=0)
    Poe2OverlayWindow._poll_mcp_commands(w)
    w.btn_check_update.click.assert_called_once()


def test_learned_projectile_lead_changes_only_matching_telegraph():
    import numpy as np
    from play_runtime.poe2_boss_patterns import AttackPattern,predict_attacks
    def cue(x):
        return AttackPattern("projectile",np.int32([[x-5,266],[x+5,266],[x,276]]),(x,271),5)
    def risk(kind):
        return predict_attacks([cue(363)],[cue(343)],.1,960,576,learned={kind:.1})
    assert risk("charge") is None
    assert .4<risk("projectile").eta<.5

def test_unique_death_never_changes_shared_tuning(tmp_path,monkeypatch):
    from play_runtime import poe2_local_reflex_bot as bot
    import time
    for key in ("LESSONS_FILE","TUNING_FILE","DEATH_LOG_FILE"):
        monkeypatch.setattr(bot,key,tmp_path/key)
    tuning=dict(bot.DEFAULT_TUNING)
    history=[dict(t=time.time(),surrounded=True,hp=.4)]*2
    report=bot.diagnose_and_tune_on_death(history,tuning,"",unique=True)
    assert tuning==bot.DEFAULT_TUNING and not bot.TUNING_FILE.exists()
    assert not report["tuningChanges"] and bot.DEATH_LOG_FILE.exists()

def test_gear_advice_requires_gemini_selection_and_persists(tmp_path,monkeypatch):
    from play_runtime import gear_advice as g
    from unittest.mock import Mock
    import json,queue
    monkeypatch.setattr(g,"log_event",Mock())
    gear={"gloves":{"name":"기존 장갑","item_level":22,"mod_labels":["저항"]}}
    (tmp_path/"user_state.json").write_text(json.dumps(dict(equipped_items=gear)))
    root=tmp_path/"play"
    advice=g.Advice(root,queue.Queue())
    prompt=Mock()
    advice.check(37,0,prompt)
    advice.check(37,0,prompt)
    prompt.assert_called_once()
    assert not advice.choose("fake","지금")["ok"]
    assert not advice.search("boots")["ok"]
    offer=dict(name="예시 장갑",exalted=2,mods=["화염 저항 +25%"],requirements=[],properties=[])
    monkeypatch.setattr(g,"offers",lambda *args:[offer])
    assert advice.search("gloves")["ok"]
    advice.thread.join()
    advice.check(37,0,prompt)
    assert not list((root/"gear").glob("*.json"))
    key=next(iter(advice.options))
    assert advice.choose(key,"37레벨부터 저항 비교")["ok"]
    assert not advice.choose(key,"중복")["ok"]
    assert len(g.pending(root))==1
    assert g.pending(root)[0]["offer"]==offer
    assert g.ack(root,key) and not g.pending(root)
    assert not g.ack(root,"../user_state")

def test_gemini_gear_card_from_verified_offer_only(monkeypatch):
    from play_runtime.gear_advice import offers
    from unittest.mock import Mock
    import rare_trade_search
    item=dict(verified=True,name="예시",typeLine="장갑",explicitMods=["테스트 +1",{"description":"[Test|테스트] +2"}],
              requirements=[dict(name="레벨",values=[["37",0]])])
    row=dict(item=item,listing=dict(account="private",price=dict(amount=3,currency="exalted")))
    request=Mock(side_effect=[dict(result=["mock"],id="abc"),dict(result=[row,dict(row,item=dict(item,verified=False))])])
    monkeypatch.setattr(rare_trade_search,"_default_http_request",request)
    rows=offers("gloves",37,5,0)
    assert len(rows)==1 and rows[0]["mods"]==["테스트 +1","테스트 +2"] and rows[0]["requirements"]==["레벨 37"]
    assert "private" not in str(rows)
    assert request.call_args_list[0].args[1]["query"]["filters"]["req_filters"]["filters"]["lvl"]["max"]==37

def test_focus_retry_releases_thread_link_on_failure():
    from play_runtime.controller import FocusRecovery
    from unittest.mock import Mock
    user=Mock()
    user.GetForegroundWindow.return_value=12
    user.GetWindowThreadProcessId.return_value=4
    user.SetForegroundWindow.return_value=False
    assert not FocusRecovery.restore(user,7,99)
    assert [c.args for c in user.AttachThreadInput.call_args_list]==[(7,4,True),(7,4,False)]

def test_other_window_waits_for_three_idle_minutes():
    from play_runtime.controller import FocusRecovery
    f=FocusRecovery()
    assert not f.due(100,False,1)
    assert not f.due(278,False,179)
    assert not f.due(279,False,0)
    assert f.due(459,False,180)
    assert not f.due(460,True,0)
    assert f.attempts==0
    assert not f.due(461,False,None)


def test_game_window_activation_bypasses_lock_excludes_chrome_and_activates_on_manual_start(tmp_path, monkeypatch):
    import queue
    from unittest.mock import Mock
    from play_runtime import controller as c
    import win_utils

    # 1) Chrome trade tab is strictly excluded while POEWindowClass client matches
    assert not win_utils.is_poe2_window_match("등록된 아이템 검색 - 거래 - Path of Exile 2 - Chrome", "Chrome_WidgetWin_1")
    assert not win_utils.is_poe2_window_match("Path of Exile 2 - Google Chrome", "Chrome_WidgetWin_1")
    assert win_utils.is_poe2_window_match("Path of Exile 2", "POEWindowClass")

    # 2) FocusRecovery.restore uses ShowWindowAsync (when iconic), AllowSetForegroundWindow,
    #    AttachThreadInput (both fg & target), BringWindowToTop, Alt fallback, and verifies GetForegroundWindow
    user = Mock()
    state = {"fg": 12, "iconic": True, "calls": 0}
    user.IsIconic.side_effect = lambda w: state["iconic"]
    user.ShowWindowAsync.side_effect = lambda w, cmd: state.__setitem__("iconic", False)
    user.GetForegroundWindow.side_effect = lambda: state["fg"]
    user.GetWindowThreadProcessId.side_effect = lambda w, p: 44 if getattr(w, "value", w) == 12 else 55
    def set_fg(w):
        state["calls"] += 1
        # Simulate first SetForegroundWindow blocked by lock until Alt unlock runs
        if state["calls"] >= 2:
            state["fg"] = 99
            return True
        return False
    user.SetForegroundWindow.side_effect = set_fg
    assert c.FocusRecovery.restore(user, 7, 99) is True
    user.ShowWindowAsync.assert_called_once_with(99, 9)
    user.AllowSetForegroundWindow.assert_called_with(-1)
    assert [call.args for call in user.AttachThreadInput.call_args_list] == [
        (7, 44, True), (7, 55, True), (7, 55, False), (7, 44, False)
    ]
    assert [call.args[:3] for call in user.keybd_event.call_args_list] == [(0x12, 0, 1), (0x12, 0, 3)]

    # 3) Manual start (resuming=False) activates game window right away without waiting 180s idle,
    #    while resuming=True keeps the 180s idle guard and activates immediately when idle >= 180.
    monkeypatch.setattr(c, "log_event", Mock())
    monkeypatch.setattr(c, "ROOT", tmp_path)
    monkeypatch.setattr(c, "game_target", lambda: (7, 3))
    monkeypatch.setattr(c.psutil, "pid_exists", lambda pid: True)
    monkeypatch.setattr(c.bot, "write_json_safe", lambda *a: True)
    monkeypatch.setattr(c.bot, "load_tuning", lambda: c.bot.DEFAULT_TUNING)
    monkeypatch.setattr(c.bot, "call_worker", lambda *a, **k: {"ok": True})

    manual_sess = c.Session(queue.Queue(), resuming=False)
    manual_sess.flags = [tmp_path / "stop"]
    manual_sess.worker = Mock(poll=lambda: None)
    manual_sess.spawn = Mock(side_effect=[Mock(pid=1, poll=lambda: None), Mock(pid=2, poll=lambda: None)])
    manual_sess.tools = Mock()
    manual_sess.stop_event.wait = Mock(side_effect=[False, True])
    monkeypatch.setattr(c, "read", lambda path: (
        dict(pid=2, running=True, updatedAt=time.time(), currentZone="습지", mode="MOVE")
        if path == c.bot.STATUS_FILE else dict(pid=1, running=True, captureExcluded=True, ts=time.time())
    ))
    fg_state = {"hwnd": 0}
    monkeypatch.setattr(c.bot, "foreground_game_hwnd", lambda: fg_state["hwnd"])
    monkeypatch.setattr(c.FocusRecovery, "idle_seconds", staticmethod(lambda: 0.0))
    act_calls = []
    def fake_activate(hwnd, pid):
        act_calls.append((hwnd, pid))
        fg_state["hwnd"] = hwnd
        return True
    monkeypatch.setattr(manual_sess, "_activate_game_window", fake_activate)
    assert manual_sess.cycle(7, 3) is False
    assert act_calls == [(7, 3)]

    # Resuming session with idle=10s does NOT steal focus; once idle=180s it activates on attempt 1
    resume_sess = c.Session(queue.Queue(), resuming=True)
    assert resume_sess._activate_on_start is False

    # 4) PlayChat.start_session triggers focus_fn only on manual start
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    tab = PlayChat(tmp_path)
    monkeypatch.setattr(c.Session, "start", lambda self: None)
    monkeypatch.setattr(c.Session, "is_alive", lambda self: False)
    seen = []
    tab.start_session(resuming=True, focus_fn=lambda: seen.append("resume"))
    assert seen == []
    tab.start_session(resuming=False, focus_fn=lambda: seen.append("manual"))
    assert seen == ["manual"]


def test_user_input_pause_3min_reset_auto_resume_and_immediate_resume_button(tmp_path, monkeypatch):
    import json
    import queue
    from unittest.mock import Mock
    from play_runtime import controller as c

    # 1) UserPauseTracker unit rules: bot inputs (seq unchanged) never pause; user seq pauses 180s,
    #    resets on new user input, and auto-resumes after 180s.
    tracker = c.UserPauseTracker(duration=180.0)
    st = tracker.update(100.0, foreground=True, idle_sec=0.0, worker_seq=0)
    assert st["remainingSec"] == 0.0 and st["reason"] == ""
    st = tracker.update(110.0, foreground=True, idle_sec=0.0, worker_seq=1)
    assert st["remainingSec"] == 180.0 and st["reason"] == "user_input" and st["newUserInput"]
    st = tracker.update(160.0, foreground=True, idle_sec=0.0, worker_seq=2)
    assert st["remainingSec"] == 180.0 and st["newUserInput"]
    st = tracker.update(340.0, foreground=True, idle_sec=0.0, worker_seq=2)
    assert st["remainingSec"] == 0.0 and st["resumedFromPause"] and st["justExpired"]

    # Other window non-foreground exposes remaining 180 - idle_sec
    st = tracker.update(400.0, foreground=False, idle_sec=20.0, worker_seq=2)
    assert st["remainingSec"] == 160.0 and st["reason"] == "game_not_foreground"

    # 2) Session.cycle pauses immediately on user input even while game window IS foreground,
    #    releases MoveHold/IceAttack, disables auto tools, exposes userPauseRemainingSec,
    #    and resumes immediately when resume_now.flag is set.
    monkeypatch.setattr(c, "log_event", Mock())
    monkeypatch.setattr(c, "ROOT", tmp_path)
    monkeypatch.setattr(c, "game_target", lambda: (7, 3))
    monkeypatch.setattr(c.psutil, "pid_exists", lambda pid: True)
    written_streams = []
    monkeypatch.setattr(c.bot, "write_json_safe", lambda path, payload: (written_streams.append(dict(payload)) if path == c.bot.STREAM_STATUS_FILE else None) or True)
    monkeypatch.setattr(c.bot, "load_tuning", lambda: c.bot.DEFAULT_TUNING)
    monkeypatch.setattr(c.bot, "foreground_game_hwnd", lambda: 7)
    monkeypatch.setattr(c, "read", lambda path: (
        dict(pid=2, running=True, updatedAt=time.time(), currentZone="습지", mode="MOVE")
        if path == c.bot.STATUS_FILE else dict(pid=1, running=True, captureExcluded=True, ts=time.time())
    ))

    seq_iter = iter([0, 1, 1, 1])
    worker_calls = []
    def fake_worker(action, params=None, timeout=1.0):
        worker_calls.append(action)
        if action == "status":
            cur_seq = next(seq_iter, 1)
            return {"ok": True, "userInputSeq": cur_seq}
        if action == "reset_user_input":
            return {"ok": True, "userInputSeq": 1}
        return {"ok": True}
    monkeypatch.setattr(c.bot, "call_worker", fake_worker)

    sess = c.Session(queue.Queue(), resuming=True)
    sess.flags = [tmp_path / "stop"]
    sess.worker = Mock(poll=lambda: None)
    sess.spawn = Mock(side_effect=[Mock(pid=1, poll=lambda: None), Mock(pid=2, poll=lambda: None)])
    sess.live.connected = True
    sess.tools = Mock()
    real_monotonic = time.monotonic
    monkeypatch.setattr(c.time, "monotonic", Mock(side_effect=[0.0, 10.0, 10.2, 10.4, 10.6]))
    sess.stop_event.wait = Mock(side_effect=[False, False, False, False, True])

    # Trigger resume_now.flag before 4th loop step
    orig_wait = sess.stop_event.wait
    step = {"i": 0}
    def wait_step(dt):
        step["i"] += 1
        if step["i"] == 3:
            sess.request_immediate_resume()
        return orig_wait(dt)
    sess.stop_event.wait = wait_step

    assert sess.cycle(7, 3) is False
    monkeypatch.setattr(c.time, "monotonic", real_monotonic)
    assert "move_release" in worker_calls and "ice_release" in worker_calls and "reset_user_input" in worker_calls
    # Tick 1 (seq=0): arms tools(True, True); Tick 2 (seq=1): user pause sets tools(True, False); Tick 3 (resume_now): re-arms tools(True, True)
    assert (True, True) in [call.args for call in sess.tools.call_args_list]
    assert (True, False) in [call.args for call in sess.tools.call_args_list]
    assert any(s.get("userPauseRemainingSec") == 180 and s.get("userPauseReason") == "user_input" for s in written_streams)
    assert written_streams[-1].get("userPauseRemainingSec") == 0

    # Verify reflex_tools_state.json actually restores auto_move=True, auto_attack=True on resume_now
    # AND residual userInputSeq within 1.5s grace does NOT re-trigger pause!
    monkeypatch.setattr(c.bot, "write_json_safe", lambda path, payload: (path.write_text(json.dumps(payload), encoding="utf8") or True) if path == c.bot.TOOLS_STATE_FILE else True)
    tools_path = tmp_path / "tools_state.json"
    monkeypatch.setattr(c.bot, "TOOLS_STATE_FILE", tools_path)
    stream_path = tmp_path / "stream_status.json"
    monkeypatch.setattr(c.bot, "STREAM_STATUS_FILE", stream_path)
    # seq=1 enters pause -> seq=2 right at resume_now within 1.5s grace MUST be ignored -> tools stay True
    seq_iter2 = iter([0, 1, 2])
    monkeypatch.setattr(c.bot, "call_worker", lambda action, params=None, timeout=1.0: (
        {"ok": True, "userInputSeq": next(seq_iter2, 2)} if action == "status"
        else {"ok": True, "userInputSeq": 1} if action == "reset_user_input" else {"ok": True}
    ))
    sess2 = c.Session(queue.Queue(), resuming=True)
    sess2.flags = [tmp_path / "stop2"]
    sess2.worker = Mock(poll=lambda: None)
    sess2.spawn = Mock(side_effect=[Mock(pid=1, poll=lambda: None), Mock(pid=2, poll=lambda: None)])
    sess2.live.connected = True
    monkeypatch.setattr(c.time, "monotonic", Mock(side_effect=[0.0, 10.0, 10.2, 10.5]))
    step2 = {"i": 0}
    orig_seq = Mock(side_effect=[False, False, False, True])
    def wait_step2(dt):
        step2["i"] += 1
        if step2["i"] == 3:
            sess2.request_immediate_resume()
        return orig_seq(dt)
    sess2.stop_event.wait = wait_step2
    assert sess2.cycle(7, 3) is False
    monkeypatch.setattr(c.time, "monotonic", real_monotonic)
    restored_tools = json.loads(tools_path.read_text(encoding="utf8"))
    assert restored_tools["auto_move"] is True and restored_tools["auto_attack"] is True

    # 2b) Micro mouse jitter (<75px) & brief <5s mouse moves must NOT pause; >=5.0s sustained mouse triggers 3-min pause
    from pathlib import Path
    ps_script = (Path(__file__).resolve().parent / "play_runtime" / "game_worker.ps1").read_text(encoding="utf8")
    assert "UserMouseMoveThresholdPx = 75" in ps_script
    assert "UserMouseSustainSec = 5.0" in ps_script
    assert "ShouldDetectUserInput" in ps_script and "CheckSustainedMouseStreak" in ps_script
    assert "DetectRisingUserKeyEdge" in ps_script and "IsMonitorableUserKey" in ps_script and "SnapshotUserInputState" in ps_script

    # Touching/moving mouse briefly (<5s: mouse_touch_seq advances while mouse_sustained_seq stays 0) does NOT enter pause
    brief_tracker = c.UserPauseTracker(duration=180.0)
    assert brief_tracker.update(10.0, foreground=True, idle_sec=0.0, worker_seq=0, mouse_sustained_seq=0, mouse_touch_seq=1)["remainingSec"] == 0.0
    assert brief_tracker.update(12.0, foreground=True, idle_sec=0.0, worker_seq=0, mouse_sustained_seq=0, mouse_touch_seq=2)["remainingSec"] == 0.0
    # Once sustained mouse usage >= 5.0s completes (mouse_sustained_seq advances), 3-min pause activates,
    # and subsequent touch during active pause resets the 180s timer.
    st_sus = brief_tracker.update(20.0, foreground=True, idle_sec=0.0, worker_seq=0, mouse_sustained_seq=1, mouse_touch_seq=2)
    assert st_sus["remainingSec"] == 180.0 and st_sus["reason"] == "user_input"
    st_rst = brief_tracker.update(70.0, foreground=True, idle_sec=0.0, worker_seq=0, mouse_sustained_seq=1, mouse_touch_seq=3)
    assert st_rst["remainingSec"] == 180.0 and st_rst["newUserInput"]

    # 3) UI button '▶ 즉시 재개 (남은 M분 SS초)' shows only during user pause and triggers resume_now + focus
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    ui_dir = tmp_path / "ui"
    ui_dir.mkdir()
    running(ui_dir)
    (ui_dir / "continuous_stream_status.json").write_text(
        json.dumps({"running": True, "userPauseRemainingSec": 165, "userPauseReason": "user_input", "live": {"state": "local"}}),
        encoding="utf8",
    )
    tab = PlayChat(ui_dir)
    tab.refresh()
    assert not tab.resume_wait_button.isHidden()
    assert "즉시 재개" in tab.resume_wait_button.text() and "2분 45초" in tab.resume_wait_button.text()

    focused = []
    tab.resume_wait_now(focus_fn=lambda: focused.append("focused"))
    assert focused == ["focused"]
    assert (ui_dir / "resume_now.flag").exists()
    assert tab.resume_wait_button.isHidden()

    # Clear userPauseRemainingSec -> stays hidden
    (ui_dir / "continuous_stream_status.json").write_text(
        json.dumps({"running": True, "userPauseRemainingSec": 0, "userPauseReason": "", "live": {"state": "local"}}),
        encoding="utf8",
    )
    tab.refresh()
    assert tab.resume_wait_button.isHidden()

def test_lost_target_preserves_other_monsters():
    from play_runtime.poe2_local_reflex_bot import MonsterTracker
    tracker=MonsterTracker()
    tracker._tracks=[dict(id=1),dict(id=2,hits=4)]
    tracker.discard(1)
    assert tracker._tracks==[dict(id=2,hits=4)]

def test_evidence_when_target_lost_or_escape_interrupted(tmp_path,monkeypatch):
    from play_runtime import play_audit as a
    import numpy as np
    events=[]
    monkeypatch.setattr(a,"log_event",lambda src,event,**data:events.append((event,data)))
    audit=a.PlayAudit(tmp_path)
    frame=np.zeros((576,960,3),np.uint8)
    audit.shot(frame,dict(trackId=3,aimX=300,aimY=305,kind="hp_bar",barPixels=30),"Ice_Shot",1)
    audit.observe(frame,[],1.3,(0,0))
    audit.observe(frame,[],2.9,(0,0))
    assert audit.last["evidence"]=="target_lost" and audit.last["observedMs"]==1900
    audit.escape(frame,"Space","charge",.8,3)
    audit.check_escape(frame,[],[],[],.68,3.45)
    audit.interrupt()
    assert events[-1][1]["evidence"]=="interrupted"
    assert events[-1][1]["hpDrop"]==.12

def test_escape_audit_separates_dense_side_pack_from_encirclement(tmp_path,monkeypatch):
    import numpy as np
    from play_runtime import play_audit
    monkeypatch.setattr(play_audit,"log_event",lambda *a,**k:None)
    audit=play_audit.PlayAudit(tmp_path)
    f=np.zeros((576,960,3),np.uint8)
    for group,result in [([(526,271),(555,285),(582,265),(600,295),(613,253)],"one_sided_pack"),
                         ([(440,245),(520,245),(480,330)],"inside")]:
        audit.escape(f,"Space","surrounded",.9,10)
        audit.check_escape(f,[],group,[{}],.85,11.2)
        assert audit.last_escape["evidence"]==result
    assert audit.counts["escapeInside"]==1 and audit.counts["escapeClear"]==0

def test_boss_motion_needs_repeated_damage_and_same_boss(tmp_path,monkeypatch):
    import numpy as np
    from play_runtime import boss_motion as bm
    monkeypatch.setattr(bm,"log_event",lambda *a,**k:None)
    v=np.eye(1,64,4,dtype=np.float32)[0]
    store=bm.MotionMemory(tmp_path)
    key=("zone","boss")
    store.record(key,v,100,1)
    store.record(key,v,100,1.2)
    assert not store.predict(key,v,100)
    store.record(key,v,100,4)
    assert bm.MotionMemory(tmp_path).predict(key,v,100)
    assert not store.predict(("zone","other"),v,100)
    assert not store.predict(("other","boss"),v,100)
    assert not store.predict(key,v,300)
    assert not store.predict(key,np.roll(v,1),100)

def test_boss_motion_ignores_static_images_and_checks_reacquisition():
    import numpy as np
    from play_runtime.boss_motion import descriptor, locate
    tile=np.random.default_rng(99).integers(0,255,(64,64),dtype=np.uint8)
    assert descriptor(tile,tile,tile) is None
    f=np.zeros((576,960),np.uint8)
    f[90:154,530:594]=tile
    assert locate(f,tile)==(562,122)
    f[200:264,700:764]=tile
    assert locate(f,tile) is None

def test_motion_replay_learns_without_telegraph_then_warns(tmp_path,monkeypatch):
    from play_runtime import boss_motion as bm
    import numpy as np,cv2,json
    from types import SimpleNamespace
    monkeypatch.setattr(bm,"log_event",lambda *a,**k:None)
    engine=bm.BossMotion(tmp_path)
    title=np.zeros((11,352),np.uint8)
    title[:,155:175]=255
    bar=("boss",80,title,None)
    scene=np.zeros((576,960,3),np.uint8)
    texture=np.random.default_rng(42).integers(0,255,(64,64,3),dtype=np.uint8)
    def step(now,offset,hp=.9):
        a=SimpleNamespace(boxes=[],danger=None,patterns=[],zones=SimpleNamespace(forbidden=np.zeros((576,960),np.uint8)))
        scene[208:272,578:642]=texture
        scene[208:238,578:642]=np.roll(texture[:30],offset,axis=1)
        cue=engine.observe(scene,bar,"zone",now,hp,a)
        return cue,a
    step(1,0)
    (tmp_path/"boss_location.json").write_text(json.dumps(dict(id=engine.request["id"],name="Example",x=610,y=240)))
    for t in (2,5,8):
        step(t,0)
        step(t+.15,0)
        step(t+.30,2)
        cue,a=step(t+.45,4)
        assert a.boxes and a.boxes[0]["trackId"]==-1
        if t<8:
            assert cue is None
            step(t+.60,4,.75)
    assert cue and cue.kind=="windup"
    assert cv2.pointPolygonTest(cue.area,(480,271),False)>=0
    assert len(list(tmp_path.glob("motion_*.jpg")))==2

def test_death_transition_is_not_saved_as_recap(tmp_path,monkeypatch):
    import numpy as np
    from play_runtime import poe2_checkpoint as cp
    monkeypatch.setattr(cp,"log_event",lambda *a,**k:None)
    frame=np.zeros((576,960,3),np.uint8)
    frame[390:400,450:510,2]=200
    r=cp.DeathRecap(tmp_path)
    r.before=np.full_like(frame,160)
    r.started=r.clicked=1
    monkeypatch.setattr(cp,"revive_point",lambda f,**kwargs:(480,430))
    assert not r.advance(frame,None,2)
    assert r.saved is None and r.clicked is None

def test_boss_memory_does_not_share_gemini_name_collisions(tmp_path):
    import numpy as np
    from play_runtime.boss_motion import MotionMemory
    m=MotionMemory(tmp_path)
    a=np.zeros((11,352),np.uint8)
    a[:,140:155]=255
    v=np.eye(1,64,4)[0]
    key=m.identity("zone","same",a)
    for t in (1,5):
        m.record(key,v,110,t)
    noisy=a.copy()
    noisy[0,150]=0
    m=MotionMemory(tmp_path)
    assert m.predict(m.identity("zone","same",noisy),v,110)
    assert not m.predict(m.identity("zone","same",np.roll(a,60,axis=1)),v,110)
    assert not m.predict(m.identity("zone","different",a),v,110)

def test_advice_timeout_allows_one_fresh_gemini_review(tmp_path,monkeypatch):
    import queue,json
    from unittest.mock import Mock
    from play_runtime import gear_advice as g
    (tmp_path/"user_state.json").write_text(json.dumps(dict(equipped_items={"gloves":{"name":"item"}})))
    a=g.Advice(tmp_path/"play",queue.Queue())
    prompt=Mock()
    monkeypatch.setattr(g,"log_event",Mock())
    monkeypatch.setattr(g,"offers",Mock(side_effect=TimeoutError))
    a.check(38,2,prompt)
    for n in (1,2):
        assert a.search("gloves")["ok"]
        a.thread.join()
        a.check(38,2,prompt)
        assert prompt.call_count==n
        a.next_search=0
        a.check(38,2,prompt)
        assert prompt.call_count==2

def test_boot_resistance_caps_and_lost_equipped_stats():
    from play_runtime.gear_advice import compare_resists,eligible
    assert not eligible({"requirements":[{"name":"레벨","values":[["80",0]]}]},38)
    assert eligible({"requirements":[{"name":"레벨","values":[["38",0]]}]},38)
    stats=dict(total=[80,35,67],equipped=[20,5,0],caps=[75,75,75])
    got=compare_resists(["냉기 저항 +24%","번개 저항 +20%"],stats)
    assert got["filled"]==[0,19,8] and got["lost"]==[15,0,0]
    assert got["remaining"]==[15,21,0] and got["net"]==12
    assert compare_resists(["화염 저항 +10%"],{}) is None
    assert compare_resists(["모든 원소 저항 +10%"],stats)["after"]==[70,40,77]

def test_boot_priority_and_observed_resistance(tmp_path,monkeypatch):
    from play_runtime import gear_advice as g
    from unittest.mock import Mock
    import json,queue
    (tmp_path/"user_state.json").write_text(json.dumps({"equipped_items":{"boots":{"name":"밤의 방랑자"},"gloves":{"name":"test"}}}))
    a=g.Advice(tmp_path/"play",queue.Queue())
    monkeypatch.setattr(g,"log_event",Mock())
    prompt=Mock()
    a.check(38,0,prompt)
    assert "boots" in a.gear and not a.search("gloves")["ok"]
    assert not a.record_defence(dict(boots="test",caps=[75]*3))["ok"]
    assert a.record_defence(dict(id="test",boots="밤의 방랑자",total=[53,90,48],caps=[75]*3,equipped=[0,0,0]))["missing"]==[22,0,27]
    monkeypatch.setattr(g,"offers",lambda *args:[dict(mods=["냉기 저항 +40%"]),dict(mods=["번개 저항 +26%"])])
    assert a.search("boots")["ok"]
    a.thread.join()
    a.check(38,0,prompt)
    assert [r["resistance"]["net"] for r in a.options.values()]==[26,0]

def test_defence_rejects_unrelated_panels_and_combat(tmp_path,monkeypatch):
    from play_runtime import defence_review as dr
    import numpy as np
    from types import SimpleNamespace
    from unittest.mock import Mock
    monkeypatch.setattr(dr,"detect_ui_headers",lambda f:SimpleNamespace(visible_panels={"stash","inventory"}))
    monkeypatch.setattr(dr,"close_point",lambda *p:True)
    assert dr.panel_x(np.zeros((576,960,3),np.uint8),"character") is None
    app=Mock(root=tmp_path)
    app.busy.return_value=False
    app.stop.is_set.return_value=False
    monkeypatch.setattr(dr,"read",lambda p:dict(mode="COMBAT"))
    assert dr.inspect(app) is None
    app.capture.assert_not_called()

def test_defence_request_waits_for_free_field(tmp_path,monkeypatch):
    from play_runtime import defence_review as d
    from unittest.mock import Mock
    app=Mock(root=tmp_path)
    app.stop.is_set.return_value=False
    app.busy.return_value=True
    monkeypatch.setattr(d,"inspect",Mock(side_effect=[None,("token",[])]))
    monkeypatch.setattr(d,"log_event",Mock())
    q=d.PendingReview()
    q.request()
    assert q.poll(app,1) is None
    d.inspect.assert_not_called()
    app.busy.return_value=False
    monkeypatch.setattr(d,"read",lambda _:dict(mode="MOVE",lastHpRatio=.9))
    assert q.poll(app,2) is None and q.poll(app,3) is None
    assert q.poll(app,35)==("token",[])
    assert q.poll(app,70) is None and d.inspect.call_count==2

def test_defence_character_overrides_ambiguous_left_header_only_with_stats(monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from play_runtime import defence_review as dr
    f=np.zeros((576,960,3),np.uint8)
    monkeypatch.setattr(dr,"detect_ui_headers",lambda _:SimpleNamespace(visible_panels={"stash"}))
    monkeypatch.setattr(dr,"close_point",lambda _,x,y:x==327)
    monkeypatch.setattr(dr,"passive_text",lambda _:[dict(text=v) for v in ["저항","회피","격노","플라스크"]])
    assert dr.panel_x(f,"character")== (327,51)
    monkeypatch.setattr(dr,"passive_text",lambda _:[dict(text="보관함")])
    assert dr.panel_x(f,"character") is None

def test_inspection_recovers_only_same_session_bag_hold(tmp_path):
    import json,threading,datetime
    from play_runtime.computer import GameComputer
    flag=tmp_path/"panel_hold.flag"
    flag.touch()
    stamp=datetime.datetime.fromtimestamp(flag.stat().st_mtime).astimezone().isoformat()
    app=GameComputer(tmp_path,threading.Event())
    events=[dict(pid=1,event="defence_attempt",success=False,pending=True),
            dict(pid=1,event="service_wait",phase="check_bag",panels=["inventory"]),
            dict(pid=1,event="bag_blocked",reason="보관함 또는 포털 위치를 확인할 수 없어 임의 입력을 중지했습니다.",time=stamp)]
    path=tmp_path/"session.jsonl"
    path.write_text(chr(10).join(map(json.dumps,events)))
    assert app.field_bag_hold()
    events[0]["pid"]=2
    path.write_text(chr(10).join(map(json.dumps,events)))
    assert not app.field_bag_hold()

def test_defence_ocr_separates_chaos_from_lightning():
    from play_runtime.defence_review import resistance_rows
    rows=[dict(text=f"{n}% (최대 75%)",y=y) for y,n in enumerate([26,32,75,0])]
    assert resistance_rows(rows[::-1])==([26,32,75],[75]*3)
    assert resistance_rows(rows[:3]) is None

def test_dodge_changes_on_equipment_observation_not_recommendation(tmp_path):
    from play_runtime.skill_bar import SkillBar
    from play_runtime.defence_review import dodge_profile
    import json
    config=tmp_path/"keys"
    config.write_text("[ACTION_KEYS]"+chr(10)+"use_dodge_roll=32")
    bar=SkillBar(config)
    bar.reload_keys()
    assert bar.dodge_key=="Space"
    assert not bar.dodge_ready(11,10)
    shadow=dodge_profile(["밤의 방랑자","흐트러진 신발","장화","스킬 부여: 4레벨 그림자걸음","이동 속도 10% 증가"])
    assert shadow["mode"]=="shadowstep" and shadow["interval"]==5.6
    path=tmp_path/"dodge_profile.json"
    path.write_text(json.dumps(shadow))
    bar.load_dodge(path,12)
    assert not bar.dodge_ready(15,10)
    assert bar.dodge_ready(16,10)
    normal=dodge_profile(["다른 장화","장화","이동 속도 15% 증가","화염 저항 +15%","냉기 저항 +20%"])
    assert normal["mode"]=="roll"
    path.write_text(json.dumps(normal))
    bar.load_dodge(path,20)
    assert bar.dodge_ready(21,20) and not bar.dodge_ready(20.2,20)
    assert dodge_profile(["밤의 방랑자","장화"])["mode"]=="unknown"
    assert dodge_profile(["장화","스킬 부여: 12레벨 점멸"])["mode"]=="unknown"

def test_dodge_key_follows_current_input_scheme():
    from play_runtime.skill_bar import dodge_binding
    raw="last_selected_KBM_input_mode=wasd"+chr(10)+"[ACTION_KEYS]"+chr(10)+"use_dodge_roll=32"+chr(10)+"[WASD_ACTION_KEYS]"+chr(10)+"use_dodge_roll=70"
    assert dodge_binding(raw)=="F"
    assert dodge_binding(raw.replace("=70","=27")) is None
    assert dodge_binding(raw.replace("=70","=0")) is None


def test_local_session_does_not_read_cloud_credits(tmp_path,monkeypatch):
    from play_runtime import live
    import threading,queue
    from unittest.mock import Mock
    client=live.Live(tmp_path,threading.Event(),queue.Queue())
    monkeypatch.setattr(live,"log_event",Mock())
    client.stop.set()
    client.run()
    assert client.connection_issue is None and not client.connected
