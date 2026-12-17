import json
import time
from PySide6 import QtWidgets

from gemini_play import PlayChat, snapshot


def save(root, name, **data):
    (root / (name+'.json')).write_text(json.dumps(data), encoding='utf-8')


def running(root):
    save(root, 'reflex_bot_status', running=True, mode='MOVE', currentZone='습지', moves=17, attacks=4)
    save(root, 'continuous_stream_status', running=True, live=dict(state='streaming', lastFrameAt=time.time()*1000))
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


def test_read_existing_key_without_copying_it(tmp_path, monkeypatch):
    from play_runtime import state
    monkeypatch.setattr(state, "STATE_FILE", tmp_path / "user_state.json")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(state.Path, "home", lambda: tmp_path)
    fallback = tmp_path / ".gemini/antigravity/computer-use"
    fallback.mkdir(parents=True)
    save(fallback, "settings", geminiApiKey="local-test")
    assert state.api_key() == "local-test"
    save(tmp_path, "user_state", dubbing_api_key="guide-test")
    assert state.api_key() == "guide-test"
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


def test_live_hunts_without_asking_but_keeps_passive_choices(tmp_path, monkeypatch):
    import queue
    import threading
    from unittest.mock import Mock
    from play_runtime import live

    (tmp_path / "poe2_play_lessons.txt").write_text("", encoding="utf-8")
    monkeypatch.setattr(live, "api_key", lambda: "test")
    client = live.Live(tmp_path, threading.Event(), queue.Queue())
    socket = Mock()
    monkeypatch.setattr(live.websocket, "create_connection", lambda *a, **k: socket)
    calls = [
        {"id": "1", "name": "combat_mode", "args": {"mode": "hunt"}},
        {"id": "2", "name": "ask_user", "args": {"topic": "hunt", "question": "사냥할까요?"}},
        {"id": "3", "name": "ask_user", "args": {"topic": "passive", "question": "패시브 선택", "options": ["A", "B"]}},
    ]
    socket.recv.side_effect = [json.dumps(m) for m in (
        {"setupComplete": {}}, {"toolCall": {"functionCalls": calls}}, {"goAway": {}})]
    client.session()
    assert client.decisions.pending[1:] == ("패시브 선택", ["A", "B"])
    assert client.events.qsize() == 1
    assert not any(t["name"] == "combat_mode" for t in live.TOOLS)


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
