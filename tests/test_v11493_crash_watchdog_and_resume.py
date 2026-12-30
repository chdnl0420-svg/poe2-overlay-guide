import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import main as overlay_main
from play_runtime import game_frames


def test_v11493_game_frames_single_stop_and_safe_wake(monkeypatch):
    stop_calls = []

    class FakeControl:
        def stop(self):
            stop_calls.append(1)

    class FakeFrame:
        timespan = 1
        frame_buffer = np.zeros((16, 16, 4), np.uint8)

    class FakeCapture:
        def __init__(self):
            self.handlers = {}

        def event(self, fn):
            self.handlers[fn.__name__] = fn
            return fn

        def start(self):
            ctrl = FakeControl()
            self.handlers["on_frame_arrived"](FakeFrame(), ctrl)
            self.handlers["on_frame_arrived"](FakeFrame(), ctrl)

    monkeypatch.setattr(game_frames, "_capture", lambda hwnd: FakeCapture())
    monkeypatch.setattr(game_frames, "_rect", lambda hwnd: None)
    gf = game_frames.GameFrames(lambda: 77, lambda: 1, native=True)
    gf._stream(77)
    assert len(stop_calls) == 1

    dead_t = threading.Thread(target=lambda: None)
    game_frames._wake(None)
    game_frames._wake(dead_t)
    gf.close()


def test_v11493_watchdog_skips_clean_and_update_exits_and_restarts_on_crash(tmp_path):
    exe_path = tmp_path / "Poe2GuideOverlay.exe"
    exe_path.write_bytes(b"exe")
    state_dir = tmp_path / "state"
    state_dir.mkdir()
    spawned = []

    def fake_spawn(cmd, **kwargs):
        spawned.append((list(cmd), dict(kwargs)))
        return SimpleNamespace(pid=1234)

    overlay_main._write_lifecycle_marker(overlay_main._clean_exit_marker_path(state_dir, pid=100), pid=100)
    assert overlay_main._run_watchdog(
        100,
        exe_path,
        state_dir=state_dir,
        wait_fn=lambda _p: 0xC0000409,
        spawn_fn=fake_spawn,
        restart_delay_sec=0.0,
    ) is False
    assert spawned == []

    overlay_main._write_lifecycle_marker(overlay_main._update_restart_marker_path(state_dir, pid=101), pid=101)
    assert overlay_main._run_watchdog(
        101,
        exe_path,
        state_dir=state_dir,
        wait_fn=lambda _p: 1,
        spawn_fn=fake_spawn,
        restart_delay_sec=0.0,
    ) is False
    assert spawned == []

    assert overlay_main._run_watchdog(
        102,
        exe_path,
        state_dir=state_dir,
        wait_fn=lambda _p: 0,
        spawn_fn=fake_spawn,
        restart_delay_sec=0.0,
    ) is False
    assert spawned == []

    assert overlay_main._run_watchdog(
        103,
        exe_path,
        state_dir=state_dir,
        wait_fn=lambda _p: None,
        spawn_fn=fake_spawn,
        restart_delay_sec=0.0,
    ) is False
    assert spawned == []

    overlay_main._write_lifecycle_marker(overlay_main._clean_exit_marker_path(state_dir, pid=999), pid=999)
    assert overlay_main._run_watchdog(
        104,
        exe_path,
        state_dir=state_dir,
        wait_fn=lambda _p: 0xC0000409,
        spawn_fn=fake_spawn,
        restart_delay_sec=0.0,
        now_fn=lambda: 1000.0,
    ) is True
    assert len(spawned) == 1
    assert spawned[0][0] == [str(exe_path), "--crash-restarted"]
    assert overlay_main._clean_exit_marker_path(state_dir, pid=999).is_file()

    assert overlay_main._run_watchdog(
        105, exe_path, state_dir=state_dir, wait_fn=lambda _p: 1, spawn_fn=fake_spawn, restart_delay_sec=0.0, now_fn=lambda: 1010.0
    ) is True
    assert overlay_main._run_watchdog(
        106, exe_path, state_dir=state_dir, wait_fn=lambda _p: 1, spawn_fn=fake_spawn, restart_delay_sec=0.0, now_fn=lambda: 1020.0
    ) is True
    assert overlay_main._run_watchdog(
        107, exe_path, state_dir=state_dir, wait_fn=lambda _p: 1, spawn_fn=fake_spawn, restart_delay_sec=0.0, now_fn=lambda: 1030.0
    ) is False
    assert len(spawned) == 3

    assert overlay_main._run_watchdog(
        108, exe_path, state_dir=state_dir, wait_fn=lambda _p: 0, spawn_fn=fake_spawn, restart_delay_sec=0.0, now_fn=lambda: 1040.0
    ) is False
    assert overlay_main._run_watchdog(
        109, exe_path, state_dir=state_dir, wait_fn=lambda _p: 1, spawn_fn=fake_spawn, restart_delay_sec=0.0, now_fn=lambda: 1050.0
    ) is True
    assert len(spawned) == 4


def test_v11493_ensure_elevated_launcher_task_idempotent_and_registers_xml(tmp_path):
    exe_path = tmp_path / "Poe2GuideOverlay.exe"
    exe_path.write_bytes(b"exe")
    calls = []

    def runner_already(cmd, **kwargs):
        calls.append(list(cmd))
        return SimpleNamespace(returncode=0, stdout=f"Task To Run: {exe_path.resolve()}")

    assert overlay_main.ensure_elevated_launcher_task(exe_path, runner=runner_already) is True
    assert len(calls) == 1 and calls[0][1] == "/Query"

    created_xml = []

    def runner_create(cmd, **kwargs):
        calls.append(list(cmd))
        if cmd[1] == "/Query":
            return SimpleNamespace(returncode=1, stdout="")
        xml_idx = cmd.index("/XML") + 1
        created_xml.append(Path(cmd[xml_idx]).read_text(encoding="utf-16"))
        return SimpleNamespace(returncode=0, stdout="SUCCESS")

    calls.clear()
    assert overlay_main.ensure_elevated_launcher_task(exe_path, runner=runner_create) is True
    assert len(calls) == 2 and calls[1][1] == "/Create"
    assert len(created_xml) == 1
    assert "<RunLevel>HighestAvailable</RunLevel>" in created_xml[0]
    assert str(exe_path.resolve()) in created_xml[0]


def test_v11493_auto_resume_vision_play_only_on_crash_with_running_status_and_live_game(tmp_path, monkeypatch):
    from PySide6 import QtCore, QtWidgets
    from play_runtime import vision_io_core as bot
    from play_runtime.learning_page import LearningPage

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    _ = app
    root = tmp_path / "training" / "play"
    root.mkdir(parents=True)
    for attr in ("STOP_FLAG", "OVERLAY_STOP_FLAG", "STREAM_STOP_FLAG"):
        monkeypatch.setattr(bot, attr, tmp_path / f"{attr.lower()}.flag")

    page = LearningPage(lambda: False, root)
    monkeypatch.setattr(page, "_vision_allowed", lambda job: job == "vision_play")
    started = []
    monkeypatch.setattr(page, "_vision", lambda job: started.append(job))
    monkeypatch.setattr(QtCore.QTimer, "singleShot", lambda _ms, _ctx, fn: fn())

    status_path = root / "vision_session_status.json"
    status_path.write_text(json.dumps({"running": True, "ended_at": "", "last_reason_code": "capture_no_frame"}), encoding="utf-8")

    assert page.resume_vision_play_after_crash(crash_restarted=False, is_game_alive_fn=lambda: True) is False
    assert page.resume_vision_play_after_crash(crash_restarted=True, is_game_alive_fn=lambda: False) is False

    status_path.write_text(json.dumps({"running": False, "ended_at": "2026-12-30T07:00:00", "reason_code": "escape"}), encoding="utf-8")
    assert page.resume_vision_play_after_crash(crash_restarted=True, is_game_alive_fn=lambda: True) is False

    status_path.write_text(json.dumps({"running": True, "ended_at": "", "reason_code": "escape", "cancel_reason": "escape"}), encoding="utf-8")
    assert page.resume_vision_play_after_crash(crash_restarted=True, is_game_alive_fn=lambda: True) is False
    assert started == []

    status_path.write_text(json.dumps({"running": True, "ended_at": "", "last_reason_code": "capture_no_frame"}), encoding="utf-8")
    assert page.resume_vision_play_after_crash(crash_restarted=True, is_game_alive_fn=lambda: True) is True
    assert started == ["vision_play"]

    page.shutdown()
    page.deleteLater()


def test_v11493_crash_resume_aborts_on_esc_during_delay_or_model_sync(tmp_path, monkeypatch):
    import os
    import time
    from PySide6 import QtCore, QtGui, QtWidgets
    from play_runtime import demo_recording as demo
    from play_runtime import vision_io_core as bot
    from play_runtime.learning_page import LearningPage

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    root = tmp_path / "training" / "play"
    root.mkdir(parents=True)
    for attr in ("STOP_FLAG", "OVERLAY_STOP_FLAG", "STREAM_STOP_FLAG"):
        monkeypatch.setattr(bot, attr, tmp_path / f"{attr.lower()}.flag")
    status_path = root / "vision_session_status.json"
    status_path.write_text(
        json.dumps({"running": True, "ended_at": "", "last_reason_code": "capture_no_frame"}),
        encoding="utf-8",
    )

    page = LearningPage(lambda: False, root)
    monkeypatch.setattr(page, "_vision_allowed", lambda job: job == "vision_play")
    monkeypatch.setattr(demo, "physical_esc_triggered", lambda: False)
    scheduled = []
    monkeypatch.setattr(QtCore.QTimer, "singleShot", lambda _ms, _ctx, fn: scheduled.append(fn))
    started = []
    monkeypatch.setattr(page, "_start_vision_play_job", lambda **kwargs: started.append(kwargs))

    assert page.resume_vision_play_after_crash(crash_restarted=True, is_game_alive_fn=lambda: True) is True
    assert len(scheduled) == 1
    esc_ev = QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Escape, QtCore.Qt.NoModifier)
    page.eventFilter(page, esc_ev)
    scheduled.pop()()
    assert started == []

    monkeypatch.setattr(page, "_vision_model_snapshot", lambda: {"a": "1"})
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    import play_runtime.github_sync as gh_sync
    monkeypatch.setattr(gh_sync, "sync_latest_models", lambda *_a, **_k: None)
    assert page.resume_vision_play_after_crash(crash_restarted=True, is_game_alive_fn=lambda: True) is True
    kickoff = scheduled.pop()
    kickoff()
    for _ in range(50):
        if len(scheduled) >= 1:
            break
        time.sleep(0.01)
    assert len(scheduled) == 1
    monkeypatch.setattr(demo, "physical_esc_triggered", lambda: True)
    page._check_escape()
    scheduled.pop()()
    assert started == []

    monkeypatch.setattr(demo, "physical_esc_triggered", lambda: False)
    page._toggle_play()
    for _ in range(50):
        if len(scheduled) >= 1:
            break
        time.sleep(0.01)
    assert len(scheduled) == 1
    scheduled.pop()()
    assert len(started) == 1

    old_ts = time.time() - 3600.0
    os.utime(status_path, (old_ts, old_ts))
    assert page.should_auto_resume_vision_play(crash_restarted=True, is_game_alive_fn=lambda: True) is False
    now_ts = time.time()
    os.utime(status_path, (now_ts, now_ts))
    monkeypatch.delattr(bot, "STOP_FLAG")
    assert page.should_auto_resume_vision_play(crash_restarted=True, is_game_alive_fn=lambda: True) is False

    _ = app
    page.shutdown()
    page.deleteLater()


def test_v11493_failed_updater_launch_does_not_leave_lifecycle_markers(tmp_path, monkeypatch):
    import ast
    import updater

    src_path = Path(__file__).resolve().parents[1] / "overlay_ui.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    ns = {"Path": Path, "updater": updater}
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Poe2OverlayWindow":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "_on_update_download_finished":
                    mod = ast.Module(body=[item], type_ignores=[])
                    ast.fix_missing_locations(mod)
                    exec(compile(mod, str(src_path), "exec"), ns)
                    break

    markers = []
    quit_calls = []

    class FakeLabel:
        def __init__(self):
            self.text = ""

        def setText(self, val):
            self.text = val

        def setStyleSheet(self, _val):
            return None

    class FakeHarness:
        pb_update = SimpleNamespace(setValue=lambda _v: None, setVisible=lambda _v: None)
        btn_install_update = SimpleNamespace(setEnabled=lambda _v: None)
        lbl_upd_status = FakeLabel()
        lbl_dash_update_pill = FakeLabel()
        _update_auto_silent = True
        _update_expected_sha256 = "abc"
        learning_page = None
        _defer_update_for_learning = lambda self, **_k: False
        _save_window_geometry = lambda self: None
        _release_learning_update_pause = lambda self: None
        _write_lifecycle_marker = lambda self, name: markers.append(name)
        quit_app = lambda self: quit_calls.append(1)

    FakeHarness._on_update_download_finished = ns["_on_update_download_finished"]
    zip_path = tmp_path / "payload.zip"
    zip_path.write_bytes(b"zip")
    monkeypatch.setattr(updater, "get_app_base_dir", lambda: tmp_path)

    def fail_launch(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(updater, "launch_payload_updater_and_exit", fail_launch)
    h = FakeHarness()
    h._on_update_download_finished(str(zip_path), "")
    assert markers == []
    assert quit_calls == []
    assert "boom" in h.lbl_upd_status.text

    monkeypatch.setattr(updater, "launch_payload_updater_and_exit", lambda *_a, **_k: None)
    h._on_update_download_finished(str(zip_path), "")
    assert markers == ["update_restart.marker", "clean_exit.marker"]
    assert quit_calls == [1]


def test_v11500_game_frames_is_game_process_alive_handles_nt_and_non_nt(monkeypatch):
    import psutil
    from play_runtime import game_frames

    monkeypatch.setattr(game_frames, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(
        psutil,
        "process_iter",
        lambda _attrs: [SimpleNamespace(info={"name": "notepad.exe"}), SimpleNamespace(info={"name": "PathOfExile_KG.exe"})],
    )
    assert game_frames.is_game_process_alive() is True

    monkeypatch.setattr(
        psutil,
        "process_iter",
        lambda _attrs: [SimpleNamespace(info={"name": "notepad.exe"})],
    )
    assert game_frames.is_game_process_alive() is False

    monkeypatch.setattr(game_frames, "os", SimpleNamespace(name="posix"))
    assert game_frames.is_game_process_alive() is False
