"""Mandatory AI vision / local auto activity border + Esc stop guidance tests (offscreen, mocked)."""
from __future__ import annotations

import datetime
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from PySide6 import QtCore, QtGui, QtWidgets


@pytest.fixture
def dbg():
    """Import overlay module after conftest._isolate_user_appdata isolates APPDATA/STATE_FILE."""
    from play_runtime import poe2_monster_debug_overlay as mod

    return mod


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _iso_from_ts(ts: float) -> str:
    return datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc).isoformat(timespec="milliseconds")


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


def _render_widget_image(widget: QtWidgets.QWidget) -> QtGui.QImage:
    w = max(1, widget.width())
    h = max(1, widget.height())
    img = QtGui.QImage(w, h, QtGui.QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(QtCore.Qt.GlobalColor.transparent)
    widget.render(img)
    return img


def _is_cyan(color: QtGui.QColor) -> bool:
    return color.alpha() >= 180 and color.red() <= 140 and color.green() >= 180 and color.blue() >= 210


def _region_has_pixels(img: QtGui.QImage, x0: int, y0: int, x1: int, y1: int, pred) -> bool:
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(img.width(), x1)
    y1 = min(img.height(), y1)
    for y in range(y0, y1):
        for x in range(x0, x1):
            if pred(img.pixelColor(x, y)):
                return True
    return False


def _make_vision_active_files(root: Path, *, mode: str = "practice", now: float = 1000.0, pid: int = 4321) -> None:
    _write_json(
        root / "vision_session_status.json",
        {
            "session_id": "sess-1",
            "mode": mode,
            "running": True,
            "state": "running",
            "stage": "running",
            "updated_at": _iso_from_ts(now),
            "ended_at": "",
        },
    )
    _write_json(
        root / "reflex_bot_status.json",
        {"pid": pid, "running": True, "mode": "vision", "frameId": 7, "updatedAt": now},
    )
    _write_json(
        root / "continuous_stream_status.json",
        {"pid": pid, "running": True, "mode": "vision", "frameId": 7, "ts": now},
    )


def _make_local_auto_files(root: Path, *, now: float = 1000.0, bot_pid: int = 2222, stream_pid: int = 1111) -> None:
    _write_json(
        root / "reflex_bot_status.json",
        {"pid": bot_pid, "running": True, "mode": "MOVE", "updatedAt": now},
    )
    _write_json(
        root / "continuous_stream_status.json",
        {"pid": stream_pid, "running": True, "supervisorMode": "local", "ts": now},
    )


def test_resolve_active_input_session_modes_and_strict_rejections(dbg, tmp_path: Path) -> None:
    now = 2000.0
    alive = lambda pid: pid in (1111, 2222, 4321)

    # 1. AI Vision practice confirmed active
    _make_vision_active_files(tmp_path, mode="practice", now=now)
    res_practice = dbg.resolve_active_input_session(
        base_dir=tmp_path, worker_ok=True, worker_status={"ok": True, "emergencyStopped": False}, now=now, pid_exists_fn=alive
    )
    assert res_practice is not None
    assert res_practice["kind"] == "vision_practice"
    assert "컴퓨터 제어" in res_practice["label"]
    assert "Esc" in res_practice["label"]

    # 2. AI Vision regular confirmed active
    _make_vision_active_files(tmp_path, mode="regular", now=now)
    res_regular = dbg.resolve_active_input_session(
        base_dir=tmp_path, worker_ok=True, worker_status={"ok": True, "emergencyStopped": False}, now=now, pid_exists_fn=alive
    )
    assert res_regular is not None
    assert res_regular["kind"] == "vision_regular"
    assert "컴퓨터 제어" in res_regular["label"]
    assert "Esc" in res_regular["label"]

    # 3. AI Vision startup right after mark_running() before first frame writes reflex_bot_status.json
    (tmp_path / "reflex_bot_status.json").unlink()
    (tmp_path / "continuous_stream_status.json").unlink()
    res_early = dbg.resolve_active_input_session(
        base_dir=tmp_path, worker_ok=True, worker_status={"ok": True, "emergencyStopped": False}, now=now + 0.5, pid_exists_fn=alive
    )
    assert res_early is not None
    assert res_early["kind"] == "vision_regular"

    # 3b. Stale leftover reflex_bot_status.json from an old crashed run must NOT block a brand-new running session
    _write_json(
        tmp_path / "vision_session_status.json",
        {
            "session_id": "sess-new",
            "mode": "practice",
            "running": True,
            "state": "running",
            "stage": "running",
            "started_at": _iso_from_ts(now - 0.5),
            "updated_at": _iso_from_ts(now),
            "ended_at": "",
        },
    )
    _write_json(
        tmp_path / "reflex_bot_status.json",
        {"pid": 99999, "running": True, "mode": "vision", "frameId": 1, "updatedAt": now - 600.0},
    )
    res_new_after_old_crash = dbg.resolve_active_input_session(
        base_dir=tmp_path, worker_ok=True, worker_status={"ok": True, "emergencyStopped": False}, now=now, pid_exists_fn=alive
    )
    assert res_new_after_old_crash is not None
    assert res_new_after_old_crash["kind"] == "vision_practice"

    # 4. Preview must NEVER claim active input control
    _make_vision_active_files(tmp_path, mode="preview", now=now)
    assert (
        dbg.resolve_active_input_session(
            base_dir=tmp_path, worker_ok=True, worker_status={"ok": True, "emergencyStopped": False}, now=now, pid_exists_fn=alive
        )
        is None
    )

    # 5. Recording (resume_recording.json) must NEVER claim active input control
    _make_vision_active_files(tmp_path, mode="practice", now=now)
    _write_json(tmp_path / "resume_recording.json", {"active": True})
    assert (
        dbg.resolve_active_input_session(
            base_dir=tmp_path, worker_ok=True, worker_status={"ok": True, "emergencyStopped": False}, now=now, pid_exists_fn=alive
        )
        is None
    )
    (tmp_path / "resume_recording.json").unlink()

    # 6. Inactive/waiting/recovering/stopped/failed vision states must hide
    for bad_state, bad_running in (
        ("waiting", True),
        ("recovering", True),
        ("starting", True),
        ("stopped", False),
        ("failed", False),
        ("interrupted", False),
    ):
        _write_json(
            tmp_path / "vision_session_status.json",
            {
                "mode": "practice",
                "running": bad_running,
                "state": bad_state,
                "stage": "running",
                "updated_at": _iso_from_ts(now),
            },
        )
        assert (
            dbg.resolve_active_input_session(
                base_dir=tmp_path, worker_ok=True, worker_status={"ok": True}, now=now, pid_exists_fn=alive
            )
            is None
        ), f"state={bad_state} should not be active"

    # 7. Expired timestamps and dead PID must hide
    _make_vision_active_files(tmp_path, mode="practice", now=now - 30.0)
    assert (
        dbg.resolve_active_input_session(
            base_dir=tmp_path, worker_ok=True, worker_status={"ok": True}, now=now, pid_exists_fn=alive
        )
        is None
    )
    _make_vision_active_files(tmp_path, mode="practice", now=now, pid=99999)
    assert (
        dbg.resolve_active_input_session(
            base_dir=tmp_path, worker_ok=True, worker_status={"ok": True}, now=now, pid_exists_fn=alive
        )
        is None
    )

    # 8. Stop flags and worker emergencyStopped must hide
    _make_vision_active_files(tmp_path, mode="practice", now=now)
    assert (
        dbg.resolve_active_input_session(
            base_dir=tmp_path,
            worker_ok=True,
            worker_status={"ok": False, "emergencyStopped": True, "error": "EMERGENCY_STOPPED"},
            now=now,
            pid_exists_fn=alive,
        )
        is None
    )
    assert (
        dbg.resolve_active_input_session(
            base_dir=tmp_path, worker_ok=False, worker_status={"ok": False}, now=now, pid_exists_fn=alive
        )
        is None
    )
    for flag_name in ("debug_overlay_stop.flag", "reflex_stop.flag", "continuous_stream_stop.flag", "reflex_pause.flag"):
        flag_path = tmp_path / flag_name
        flag_path.write_text("STOP", encoding="utf-8")
        assert (
            dbg.resolve_active_input_session(
                base_dir=tmp_path, worker_ok=True, worker_status={"ok": True}, now=now, pid_exists_fn=alive
            )
            is None
        )
        flag_path.unlink()

    # 9. Local auto input session confirmed active when vision session is absent/stopped
    _write_json(
        tmp_path / "vision_session_status.json",
        {"mode": "practice", "running": False, "state": "stopped", "updated_at": _iso_from_ts(now - 50.0)},
    )
    _make_local_auto_files(tmp_path, now=now)
    res_local = dbg.resolve_active_input_session(
        base_dir=tmp_path, worker_ok=True, worker_status={"ok": True, "emergencyStopped": False}, now=now, pid_exists_fn=alive
    )
    assert res_local is not None
    assert res_local["kind"] == "local_auto"
    assert "컴퓨터 제어" in res_local["label"]
    assert "Esc" in res_local["label"]

    # Local auto with stopped bot hides
    _write_json(
        tmp_path / "reflex_bot_status.json",
        {"pid": 2222, "running": False, "mode": "STOPPED", "updatedAt": now},
    )
    assert (
        dbg.resolve_active_input_session(
            base_dir=tmp_path, worker_ok=True, worker_status={"ok": True}, now=now, pid_exists_fn=alive
        )
        is None
    )


def test_find_foreground_game_rect_phys_verifies_foreground_iconic_visible_and_process(dbg, monkeypatch) -> None:
    state = {
        "hwnd": 5555,
        "fg": 5555,
        "iconic": False,
        "visible": True,
        "pid": 7777,
        "proc_name": "PathOfExile_KG.exe",
        "rect": (100, 40, 1380, 760),
    }

    class FakeUser32:
        def __init__(self) -> None:
            self.FindWindowW = Mock(side_effect=lambda cls, title: state["hwnd"])
            self.GetForegroundWindow = Mock(side_effect=lambda: state["fg"])
            self.IsIconic = Mock(side_effect=lambda hwnd: 1 if state["iconic"] else 0)
            self.IsWindowVisible = Mock(side_effect=lambda hwnd: 1 if state["visible"] else 0)

        def GetWindowThreadProcessId(self, hwnd, pid_ptr):
            pid_ptr._obj.value = state["pid"]
            return 1

        def GetWindowRect(self, hwnd, rect_ptr):
            l, t, r, b = state["rect"]
            rect_ptr._obj.left = l
            rect_ptr._obj.top = t
            rect_ptr._obj.right = r
            rect_ptr._obj.bottom = b
            return 1

    fake_user32 = FakeUser32()
    fake_psutil = SimpleNamespace(Process=lambda pid: SimpleNamespace(name=lambda: state["proc_name"]))
    monkeypatch.setattr(dbg.sys, "platform", "win32")
    monkeypatch.setattr(dbg.ctypes, "windll", SimpleNamespace(user32=fake_user32), raising=False)
    monkeypatch.setitem(dbg.sys.modules, "psutil", fake_psutil)

    assert dbg.find_foreground_game_rect_phys() == (100, 40, 1280, 720)

    # Non-foreground hides
    state["fg"] = 9999
    assert dbg.find_foreground_game_rect_phys() is None
    state["fg"] = 5555

    # Minimized hides
    state["iconic"] = True
    assert dbg.find_foreground_game_rect_phys() is None
    state["iconic"] = False

    # Hidden window hides
    state["visible"] = False
    assert dbg.find_foreground_game_rect_phys() is None
    state["visible"] = True

    # Non-POE2 process hides
    state["proc_name"] = "notepad.exe"
    assert dbg.find_foreground_game_rect_phys() is None


def test_offscreen_border_visible_when_debug_off_and_debug_suppressed(dbg, qapp, tmp_path: Path) -> None:
    now = 3000.0
    vis_file = tmp_path / "debug_overlay_visible.json"
    vis_raw = json.dumps({"visible": False, "updatedAt": now - 10.0})
    vis_file.write_text(vis_raw, encoding="utf-8")
    hb_file = tmp_path / "overlay_heartbeat.json"
    boxes_file = tmp_path / "reflex_debug_boxes.json"
    _write_json(
        boxes_file,
        {
            "ts": now,
            "mode": "COMBAT",
            "boxes": [{"x": 450, "y": 260, "w": 60, "h": 80, "kind": "hp_bar", "state": "ALIVE_CONFIRMED"}],
            "activeAim": {"x": 480, "y": 300},
        },
    )
    _make_vision_active_files(tmp_path, mode="practice", now=now, pid=4321)

    fg_rect = {"rect": (80, 40, 960, 540)}
    key_down = {"state": 0}
    poller = dbg.F10TogglePoller(key_state_fn=lambda vk: key_down["state"] if vk == dbg.VK_F10 else 0)
    legend = dbg.ModeLegendWindow()
    nav_win = dbg.NavVisionDebugWindow(view_file=tmp_path / "nav.jpg")
    border = dbg.ActivityBorderOverlay()
    overlay = dbg.MonsterDebugOverlay(
        boxes_file=boxes_file,
        legend_window=legend,
        nav_window=nav_win,
        visible_file=vis_file,
        hotkey_poller=poller,
        border_overlay=border,
        base_dir=tmp_path,
        foreground_rect_fn=lambda: fg_rect["rect"],
        worker_status_fn=lambda: {"ok": True, "emergencyStopped": False},
        pid_exists_fn=lambda pid: pid == 4321,
        now_fn=lambda: now,
    )
    try:
        with patch.object(dbg, "OVERLAY_HEARTBEAT_FILE", hb_file), patch.object(
            dbg, "STOP_OVERLAY_FLAG", tmp_path / "debug_overlay_stop.flag"
        ), patch.object(dbg, "find_window_rect_phys", side_effect=lambda *a, **k: fg_rect["rect"]), patch.object(
            dbg, "is_payload_stale", return_value=False
        ), patch.object(subprocess, "Popen") as mock_popen:
            overlay.start()
            overlay._timer.stop()
            overlay._worker_timer.stop()
            overlay._on_tick()
            qapp.processEvents()

            # 0. No extra process spawned
            mock_popen.assert_not_called()

            # 1. User setting debug_overlay_visible.json stays untouched (False)
            assert overlay.debug_visible is False
            assert vis_file.read_text(encoding="utf-8") == vis_raw

            # 2. Debug overlays suppressed when debug is OFF
            assert overlay.isVisible() is False
            assert legend.isVisible() is False
            assert nav_win.isVisible() is False

            # 3. Separate mandatory activity border IS visible and fitted exactly to game rect
            assert border.isVisible() is True
            assert (border.x(), border.y(), border.width(), border.height()) == (80, 40, 960, 540)
            assert "컴퓨터 제어" in border.banner_text
            assert "Esc" in border.banner_text

            # Window flags preserve no-activation, no-input, click-through
            flags = border.windowFlags()
            assert bool(flags & QtCore.Qt.WindowType.FramelessWindowHint)
            assert bool(flags & QtCore.Qt.WindowType.WindowStaysOnTopHint)
            assert bool(flags & QtCore.Qt.WindowType.Tool)
            assert bool(flags & QtCore.Qt.WindowType.WindowTransparentForInput)
            assert border.testAttribute(QtCore.Qt.WidgetAttribute.WA_TranslucentBackground)
            assert border.testAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            assert border.testAttribute(QtCore.Qt.WidgetAttribute.WA_ShowWithoutActivating)
            assert border.focusPolicy() == QtCore.Qt.FocusPolicy.NoFocus

            # 4. Offscreen Qt render verification: cyan border on all 4 edges + top banner + transparent interior
            border_img = _render_widget_image(border)
            assert _region_has_pixels(border_img, 40, 0, 120, 8, _is_cyan), "Top edge cyan border missing"
            assert _region_has_pixels(border_img, 40, 532, 120, 540, _is_cyan), "Bottom edge cyan border missing"
            assert _region_has_pixels(border_img, 0, 200, 8, 300, _is_cyan), "Left edge cyan border missing"
            assert _region_has_pixels(border_img, 952, 200, 960, 300, _is_cyan), "Right edge cyan border missing"
            # Top-center banner pill painted (dark fill + light text)
            assert _region_has_pixels(
                border_img, 360, 4, 600, 34, lambda c: c.alpha() >= 180 and c.red() <= 40 and c.blue() >= 25
            ), "Banner pill background missing"
            assert _region_has_pixels(
                border_img, 320, 6, 640, 32, lambda c: c.alpha() >= 160 and c.red() >= 190 and c.green() >= 210 and c.blue() >= 220
            ), "Banner text pixels missing"
            # Center gameplay area remains completely transparent
            assert border_img.pixelColor(480, 270).alpha() == 0

            # Debug overlay paints nothing while debug_visible is False
            overlay.resize(960, 540)
            dbg_off_img = _render_widget_image(overlay)
            assert not _region_has_pixels(dbg_off_img, 0, 0, 960, 540, lambda c: c.alpha() > 0)

            # 5. F10 toggles debug ON: debug boxes render, legend/debug show, border stays visible
            key_down["state"] = 0x8000
            overlay._on_tick()
            qapp.processEvents()
            assert overlay.debug_visible is True
            assert overlay.isVisible() is True
            assert border.isVisible() is True
            dbg_on_img = _render_widget_image(overlay)
            # Red HP bar box painted around x=450-80=370, y=260-40=220
            assert _region_has_pixels(
                dbg_on_img, 350, 200, 460, 320, lambda c: c.alpha() >= 180 and c.red() >= 200 and c.blue() <= 90
            ), "Debug box missing when F10 toggled ON"
            # MonsterDebugOverlay no longer duplicates the outer cyan border itself
            assert not _region_has_pixels(dbg_on_img, 40, 532, 120, 540, _is_cyan)

            # 6. F10 toggles debug OFF again: debug hides, border STAYS visible!
            key_down["state"] = 0
            overlay._on_tick()
            key_down["state"] = 0x8000
            with patch.object(dbg.time, "time", return_value=now + 1.0):
                overlay._on_tick()
            qapp.processEvents()
            assert overlay.debug_visible is False
            assert overlay.isVisible() is False
            assert legend.isVisible() is False
            assert nav_win.isVisible() is False
            assert border.isVisible() is True
    finally:
        overlay._timer.stop()
        overlay._worker_timer.stop()
        nav_win.stop()
        legend.close()
        overlay.close()
        border.close()
        qapp.processEvents()


def test_border_lifecycle_local_auto_focus_preview_recording_and_esc_quit(dbg, qapp, tmp_path: Path) -> None:
    clock = {"now": 4000.0}
    vis_file = tmp_path / "debug_overlay_visible.json"
    _write_json(vis_file, {"visible": False, "updatedAt": clock["now"] - 5.0})
    hb_file = tmp_path / "overlay_heartbeat.json"
    boxes_file = tmp_path / "reflex_debug_boxes.json"
    _make_vision_active_files(tmp_path, mode="practice", now=clock["now"], pid=4321)

    fg_rect = {"rect": (10, 20, 1280, 720)}
    worker_resp = {"resp": {"ok": True, "emergencyStopped": False}}
    border = dbg.ActivityBorderOverlay()
    overlay = dbg.MonsterDebugOverlay(
        boxes_file=boxes_file,
        visible_file=vis_file,
        hotkey_poller=dbg.F10TogglePoller(key_state_fn=lambda _vk: 0),
        border_overlay=border,
        base_dir=tmp_path,
        foreground_rect_fn=lambda: fg_rect["rect"],
        worker_status_fn=lambda: worker_resp["resp"],
        pid_exists_fn=lambda pid: pid in (1111, 2222, 4321),
        now_fn=lambda: clock["now"],
    )
    try:
        with patch.object(dbg, "OVERLAY_HEARTBEAT_FILE", hb_file), patch.object(
            dbg, "STOP_OVERLAY_FLAG", tmp_path / "debug_overlay_stop.flag"
        ), patch.object(QtWidgets.QApplication, "quit") as mock_quit:
            overlay.start()
            overlay._timer.stop()
            overlay._worker_timer.stop()
            overlay._on_tick()
            assert border.isVisible() is True

            # Focus lost / minimized -> immediately hides
            fg_rect["rect"] = None
            overlay._on_tick()
            assert border.isVisible() is False

            # Focus restored at moved/resized rect -> immediately re-shows at exact new rect
            fg_rect["rect"] = (200, 120, 1024, 600)
            overlay._on_tick()
            assert border.isVisible() is True
            assert (border.x(), border.y(), border.width(), border.height()) == (200, 120, 1024, 600)

            # Session enters preview -> hides
            _make_vision_active_files(tmp_path, mode="preview", now=clock["now"], pid=4321)
            overlay._on_tick()
            assert border.isVisible() is False

            # Restore regular AI play -> shows regular label
            _make_vision_active_files(tmp_path, mode="regular", now=clock["now"], pid=4321)
            overlay._on_tick()
            assert border.isVisible() is True
            assert "AI 플레이" in border.banner_text

            # Switch to local auto play (vision stopped) -> shows local auto label & cyan border
            _write_json(
                tmp_path / "vision_session_status.json",
                {"mode": "regular", "running": False, "state": "stopped", "updated_at": _iso_from_ts(clock["now"])},
            )
            _make_local_auto_files(tmp_path, now=clock["now"], bot_pid=2222, stream_pid=1111)
            overlay._on_tick()
            assert border.isVisible() is True
            assert "로컬 자동" in border.banner_text
            assert "Esc" in border.banner_text

            # Recording starts -> hides
            _write_json(tmp_path / "resume_recording.json", {"active": True})
            overlay._on_tick()
            assert border.isVisible() is False
            (tmp_path / "resume_recording.json").unlink()
            overlay._on_tick()
            assert border.isVisible() is True

            # Transient busy HTTP_ERROR with alive worker preserves border without premature quit
            worker_resp["resp"] = {"ok": False, "error": "HTTP_ERROR"}
            with patch.object(dbg, "_worker_pid_alive", return_value=True):
                assert overlay._check_worker_alive() is False
            assert border.isVisible() is True
            worker_resp["resp"] = {"ok": True, "emergencyStopped": False}
            assert overlay._check_worker_alive() is False

            # Session expires -> hides
            clock["now"] += 30.0
            overlay._on_tick()
            assert border.isVisible() is False

            # Refresh active session + check worker alive -> re-shows
            _make_vision_active_files(tmp_path, mode="practice", now=clock["now"], pid=4321)
            assert overlay._check_worker_alive() is False
            overlay._on_tick()
            assert border.isVisible() is True

            # Esc emergency stop from worker -> quits overlay, hides border, heartbeat running=False
            worker_resp["resp"] = {"ok": False, "error": "EMERGENCY_STOPPED", "emergencyStopped": True}
            assert overlay._check_worker_alive() is True
            assert border.isVisible() is False
            hb = json.loads(hb_file.read_text(encoding="utf-8"))
            assert hb["running"] is False
            mock_quit.assert_called_once()
    finally:
        overlay._timer.stop()
        overlay._worker_timer.stop()
        overlay.close()
        border.close()
        qapp.processEvents()


def test_win32_capture_exclusion_click_through_dpi_and_noactivate_pos_preserved(dbg, qapp, tmp_path: Path, monkeypatch) -> None:
    now = 5000.0
    vis_file = tmp_path / "debug_overlay_visible.json"
    _write_json(vis_file, {"visible": False, "updatedAt": now})
    hb_file = tmp_path / "overlay_heartbeat.json"
    _make_vision_active_files(tmp_path, mode="practice", now=now, pid=4321)

    affinity_calls = []
    click_through_calls = []
    set_pos_calls = []
    affinity_state = {"allow": True}

    def fake_set_affinity(hwnd, flag):
        affinity_calls.append((int(hwnd.value if hasattr(hwnd, "value") else hwnd), int(flag)))
        return 1 if affinity_state["allow"] else 0

    fake_user32 = SimpleNamespace(SetWindowDisplayAffinity=Mock(side_effect=fake_set_affinity))
    monkeypatch.setattr(dbg.sys, "platform", "win32")
    monkeypatch.setattr(dbg.ctypes, "windll", SimpleNamespace(user32=fake_user32), raising=False)
    monkeypatch.setattr(QtWidgets.QApplication, "platformName", staticmethod(lambda: "windows"))
    monkeypatch.setattr(dbg, "_apply_win32_click_through", lambda hwnd: click_through_calls.append(int(hwnd)))
    monkeypatch.setattr(
        dbg,
        "_set_win32_window_pos_phys",
        lambda hwnd, l, t, w, h: (set_pos_calls.append((int(hwnd), l, t, w, h)), True)[1],
    )
    monkeypatch.setattr(dbg, "_get_hwnd_rect_phys", lambda hwnd: (0, 0, 1280, 720))

    border = dbg.ActivityBorderOverlay()
    overlay = dbg.MonsterDebugOverlay(
        boxes_file=tmp_path / "boxes.json",
        visible_file=vis_file,
        hotkey_poller=dbg.F10TogglePoller(key_state_fn=lambda _vk: 0),
        border_overlay=border,
        base_dir=tmp_path,
        foreground_rect_fn=lambda: (50, 30, 1440, 810),
        worker_status_fn=lambda: {"ok": True, "emergencyStopped": False},
        pid_exists_fn=lambda pid: pid == 4321,
        now_fn=lambda: now,
    )
    try:
        with patch.object(dbg, "OVERLAY_HEARTBEAT_FILE", hb_file), patch.object(
            dbg, "STOP_OVERLAY_FLAG", tmp_path / "debug_overlay_stop.flag"
        ):
            overlay.start()
            overlay._timer.stop()
            overlay._worker_timer.stop()

            # Both MonsterDebugOverlay and ActivityBorderOverlay got click-through + WDA_EXCLUDEFROMCAPTURE (0x11)
            assert len(click_through_calls) >= 2
            assert len(affinity_calls) >= 2
            assert all(flag == 0x11 for _, flag in affinity_calls)
            hb = json.loads(hb_file.read_text(encoding="utf-8"))
            assert hb["running"] is True
            assert hb["captureExcluded"] is True

            # Border positioned via Win32 SetWindowPos with exact physical game rect
            assert any((l, t, w, h) == (50, 30, 1440, 810) for _, l, t, w, h in set_pos_calls)

            # DPI 150% (1440x810 physical -> 960x540 logical) renders crisp cyan border inside logical rect
            border.resize(960, 540)
            monkeypatch.setattr(border, "devicePixelRatioF", lambda: 1.5)
            dpi_img = _render_widget_image(border)
            assert _region_has_pixels(dpi_img, 40, 0, 120, 8, _is_cyan)
            assert _region_has_pixels(dpi_img, 40, 532, 120, 540, _is_cyan)
            assert _region_has_pixels(dpi_img, 952, 200, 960, 300, _is_cyan)

            # If border capture exclusion fails, heartbeat reports captureExcluded=False and border stays hidden
            affinity_state["allow"] = False
            border._capture_excluded = False
            overlay._check_worker_alive()
            hb_fail = json.loads(hb_file.read_text(encoding="utf-8"))
            assert hb_fail["captureExcluded"] is False
            assert border.isVisible() is False
    finally:
        overlay._timer.stop()
        overlay._worker_timer.stop()
        overlay.close()
        border.close()
        qapp.processEvents()
