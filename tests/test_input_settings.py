from unittest.mock import Mock

import pytest

from play_runtime import input_settings as settings
from play_runtime.skill_bar import movement_bindings


@pytest.mark.parametrize("mode,selected,expected", [
    ("wasd", "wasd", "wasd"), ("mouse", "mouse", "mouse"),
    ("mouse", "wasd", None), ("controller", "mouse", None),
    ("keyboard", "keyboard", "mouse"), ("mouse", "kbm", "mouse"),
    ("kbm", "click_to_move", "mouse"), ("keyboard", "wasd", None),
])
def test_actual_mode(mode, selected, expected):
    text = f"[GENERAL]\nuser_input_mode={mode}\nlast_selected_KBM_input_mode={selected}"
    assert settings.mode_of(text) == expected
    text += "\n[WASD_ACTION_KEYS]\nmove_up=87\nmove_left=65\nmove_down=83\nmove_right=68"
    assert movement_bindings(text)[0] == (expected or "unsupported")


@pytest.mark.parametrize("flag", ["bossPattern", "bossFight", "deathFrame", "detectedMonsters"])
def test_no_hold_on_danger(flag):
    app = Mock()
    app.busy.return_value = False
    app.passive_open = app.death_portal_wait = False
    settings.change(app, {"mode": "MOVE", "updatedAt": settings.time.time(), flag: True})
    app.control.assert_not_called()


def test_busy():
    app = Mock()
    app.busy.return_value = True
    settings.change(app, {"mode": "MOVE"})
    app.control.assert_not_called()


def test_danger_on_reread(monkeypatch, tmp_path):
    app = Mock(root=tmp_path, passive_open=False, death_portal_wait=False)
    app.busy.return_value = False
    agent = dict(mode="MOVE", updatedAt=settings.time.time())
    monkeypatch.setattr(settings, "read", lambda path: dict(agent, bossFight=True))
    settings.change(app, agent)
    app.control.assert_not_called()


def test_exact_and_unique():
    line = dict(text="입력 설정", x=10, y=10, w=40, h=12)
    assert settings.match([line], settings.TAB) == (30, 16)
    assert settings.match([dict(line, text="입력 방식")], settings.TAB) is None
    assert settings.match([dict(line, text="저장 후 종료")], settings.SAVE) is None
    with pytest.raises(settings.Blocked):
        settings.match([line, line], settings.TAB)


@pytest.mark.parametrize("case", ["saved", "unsaved", "stale", "danger", "nonfield", "window", "stop"])
def test_field_switch(monkeypatch, tmp_path, case):
    app = Mock()
    app.root = tmp_path
    app.busy.return_value = app.stop.wait.return_value = False
    app.stop.is_set.return_value = case == "stop"
    app.manual = False
    app.ready.return_value = True
    app.safe_field.return_value = case != "nonfield"
    app.capture.return_value = ({"gameHwnd": 42}, object())
    bot = Mock()
    bot.game_window_matches.return_value = case != "window"
    bot.call_worker.return_value = {"ok": True}
    monkeypatch.setattr("play_runtime.poe2_local_reflex_bot", bot, raising=False)
    agent = {"mode": "MOVE", "updatedAt": settings.time.time()}
    status = dict(agent, detectedMonsters=case == "danger")
    if case == "stale":
        status["updatedAt"] -= 5
    monkeypatch.setattr(settings, "read", lambda path: status)
    app.passive_open = app.death_portal_wait = False
    def control(action):
        app.manual = action == "hold"
        return {"state": "held" if app.manual else "resuming"}
    app.control.side_effect = control
    actions = []
    saved = case == "saved"
    monkeypatch.setattr(settings, "click", lambda app, labels, name: actions.append(labels))
    monkeypatch.setattr(settings, "current", lambda: "mouse" if saved and settings.SAVE in actions else "wasd")
    settings.change(app, {} if saved else agent)
    if case not in ("saved", "unsaved"):
        bot.call_worker.assert_not_called()
        assert not actions
        return
    bot.call_worker.assert_called_once_with("game_panel", {"panel": "options"})
    assert actions == [settings.TAB, settings.SWITCH, settings.SAVE] + ([None] if saved else [])
    assert [c.args[0] for c in app.control.call_args_list] == ["hold"] + (["resume"] if saved else [])


def test_no_switch_fallback():
    import numpy as np
    assert not settings.layout(np.zeros((576, 960, 3), np.uint8))
    assert settings.target(settings.SWITCH) is None
    assert settings.target(settings.TAB) == (250, 72)
    assert settings.target(settings.SAVE) == (76, 433)
    assert settings.target(None) == (272, 433)
    button = dict(text="전환", x=210, y=20, w=30, h=12)
    assert settings.switch_point([button]) is None
    label = dict(button, text="키보드 입력 방식", x=10, w=95)
    assert settings.switch_point([label, button]) == (225, 26)
    assert settings.switch_point([dict(label, y=60), button]) is None


def test_existing_options_preserves_manual_hold(monkeypatch, tmp_path):
    app = Mock(root=tmp_path, manual=True, storage=None, inventory_opened=False,
               passive_open=False, death_portal_wait=False, until=0, review_until=0,
               checkpoint_until=0)
    app.stop.is_set.return_value = app.stop.wait.return_value = False
    flag = tmp_path / "panel_hold.flag"
    flag.touch()
    agent = dict(mode="UI_OPEN_SAFE_PAUSE", updatedAt=settings.time.time())
    monkeypatch.setattr(settings, "read", lambda path: agent)
    bot = Mock()
    monkeypatch.setattr("play_runtime.poe2_local_reflex_bot", bot, raising=False)
    captures = []
    def capture(app, opened):
        captures.append(opened)
        return {"gameHwnd": 42}, object()
    monkeypatch.setattr(settings, "capture", capture)
    actions = []
    monkeypatch.setattr(settings, "click", lambda app, labels, name: actions.append(labels))
    monkeypatch.setattr(settings, "current", lambda: "mouse" if settings.SAVE in actions else "wasd")
    settings.change(app, agent)
    assert captures == [True, False]
    assert actions == [settings.TAB, settings.SWITCH, settings.SAVE, None]
    bot.call_worker.assert_not_called()
    app.control.assert_not_called()
    assert flag.exists()


@pytest.mark.parametrize("label,value,mode,opens", [
    ("입력 방식", "WASD", "wasd", True),
    ("조준 모드", "WASD", "wasd", False),
    ("입력 방식", "WASD 사용", "wasd", False),
    ("입력 방식", "WASD", "mouse", False),
])
def test_dropdown(monkeypatch, label, value, mode, opens):
    import numpy as np
    frame = np.zeros((576, 960, 3), np.uint8)
    frame[120:124, 299:303] = 90
    engine = Mock()
    def recognize(crop, upscale):
        return [dict(x=3, y=4, w=20, h=6, text=label if crop.shape[1] > 40 else value)]
    engine.recognize_bgr.side_effect = recognize
    monkeypatch.setattr(settings, "current", lambda: mode)
    monkeypatch.setattr(settings, "layout", lambda frame: True)
    assert bool(settings.dropdown(engine, frame)) == opens


@pytest.mark.parametrize("case", ["observed", "wrong_y", "wrong_value", "wrong_context",
                                  "no_arrow", "no_layout", "mouse", "outside"])
def test_korean_dropdown_context(monkeypatch, case):
    import numpy as np
    frame = np.zeros((576, 960, 3), np.uint8)
    if case != "no_arrow":
        frame[122, 301] = 90
    monkeypatch.setattr(settings, "layout", lambda frame: case != "no_layout")
    monkeypatch.setattr(settings, "current", lambda: "mouse" if case == "mouse" else "wasd")
    def recognize(crop, upscale):
        if crop.shape[:2] == (75, 278) and upscale == 3:
            return [dict(x=5, y=35 if case == "wrong_y" else 66, w=48, h=9,
                         text="조준 감도" if case == "wrong_context" else "조준 모드")]
        if crop.shape[:2] == (17, 37):
            return [dict(x=-1 if case == "outside" else 2, y=3, w=30, h=10,
                         text="WASQ" if case == "wrong_value" else "WASO")]
        return [dict(x=2, y=3, w=40, h=10, text="일력탕44")]
    engine = Mock()
    engine.recognize_bgr.side_effect = recognize
    assert settings.dropdown(engine, frame) == (settings.ARROW if case == "observed" else None)


def test_saved_input_panel(monkeypatch):
    import os
    from pathlib import Path
    import numpy as np
    for key, suffix in (("APPDATA", "Poe2Guide/play"), ("TEMP", "")):
        if os.getenv(key):
            path = Path(os.environ[key]) / suffix / "input_settings_failed.png"
            if path.is_file():
                break
    else:
        pytest.skip("No local input panel capture")
    frame = settings.cv2.imdecode(np.fromfile(path, dtype=np.uint8), settings.cv2.IMREAD_COLOR)
    monkeypatch.setattr(settings, "current", lambda: "wasd")
    assert settings.layout(frame)
    assert settings.locate(frame, settings.SWITCH) == settings.ARROW


@pytest.mark.parametrize("text,y,found", [
    ("마우스와 키보드", 7, True), ("Mouse & Keyboard", 30, True),
    ("마우스", -1, False), ("마우스", 100, False), ("마우스 감도", 4, False),
])
def test_menu_region(text, y, found):
    import numpy as np
    engine = Mock()
    engine.recognize_bgr.return_value = [dict(text=text, x=10, y=y, w=60, h=8)]
    frame = np.zeros((576, 960, 3), np.uint8)
    assert bool(settings.crop_point(engine, frame, settings.MENU, settings.MOUSE)) == found
    assert engine.recognize_bgr.call_args_list[0].args[0].shape == (80, 134, 3)


def test_saved_mouse_config(tmp_path, monkeypatch):
    config = tmp_path / "settings.ini"
    monkeypatch.setattr(settings, "CONFIG", config)
    config.write_text("[GENERAL]\nuser_input_mode=mouse\nlast_selected_KBM_input_mode=keyboard\n")
    assert settings.current() == "mouse"
