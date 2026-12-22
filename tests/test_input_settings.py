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
