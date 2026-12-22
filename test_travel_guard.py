from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

from play_runtime import farm_travel as travel, computer


def test_death_ack(monkeypatch):
    state = dict(lastHpRatio=1)
    log = Mock()
    monkeypatch.setattr(travel, "read", lambda path: state)
    monkeypatch.setattr(travel, "log_event", log)
    app = SimpleNamespace(root=Path(), stop=Event(), manual=False, passive_open=False,
                          farm_next=0, review_until=0, ready=Mock(return_value=False),
                          capture=Mock(return_value=(None, None)))
    info = dict(farmingFallback=True, farmDestination="target")
    assert travel.local_reset(app, info, 10)
    deadline = app.review_until
    assert 10.8 <= deadline <= 11.5
    assert travel.local_reset(app, info, 10.25)
    assert app.review_until == deadline
    assert log.call_count <= 1
    assert not travel.local_reset(app, info, deadline)
    assert not app.review_until and app.farm_next > deadline
    assert travel.local_reset(app, info, 20)
    state["detectedMonsters"] = 1
    assert not travel.local_reset(app, info, 20.25)
    assert not app.review_until
    state.clear()
    state["lastHpRatio"] = 1
    assert travel.local_reset(app, info, 30)
    app.ready.return_value = True
    travel.local_reset(app, info, 30.25)
    app.capture.assert_called_once()


def test_immediate_checkpoint(monkeypatch):
    bot = computer.bot
    frame = object()
    app = SimpleNamespace(stop=Event(), manual=False, review_until=0,
                          capture=lambda: ({"ok": True}, frame), ready=lambda: True)
    monkeypatch.setattr(computer, "checkpoint_map", lambda f: f is frame)
    monkeypatch.setattr(bot, "human_delay", Mock(side_effect=AssertionError))
    monkeypatch.setattr(bot, "game_window_matches", lambda shot: True)
    monkeypatch.setattr(bot, "img_to_screen_xy", lambda x,y,shot: (x,y))
    monkeypatch.setattr(bot, "smooth_click", lambda guard,x,y,native: guard("click", (x,y)))
    worker = Mock(return_value={"ok": True})
    monkeypatch.setattr(bot, "call_worker", worker)
    close = computer.GameComputer.close_checkpoint
    assert not close(app, {}, object())
    assert close(app)
    worker.assert_called_once_with("click", (612,32))


def test_checkpoint_precedes_storage(monkeypatch):
    from play_runtime import live
    from queue import Queue
    frame = object()
    app = SimpleNamespace(manual=False, storage="passive", passive_choice=True,
                          cards=[], ready=lambda: True, capture=lambda: ({}, frame),
                          close_checkpoint=Mock(return_value=True))
    session = SimpleNamespace(computer=app, root=Path(), stop=Event(), messages=Queue(),
                              order=SimpleNamespace(stage=None), local_passive=Mock())
    monkeypatch.setattr(live, "read", lambda path: {"mode": "UI_OPEN_SAFE_PAUSE"})
    monkeypatch.setattr(live, "log_event", Mock())
    monkeypatch.setattr(live.panel_mod, "checkpoint_map", lambda f: f is frame)
    live.Live.tick(session, None)
    app.close_checkpoint.assert_called_once_with({}, frame)
    session.local_passive.assert_not_called()
