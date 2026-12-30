from unittest.mock import Mock

import pytest

from play_runtime import vision_session as session
from test_vision_liveness_session import _make_liveness_env

_activate = session._activate_game


def launch(tmp_path, monkeypatch, *, delay=0, denied=False, preview=False, busy=None, practice=True, lose_focus=False):
    log = tmp_path / "mock.log"
    log.touch()
    env = _make_liveness_env(
        tmp_path, monkeypatch, predictions=[{"keys": ["move_up"], "cursor": [0.5, 0.4], "confidence": 0.95}],
        log_path=log, fg_game_set=True, max_waits=delay + 3, preview=preview, practice=practice,
        down_keys_fn=lambda vk, *_: vk == busy,
    )
    monkeypatch.setattr(session, "_resolve_client_log_path", lambda **kwargs: log)
    monkeypatch.setattr(session, "_activate_game", _activate)
    windll_mock = Mock()
    windll_mock.kernel32.GetTickCount.return_value = 10000
    windll_mock.user32.GetLastInputInfo.return_value = 0
    monkeypatch.setattr(session.ctypes, "windll", windll_mock)
    monkeypatch.setattr(session.demo, "_verify", Mock())
    monkeypatch.setattr(session.demo, "_activate", Mock(side_effect=session.demo._End("focus_failed")))
    env.focus_restore.return_value = not denied and not delay
    polls = []
    predictor = session._bridge().Predictor
    order = []

    from play_runtime import vision_score_run
    orig_sr_init = vision_score_run.ScoreRun.__init__

    def load_model(folder):
        order.append(env.focus_restore.call_count)
        env.advance_clock(9.0)
        assert not env.worker_starts[0]
        return predictor.return_value

    def init_score_run(self, *a, **kw):
        load_model(a[0] if a else None)
        return orig_sr_init(self, *a, **kw)

    predictor.side_effect = load_model
    monkeypatch.setattr(vision_score_run.ScoreRun, "__init__", init_score_run)
    env.load_order = order

    def foreground(target):
        polls.append(target)
        if denied or (lose_focus and order) or len(polls) <= delay:
            assert not env.worker_starts[0]
            return None
        return target

    monkeypatch.setattr(session.demo, "_target", foreground)
    session.run(env.root, env.cancel, env.statuses.append, preview=preview, practice=practice)
    return env


@pytest.mark.parametrize("practice,delay", [(True, 0), (False, 4)])
def test_explicit_start_waits_for_confirmation(tmp_path, monkeypatch, practice, delay):
    env = launch(tmp_path, monkeypatch, practice=practice, delay=delay)
    env.focus_restore.assert_called_once()
    assert env.focus_restore.call_args.args[2].value == 777
    assert env.worker_starts[0]
    assert env.load_order == [1]


def test_focus_lost_during_load_stays_passive(tmp_path, monkeypatch):
    env = launch(tmp_path, monkeypatch, lose_focus=True)
    assert env.load_order == [1]
    env.focus_restore.assert_called_once()
    assert not env.worker_starts[0] and not env.dispatched


def test_denial_is_passive(tmp_path, monkeypatch):
    env = launch(tmp_path, monkeypatch, denied=True)
    env.focus_restore.assert_called_once()
    assert not env.worker_starts[0] and not env.dispatched


@pytest.mark.parametrize("options", [{"busy": 1}, {"busy": 87}, {"preview": True, "practice": False}])
def test_no_request(tmp_path, monkeypatch, options):
    env = launch(tmp_path, monkeypatch, denied=True, **options)
    env.focus_restore.assert_not_called()
    assert not env.worker_starts[0] and not env.dispatched


def test_recording_rejects_unrelated_window(monkeypatch):
    controller = Mock()
    controller.game_target.return_value = (777, 17904)
    monkeypatch.setattr("psutil.Process", Mock())
    user = Mock()
    user.GetForegroundWindow.return_value = 123
    with pytest.raises(session.demo._End, match="focus_failed"):
        session.demo._activate(controller, user, 1)
    controller.FocusRecovery.restore.assert_not_called()

def test_request_is_local_to_each_launch(tmp_path, monkeypatch):
    for name in ("first", "second"):
        root = tmp_path / name
        root.mkdir()
        with monkeypatch.context() as patch:
            env = launch(root, patch, denied=True)
            env.focus_restore.assert_called_once()


def test_changed_identity_cannot_restore(monkeypatch):
    controller = Mock()
    controller.game_target.return_value = (777, 17904)
    monkeypatch.setattr(session.demo, "_verify", Mock(side_effect=session.demo._End("target_changed")))
    with pytest.raises(session.demo._End, match="target_changed"):
        _activate(controller, (777, 17904, 1.0))
    controller.FocusRecovery.restore.assert_not_called()
