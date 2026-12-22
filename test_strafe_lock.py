from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from play_runtime import poe2_local_reflex_bot as bot


@pytest.fixture
def step(monkeypatch):
    worker = Mock(return_value=dict(ok=True, iceHeld=True, iceEpoch=7))
    monkeypatch.setattr(bot, "call_worker", worker)
    volley = SimpleNamespace(ice_epoch=7, next_cmd_seq=lambda: 12)
    return worker, lambda blocked=None, guard=lambda: None: bot._locked_step(
        volley, 321, 222, blocked, guard)


def test_cursor_before_step(step):
    worker, send = step
    assert send()["ok"]
    assert [c.args[0] for c in worker.call_args_list] == ["mouse_curve", "ice_step"]
    for call in worker.call_args_list:
        assert (call.args[1]["x"], call.args[1]["y"]) == (321, 222)


def test_local_rejection_only_renews_hold(step):
    worker, send = step
    reply = send("PATH_BLOCKED")
    assert not reply["ok"] and reply["lockRenewed"]
    worker.assert_called_once_with("ice_keep", dict(x=0, y=0, iceEpoch=7, cmdSeq=12))


@pytest.mark.parametrize("blocked", [None, "PATH_BLOCKED"])
@pytest.mark.parametrize("failure", [dict(ok=False), dict(ok=True, iceHeld=False),
                                     dict(ok=True, iceHeld=True, iceEpoch=8)])
def test_uncertain_worker_never_preserves(step, blocked, failure):
    worker, send = step
    worker.side_effect = [failure] if blocked else [dict(ok=True), failure]
    reply = send(blocked)
    assert not reply["ok"] and not reply.get("lockRenewed")
    assert reply["error"] and reply["stage"] == ("ice_keep" if blocked else "ice_step")


def test_stop_after_curve(step):
    worker, send = step
    guard = Mock(side_effect=[None, dict(ok=False, error="INPUT_CANCELLED")])
    assert send(guard=guard)["error"] == "INPUT_CANCELLED"
    assert worker.call_count == 1


@pytest.mark.parametrize("reason", ["LOCK_LOST", "INPUT_CANCELLED"])
def test_guard_changed_during_renewal(step, reason):
    worker, send = step
    guard = Mock(side_effect=[None, dict(ok=False, error=reason)])
    reply = send("FORBIDDEN_POINT", guard)
    assert not reply["ok"] and not reply["lockRenewed"]
    assert reply["error"] == reason
    assert worker.call_args.args[0] == "ice_keep"
