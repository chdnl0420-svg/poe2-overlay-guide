import json
import os
import queue
import sys
from unittest.mock import Mock

import pytest

from play_runtime import controller as c, state
from play_runtime import poe2_local_reflex_bot as bot


def isolate(tmp_path,monkeypatch):
    monkeypatch.setattr(state,"ROOT",tmp_path)
    monkeypatch.setattr(c,"ROOT",tmp_path)
    for name in ("STOP_FLAG","OVERLAY_STOP_FLAG","STREAM_STOP_FLAG","STATUS_FILE","STREAM_STATUS_FILE","TOOLS_STATE_FILE","DEBUG_BOXES_FILE"):
        monkeypatch.setattr(bot,name,tmp_path/name)
    monkeypatch.setattr(sys,"argv",["main","--managed"])


def test_managed_exception_is_not_a_stop_request(tmp_path,monkeypatch):
    isolate(tmp_path,monkeypatch)
    monkeypatch.setattr(bot,"QuestGoalTracker",Mock())
    monkeypatch.setattr(bot,"load_tuning",lambda:dict(bot.DEFAULT_TUNING))
    monkeypatch.setattr(bot,"call_worker",Mock(side_effect=ValueError("frame failed")))
    monkeypatch.setattr(bot,"write_debug_boxes",Mock())
    monkeypatch.setattr(bot,"shutdown_all_linked_tools",Mock(return_value={}))
    with pytest.raises(ValueError,match="frame failed"):
        bot.main()
    status=state.read(bot.STATUS_FILE)
    assert status["lastAction"]=="agent_exception"
    assert not status["running"] and not status["tools"]["auto_move"]
    bot.shutdown_all_linked_tools.assert_not_called()
    assert "ValueError: frame failed" in (tmp_path/"agent.jsonl").read_text(encoding="utf8")


@pytest.mark.parametrize("stop",["none","esc","flag","button"])
def test_restart_only_failed_agent(tmp_path,monkeypatch,stop):
    isolate(tmp_path,monkeypatch)
    session=c.Session(queue.Queue())
    session.worker=Mock(poll=lambda:None)
    session.spawn=Mock(side_effect=[Mock(pid=42,poll=lambda:None),Mock(pid=43,poll=lambda:None)])
    bot.write_json_safe(bot.STATUS_FILE,dict(pid=43,running=False,lastAction="agent_exception",lastError="ValueError"))
    def status(*args,**kwargs):
        if stop=="flag":
            bot.STREAM_STOP_FLAG.touch()
        if stop=="button":
            session.stop()
        return dict(ok=True,emergencyStopped=stop=="esc")
    monkeypatch.setattr(bot,"call_worker",status)
    session.stop_event.wait=Mock(side_effect=[False,True])
    assert session.cycle(7,os.getpid()) is (stop=="none")
    assert not state.read(bot.TOOLS_STATE_FILE)["auto_move"]
    if stop=="none":
        assert session.last_fault["restart"]
    else:
        assert session.last_fault is None


def test_supervisor_replaces_crashed_child_then_honors_stop(tmp_path,monkeypatch):
    isolate(tmp_path,monkeypatch)
    session=c.Session(queue.Queue())
    session.worker=Mock(poll=lambda:None)
    session.live.start=Mock()
    session.start_worker=Mock(return_value=True)
    monkeypatch.setattr(c,"game_target",lambda:(7,os.getpid()))
    monkeypatch.setattr(c,"initialize",lambda root:None)
    children=[]
    def spawn(args):
        child=Mock(pid=len(children)+41,poll=lambda:None)
        children.append(child)
        return child
    session.spawn=spawn
    observed=[]
    def status(*args,**kwargs):
        observed.append(len(children))
        if len(children)==2:
            bot.write_json_safe(bot.STATUS_FILE,dict(pid=42,running=False,lastAction="agent_exception",lastError="ValueError"))
        else:
            assert not any(flag.exists() for flag in session.flags)
            assert not state.read(bot.TOOLS_STATE_FILE)["auto_attack"]
            session.stop()
        return dict(ok=True)
    monkeypatch.setattr(bot,"call_worker",status)
    session._run_session()
    assert observed==[2,4]
    assert session.exit_reason=="stop_request" and not session.keep_resume
    assert all(p.wait.called for p in children)
    assert not state.read(bot.TOOLS_STATE_FILE)["auto_move"]


@pytest.mark.parametrize("reason",["worker_exit","module_fault","game_exit","local_error","controller_exception"])
def test_recover_until_user_cancels(tmp_path,monkeypatch,reason):
    isolate(tmp_path,monkeypatch)
    s=c.Session(queue.Queue())
    monkeypatch.setattr(s,"watch_escape",lambda:None)
    attempts=[]
    def cycle():
        attempts.append(s.live)
        assert not s.stop_event.is_set()
        if len(attempts)==1:
            s.exit_reason=reason
            s.stop_event.set()
            return
        assert s.resuming
        s.stop()
    monkeypatch.setattr(s,"_run_session",cycle)
    s.run()
    assert len(attempts)==2 and attempts[0] is not attempts[1]
    assert not s.resume_file.exists()


def test_stop_during_backoff(tmp_path,monkeypatch):
    isolate(tmp_path,monkeypatch)
    s=c.Session(queue.Queue())
    monkeypatch.setattr(s,"watch_escape",lambda:None)
    s._run_session=Mock(side_effect=s.stop_event.set)
    def cancel(seconds):
        assert seconds>0 and s.resume_file.exists()
        s.stop(reason="escape")
        return True
    monkeypatch.setattr(s.cancelled,"wait",cancel)
    s.run()
    s._run_session.assert_called_once()
    assert not s.resume_file.exists()
