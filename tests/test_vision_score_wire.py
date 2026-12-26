from types import SimpleNamespace

import numpy as np

from play_runtime import vision_session as session
from play_runtime.vision_score_scene import Scene, Target, Option


def test_no_action_on_wait_or_when_point_disappeared():
    calls = []
    action = Option("click",point=(720,522),label="button")
    offer = SimpleNamespace(action=action,screen="field")
    shot = {"client":(0,0,960,576)}
    def view():
        return Scene("field")
    def send(command,params):
        calls.append(command)
        return {"ok":True}
    assert not session._score_ui(offer,shot,view,send)
    assert not calls
    sequence = iter([Scene("field",(Target("button", (720,522)),)), Scene("field")])
    assert not session._score_ui(offer,shot,lambda:next(sequence),send)
    assert calls == ["mouse_curve"]


def test_ui_only_clicks_policy_target_verified_on_two_fresh_frames():
    calls = []
    choice = Option("click",point=(720,522),label="button")
    offer = SimpleNamespace(action=choice,screen="field")
    def view():
        return Scene("field",(Target("button",(720,522)),))
    def send(command,params):
        calls.append((command,params))
        return {"ok":True}
    assert session._score_ui(offer,{"client":(4,2,1920,1152)},view,send)
    assert [c[0] for c in calls] == ["mouse_curve","click"]
    assert calls[-1][1]["x"] == 1444
    assert calls[-1][1]["y"] == 1046
    assert "ctrl" not in calls[-1][1]


def test_pure_score_route_is_exclusive_and_blocks_legacy_input():
    import inspect
    program = inspect.getsource(session._play)
    gate = program.index("if score_run is not None:", program.index("perf_prev_zone_kind = pre_kind"))
    legacy = program.index("hideout_executor.pop_ready_step")
    assert gate < legacy
    assert "_play_score_frame(" in program[gate:legacy]
    assert "continue" in program[gate:legacy]
    assert "if score_run is None" in program[program.index("feedback = Feedback"):program.index("town_gate = _build_town_gate")]
