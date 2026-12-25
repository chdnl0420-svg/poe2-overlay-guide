import pytest

from play_runtime import vision_session as session
from test_vision_sustained_session import _make_sustained_env


class Controller:
    def __init__(self, keys):
        self.keys = keys
        self.events = []

    def observe(self, frame, t, *, quest=None, terminal=False):
        self.events.append(("observe", t, frame.shape, quest, terminal))

    def choose(self, frame, t, prediction, role_by_key):
        self.events.append(("choose", t, role_by_key))
        return dict(prediction, keys=self.keys)

    def ack(self, params, result, t):
        self.events.append(("ack", t, params, result))

    def end_step(self, success):
        self.events.append(("end", success))

    def invalidate(self):
        self.events.append(("invalidate",))


def exercise(tmp_path, monkeypatch, keys, zone="Deshar", **kwargs):
    controller = Controller(keys)
    env = _make_sustained_env(
        tmp_path, monkeypatch, controller_zone=zone,
        predictions=[dict(keys=["move_up", "mouse_right"], cursor=[.5, .4], confidence=.95)],
        **kwargs,
    )
    monkeypatch.setattr(session, "PracticePPO", lambda root, predictor: controller)
    predict = session._predict

    def traced_predict(predictor, frame):
        controller.events.append(("predict",))
        return predict(predictor, frame)

    monkeypatch.setattr(session, "_predict", traced_predict)
    session.run(env.root, env.cancel, env.statuses.append, practice=True, preview=False)
    return env, controller.events


@pytest.mark.parametrize("keys", [["move_up"], ["mouse_right"], ["move_up", "mouse_right"]])
def test_field_hold_feedback(tmp_path, monkeypatch, keys):
    env, events = exercise(tmp_path, monkeypatch, keys)
    assert [e[0] for e in events[:5]] == ["observe", "predict", "choose", "ack", "end"]
    assert events[0][2:] == ((576, 960, 3), None, False)
    assert events[0][1] == events[2][1] <= events[3][1]
    assert events[4] == ("end", True)
    assert events[-1] == ("invalidate",)
    assert env.actions.sustained_calls[0]["prediction"] == dict(keys=keys, cursor=[.5, .4], confidence=.95)
    assert ("vision_hold", events[3][2]) in env.dispatched


def test_substitution_veto(tmp_path, monkeypatch):
    env, events = exercise(tmp_path, monkeypatch, ["move_down"])
    assert ("invalidate",) in events
    assert not env.actions.sustained_calls and not env.dispatched


def test_bad_echo_never_acked(tmp_path, monkeypatch):
    _, events = exercise(tmp_path, monkeypatch, ["move_up"],
                         worker_action_fn=lambda action, params, seq: {"ok": True})
    assert ("end", False) in events
    assert not any(e[0] == "ack" for e in events)


def test_hideout_excluded(tmp_path, monkeypatch):
    _, events = exercise(tmp_path, monkeypatch, ["move_up"], zone="Test Hideout")
    assert ("predict",) in events
    assert not any(e[0] in ("observe", "choose", "ack") for e in events)


def test_panel_before_prediction_blocks_input(tmp_path, monkeypatch):
    env, events = exercise(tmp_path, monkeypatch, ["move_up"],
                           panel_veto_fn=lambda frame, seq, idx: seq == 0)
    assert not env.dispatched
    assert not any(e[0] in ("observe", "choose", "ack") for e in events)


def test_channel_excluded(tmp_path, monkeypatch):
    env, events = exercise(tmp_path, monkeypatch, ["move_up"],
                           identify_fn=lambda frame, slot, seq: "Snipe")
    assert env.actions.sustained_calls[0]["prediction"]["keys"] == ["move_up", "mouse_right"]
    assert not any(e[0] in ("choose", "ack") for e in events)
    assert ("invalidate",) in events
