import json
import math
from unittest.mock import Mock

import numpy as np
import pytest

from play_runtime import vision_ppo_session as session
from tools.poe2_rollout import build_rollout


@pytest.fixture
def run(tmp_path, monkeypatch):
    evidence = Mock()
    evidence.snapshot.return_value = 1
    evidence.infer.return_value = dict(reward=-.2, event_id="private", kind="player_damage")
    monkeypatch.setattr(session, "_evidence", lambda: evidence)
    model = Mock()
    act = dict(ok=True, action=1, probabilities=[.4, .6, 0.],
               old_logprob=math.log(.6), policy_id="v1")
    model.ppo.side_effect = lambda r: act if r["op"] == "act" else dict(
        ok=True, before=.6, after=.7, policy_id="v2", policy_loss=.1, value_loss=.2)
    frame = np.zeros((576, 960, 3), np.uint8)
    pred = dict(keys=["move_up", "mouse_right"], cursor=[.4, .5], confidence=.9)
    now = [0.]
    controller = session.PracticePPO(tmp_path, model, clock=lambda: now[0])

    def step(t, seq=1, echo=None, success=True):
        now[0] = t
        controller.observe(frame, t)
        chosen = controller.choose(frame, t, pred, {"mouse_right": "primary"})
        params = dict(direction="up", attack="", owner="a"*32, seq=seq, leaseMs=350)
        if act["action"] == 0:
            params["attack"] = "right"
        now[0] += .01
        if echo != "missing":
            controller.ack(params, dict(params, ok=True) | (echo or {}), now[0])
        controller.end_step(success)
        return chosen

    def observe(t):
        now[0] = t
        controller.observe(frame, t)

    return step, observe, controller, model, pred, evidence, act, frame


def test_hold_rollout_and_duplicate(run, tmp_path):
    step, observe, _, model, pred, _, _, frame = run
    assert step(1)["keys"] == ["move_up"]
    frame[:60] = 255
    assert step(1.15, 2)["keys"] == ["move_up"]
    assert len(pred["keys"]) == 2
    observe(1.31)
    act, learn = [c.args[0] for c in model.ppo.call_args_list]
    assert act["mask"] == [True, True, False]
    rows = build_rollout(learn["decisions"], learn["rewards"], obs_dim=12,
                         action_dim=3, policy_id="v1")
    assert rows[0].truncated and rows[0].obs == rows[0].next_obs == tuple(act["obs"])
    log = (tmp_path / "ppo_experiment/session.jsonl").read_text()
    assert "private" not in log and "move_up" not in log
    assert json.loads(log)["after"] == .7
    step(2, 3)
    observe(2.31)
    assert model.ppo.call_count == 3


@pytest.mark.parametrize("case", ["seq", "attack", "owner", "late", "unknown",
                                  "stop", "veto", "zero", "renew"])
def test_no_credit(run, case):
    step, observe, controller, model, _, evidence, _, _ = run
    step(1, echo={case: 9} if case in ("seq", "attack", "owner") else {},
         success=case != "veto")
    if case == "stop":
        controller.invalidate()
    if case == "renew":
        step(1.1, 1)
    if case in ("unknown", "zero"):
        evidence.infer.return_value["reward"] = None if case == "unknown" else 0
    observe(2 if case == "late" else 1.31)
    assert model.ppo.call_count == 1


def test_noop_and_mask(run):
    step, _, _, model, pred, _, act, _ = run
    pred["keys"].append("q")
    assert step(1) is pred and not model.ppo.called
    pred["keys"].pop()
    act["action"] = 2
    assert step(2) is pred and model.ppo.call_count == 1


def test_joint_missing_ack_then_recovery(run):
    step, observe, _, model, pred, _, act, _ = run
    act.update(action=0, probabilities=[.6, .4, 0.])
    assert step(1, echo="missing") is pred
    observe(1.3)
    assert model.ppo.call_count == 1
    assert step(2, 2) is pred
    run[5].infer.return_value.update(kind="enemy_damage", reward=.2)
    observe(2.3)
    assert model.ppo.call_args.args[0]["decisions"][0]["executed_action"] == 0


def test_direction_change_and_malformed_probabilities(run):
    step, observe, _, model, pred, _, act, _ = run
    step(1)
    pred["keys"][0] = "move_down"
    assert step(1.1, 2) is pred
    observe(1.3)
    assert model.ppo.call_count == 1
    act["probabilities"][0] = float("nan")
    assert step(2, 3) is pred
    observe(2.3)
    assert model.ppo.call_count == 2



def test_quest_filter(run):
    step, _, controller, model, _, evidence, _, frame = run
    step(1)
    evidence.infer.return_value.update(kind="quest_completed", reward=1.)
    controller.clock = lambda: 1.3
    controller.observe(frame, 1.3, quest=dict(verified=True, completed=True,
                                             quest_id="q1", event_id="e1", name="private"))
    assert "name" not in evidence.infer.call_args.kwargs["quest"]
    assert model.ppo.call_args.args[0]["op"] == "learn"

@pytest.mark.parametrize("length", [2, 8])
def test_delayed(run, length):
    step, observe, _, model, pred, evidence, _, _ = run
    final = evidence.infer.return_value
    evidence.infer.return_value = dict(kind="none", reward=None, event_id="")
    evidence.verified_neutral.return_value = True
    for i in range(length):
        pred["confidence"] = .5 + i / 20
        step(1 + .3*i, i+1)
    evidence.infer.return_value = final
    observe(1 + .3*length)
    req = model.ppo.call_args.args[0]
    rows = build_rollout(req["decisions"], req["rewards"], obs_dim=12,
                         action_dim=3, policy_id="v1")
    assert [r.reward for r in rows] == [0.]*(length-1) + [-.2]
    assert rows[0].next_obs[2] == .55


@pytest.mark.parametrize("case", ["missing", "policy", "gap", "expired", "reuse", "stop",
                                  "ambiguous", "limit", "terminal", "duplicate", "renew"])
def test_discard_chain(run, case):
    step, observe, controller, model, _, evidence, act, frame = run
    final = evidence.infer.return_value
    evidence.infer.return_value = dict(kind="none", reward=None, event_id="")
    evidence.verified_neutral.return_value = 1 if case == "ambiguous" else True
    step(1)
    if case == "policy":
        act["policy_id"] = "v2"
    if case == "limit":
        for i in range(1, 8):
            step(1 + .3*i, i+1)
        observe(3.4)
    elif case == "gap":
        observe(1.3)
    elif case == "terminal":
        controller.clock = lambda: 1.3
        controller.observe(frame, 1.3, terminal=True)
    elif case == "ambiguous":
        observe(1.3)
        assert not controller.pending and not controller.steps
    elif case == "renew":
        step(1.15, 2, echo="missing")
    else:
        step(1.355 if case == "expired" else 1.3, 1 if case == "reuse" else 2,
             echo="missing" if case == "missing" else None)
        if case == "stop":
            controller.invalidate()
        if case == "duplicate":
            controller.events.add(session._id("private"))
    evidence.infer.return_value = final
    observe(3.7 if case == "limit" else 1.62)
    assert all(c.args[0]["op"] == "act" for c in model.ppo.call_args_list)


def test_early_idle_does_not_extend_lease_or_replace_decision_ack(run):
    step, observe, controller, model, _, evidence, _, _ = run
    step(1)
    expiry = controller.expires
    step(1.06, echo="missing")
    assert controller.pending and controller.expires == expiry
    step(1.15, 2)
    step(1.25, 3)
    observe(1.43)
    assert model.ppo.call_args.args[0]["op"] == "learn"
    evidence.verified_neutral.return_value = True
    final = evidence.infer.return_value
    evidence.infer.return_value = dict(kind="none", reward=None, event_id="")
    step(2, 4)
    step(2.22, 5)
    step(2.31, 6, echo="missing")
    evidence.infer.return_value = dict(final, event_id="other")
    observe(2.56)
    assert model.ppo.call_args.args[0]["op"] == "act"


@pytest.mark.parametrize("link", ["root", "folder", "file"])
def test_log_refuses_redirects(tmp_path, monkeypatch, link):
    root = tmp_path / "practice"
    controller = session.PracticePPO(root, Mock())
    path = controller.path
    target = dict(root=root, folder=path.parent, file=path)[link]
    original = type(path).resolve
    monkeypatch.setattr(type(path), "resolve", lambda p: tmp_path / "outside"
                        if p == target or target in p.parents else original(p))
    controller._log(kind="test")
    assert not path.exists()


def test_observation_skipped_during_hold(run):
    step, observe, controller, model, *_ = run
    step(1)
    observe(1.12)
    observe(1.3)
    assert model.ppo.call_count == 1
