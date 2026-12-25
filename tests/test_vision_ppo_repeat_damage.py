from unittest.mock import Mock

import pytest

from play_runtime.vision_ppo_session import PracticePPO
from test_vision_ppo_evidence import frame


@pytest.fixture
def practice(tmp_path):
    now = 0.
    rewards = []

    def predict(request):
        if request["op"] == "act":
            return dict(ok=True, action=0, probabilities=[1., 0., 0.],
                        old_logprob=0., policy_id="p")
        rewards.extend(request["rewards"])
        return dict(ok=True, before=.5, after=.5, policy_loss=0., value_loss=0., policy_id="p")

    session = PracticePPO(tmp_path, Mock(ppo=predict), clock=lambda: now)

    def hit(t, *, first=65, case="", name=400, seq=None, outcome=None):
        nonlocal now
        now = float(t)
        before = frame(life=547-first, name=name)
        session.observe(before, now)
        session.choose(before, now, dict(keys=["move_up", "mouse_right"],
                       cursor=[.5, .5], confidence=.9), {"mouse_right": "primary"})
        pre = before if case == "reuse" else frame(life=482, name=name)
        if case == "masked":
            pre[556:] = 0
        if case != "missing":
            now += 0 if case == "same_time" else .02
            session.pre_dispatch(pre, now)
        now += .01
        params = dict(direction="up", attack="right", owner="a", seq=seq or t, leaseMs=350)
        session.ack(params, dict(params, ok=True), now)
        session.end_step(True)
        if case == "interrupt":
            session.invalidate()
        now += .28
        quest = None
        if case == "quest":
            quest = dict(verified=True, completed=True, quest_id="q", event_id="e")
        if outcome is None:
            outcome = frame(width=170 if case == "enemy" else 200, name=name,
                            life=482 if case in ("enemy", "quest") else 489)
        session.observe(outcome, now, quest=quest)
        return outcome

    return hit, rewards, session


@pytest.mark.parametrize("name", [400, 420])
def test_confirmed_second_loss(practice, name):
    hit, rewards, session = practice
    hit(1)
    hit(2, name=name)
    assert [r["value"] for r in rewards] == [-7/69, -7/69]
    assert len({r["event_id"] for r in rewards}) == 2
    assert session.counts["learn"] == 2


@pytest.mark.parametrize("case", ["missing", "masked", "reuse", "same_time", "interrupt",
                                  "old_seq", "no_recovery", "old_outcome"])
def test_unproven_repeat(practice, case):
    hit, rewards, _ = practice
    old = hit(1)
    hit(2, case=case, first=58 if case == "no_recovery" else 65,
        seq=1 if case == "old_seq" else 2, outcome=old if case == "old_outcome" else None)
    assert len(rewards) == 1


@pytest.mark.parametrize("case", ["enemy", "quest"])
def test_positive_stays_unique(practice, case):
    hit, rewards, session = practice
    hit(1, case=case)
    hit(2, case=case)
    assert len(rewards) == 1 and rewards[0]["value"] > 0
    assert session.drops["duplicate"] == 1


def test_unverified_loss_cannot_override_duplicate(practice, monkeypatch):
    from play_runtime import vision_ppo_evidence as hud

    hit, rewards, session = practice
    hit(1)
    event = hud.infer(hud.snapshot(frame(life=482)), hud.snapshot(frame(life=489)), action=0)
    monkeypatch.setattr(hud, "infer", lambda *args, **kwargs: event)
    hit(2, outcome=frame(life=482))
    assert len(rewards) == 1
    assert session.drops["duplicate"] == 1
