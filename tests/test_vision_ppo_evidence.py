import weakref

import numpy as np
import pytest

from play_runtime.vision_ppo_evidence import infer, snapshot
from tools.poe2_rollout import build_rollout


def frame(width=200, life=490, name=400, x=350):
    f = np.full((576, 960, 3), 45, np.uint8)
    f[life:558, 24:100] = (0, 0, 190)
    f[490:550, 869:922] = (190, 0, 0)
    f[24:30, name:name+16] = 220
    f[40:46, x:x+width] = (0, 0, 210)
    f[556::2, 448:652] = 160
    return f


def score(f, action=0, quest=None):
    return infer(snapshot(frame()), snapshot(f), action=action, quest=quest)


def test_private():
    f = frame()
    ref = weakref.ref(f)
    obs = snapshot(f)
    del f
    assert ref() is None
    with pytest.raises(AttributeError):
        obs.width = 4


def test_hits():
    assert score(frame(196), 2)["reward"] == .02
    assert score(frame(100))["reward"] == .5
    for action in (1, False, -1, 3):
        assert score(frame(180), action)["reward"] is None
    for f in (frame(), frame(197), frame(210), frame(0), frame(160, name=420),
              frame(160, x=355), frame(160)[:500], None):
        assert score(f)["reward"] is None


def test_veto():
    for region, color in [
        (np.s_[245:, :435], 0), (np.s_[60:66, 350:550], (0, 0, 210)),
        (np.s_[42:63, 730:840], (0, 170, 220)), (np.s_[556:, 448:652], 0),
        (np.s_[490:510, 24:100], 0)]:
        f = frame(170)
        f[region] = color
        assert score(f)["reward"] is None


def test_rounded_full_orb_without_enemy():
    f = frame(0, life=558)
    counts = [0, 1, 10, 16, 21, 22, 25, 26, 28, 28, 29, 29, 29, 30, 30, 31]
    for y, count in enumerate(counts + [32] * 51 + [28, 29], 478):
        left = 58 - count // 2
        f[y, left:left+count] = (0, 0, 190)
    obs = snapshot(f)
    assert obs is not None and obs.life == 65 and not obs.anchor
    assert infer(obs, snapshot(f), action=0)["reward"] is None
    edge = f.copy()
    edge[479, 54:63] = (0, 0, 190)
    assert snapshot(edge) == obs
    edge[479, 42:74] = 45
    edge[479, 42:51] = (0, 0, 190)
    assert snapshot(edge) is None
    for y, color in [(478, 0), (481, 45), (510, 45), (480, (190, 0, 0))]:
        invalid = f.copy()
        invalid[y, 42:74] = color
        assert snapshot(invalid) is None
    assert snapshot(frame(0, life=558)) is None


@pytest.mark.parametrize("counts", [(9, 10, 14, 18), (16, 10), (12, 0)])
def test_invalid_orb_edge(counts):
    f = frame(0)
    for y, count in enumerate(counts, 490 - len(counts)):
        f[y, 42:42+count] = (0, 0, 190)
    assert snapshot(f) is None


def test_life():
    for action in (0, 1, 2):
        assert score(frame(150, 510), action)["reward"] < 0
    assert score(frame(life=480))["reward"] is None
    f = frame()
    f[490:540, 869:922] = 45
    assert score(f)["reward"] is None
    f[478:490, 24:100] = (200, 0, 0)
    assert infer(snapshot(f), snapshot(frame()), action=1)["reward"] is None


def test_quest():
    q = dict(verified=True, completed=True, quest_id="q1", event_id="e-2")
    assert score(frame(), 1, q)["reward"] == 1.
    for bad in (dict(zone="new"), dict(q, verified=1), dict(q, completed=False),
                dict(q, quest_id=""), dict(q, event_id="../x")):
        assert score(frame(), 1, bad)["reward"] is None
    assert score(frame(life=510), 1, q)["reward"] < 0


def test_delayed():
    d = dict(episode_id="a", step=0, policy_id="p", obs=[0], mask=[True]*3,
             action=0, old_logprob=-.2, executed_action=0, accepted=True,
             t=0, ack_t=.5, next_t=2, next_obs=[1], terminated=True, truncated=False)
    cfg = dict(obs_dim=1, action_dim=3, policy_id="p")
    hit = score(frame(180))
    assert hit == score(frame(180), 2)
    event = dict(episode_id="a", event_id=hit["event_id"], occurred_at=1, value=hit["reward"])
    assert build_rollout([d], [event], **cfg)[0].reward == .1
    with pytest.raises(ValueError, match="duplicate"):
        build_rollout([d], [event, event], **cfg)
    with pytest.raises(ValueError, match="execution"):
        build_rollout([dict(d, accepted=False)], [event], **cfg)


def test_verified_neutral():
    from dataclasses import replace
    from play_runtime.vision_ppo_evidence import verified_neutral

    before = snapshot(frame())
    assert verified_neutral(before, snapshot(frame())) is True
    for f in (frame(199), frame(life=491), frame(name=401), frame(x=351)):
        after = snapshot(f)
        assert after is not None
        assert verified_neutral(before, after) is False
        assert verified_neutral(after, before) is False

    ambiguous = frame()
    ambiguous[60:66, 350:550] = (0, 0, 210)
    for invalid in (None, object(), snapshot(ambiguous), snapshot(frame(0)),
                    snapshot(frame(life=558)), replace(before, life=0),
                    replace(before, width=None), replace(before, signature=""),
                    replace(before, anchor=())):
        assert verified_neutral(invalid, invalid) is False
        assert verified_neutral(before, invalid) is False
        assert verified_neutral(invalid, before) is False
