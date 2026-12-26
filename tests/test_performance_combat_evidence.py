from dataclasses import replace

import pytest

from play_runtime.vision_combat_rl import CombatRLRuntime, CombatStateFeatures, compute_combat_reward


STATE = CombatStateFeatures(2, .7, .95, 0, .9, 2)
PROOF = dict(event_id="frame-A", kind="enemy_damage", verified=True)


@pytest.mark.parametrize("executed,proof", [
    (None, PROOF), ("held", PROOF), ("kite_attack", PROOF),
    ("attack_burst", None), ("attack_burst", dict(PROOF, verified=1)),
    ("attack_burst", dict(PROOF, event_id=" ")),
    ("attack_burst", dict(PROOF, kind="verified_dodge")),
])
def test_unconfirmed_transition(executed, proof):
    for count in (0, 2):
        assert compute_combat_reward(
            action="attack_burst", prev_state=STATE,
            next_state=replace(STATE, enemy_count=count, mp_ratio=.5),
            executed_action=executed, reward_evidence=proof, xp_gained=True,
        ) == 0


def test_pending_and_replay(tmp_path):
    rt = CombatRLRuntime(tmp_path, seed=1)
    def decide():
        return rt.decide(STATE, zone_kind="combat", greedy=True).action

    assert decide() == "attack_burst"
    assert rt.observe_outcome(STATE) is None
    assert rt.snapshot()["learns"] == 0
    assert not rt.policy_path.exists()
    args = dict(executed_action="attack_burst", reward_evidence=PROOF)
    assert rt.observe_outcome(STATE, **args) is None
    decide()
    assert rt.observe_outcome(STATE, **args) is None
    args["reward_evidence"] = dict(PROOF, event_id="fresh")
    decide()
    assert rt.observe_outcome(STATE, **args)["reward"] > 0
    decide()
    assert rt.observe_outcome(STATE, **args) is None
    assert rt.snapshot()["learns"] == 1


def test_no_threat_or_death():
    def score(state, deaths=0):
        return compute_combat_reward(
            action="attack_burst", prev_state=state, next_state=STATE,
            executed_action="attack_burst", reward_evidence=PROOF, deaths_delta=deaths,
        )
    assert score(replace(STATE, enemy_count=0)) == 0
    assert score(STATE, 1) == -1


def test_held_proof_cannot_transfer_or_suppress_a_hit(tmp_path):
    rt = CombatRLRuntime(tmp_path, seed=1)
    rt.decide(STATE, zone_kind="combat", greedy=True)
    assert rt.observe_outcome(STATE, executed_action="held", reward_evidence=PROOF) is None
    action = rt.decide(STATE, zone_kind="combat", greedy=True).action
    assert rt.observe_outcome(STATE, executed_action=action, reward_evidence=PROOF) is None
    rt.decide(STATE, zone_kind="combat", greedy=True)
    hit = rt.observe_outcome(replace(STATE, hp_ratio=.7), verified_combat=False)
    assert hit["reward"] < 0
    assert rt.snapshot()["learns"] == 1
