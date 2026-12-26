import pytest

from play_runtime.vision_atlas_rl import AtlasRLRuntime, AtlasStateFeatures, compute_atlas_reward


def proof(kind):
    return dict(event_id="first", verified=True, kind=kind)


def test_unknown_never_learns(tmp_path):
    rt = AtlasRLRuntime(tmp_path, model_hash="offline")
    state = AtlasStateFeatures(.1, 0, False, .8, .5, .2, True)
    rt.decide(state, greedy=True)
    assert rt.observe_outcome(restocked_count=1) is None
    for expected in (.2, None):
        assert rt.decide(state, greedy=True).action == "restock_waystones"
        result = rt.observe_outcome(executed_action="restock_waystones", restocked_count=1,
                                    reward_evidence=proof("waystone_restocked"))
        assert (result and result["reward"]) == expected


@pytest.mark.parametrize("execution", [None, "hold", "timer", "skip", "step_down_tier", "run_same_tier"])
def test_map(execution):
    args = dict(action="run_same_tier", executed_action=execution, map_entered_or_cleared=True,
                higher_tier_survived=True, currency_delta_exalted=float("inf"))
    for evidence in (None, proof("stash_deposited"), dict(proof("map_entered"), verified=1),
                     dict(proof("map_entered"), event_id=" ")):
        assert compute_atlas_reward(**args, reward_evidence=evidence) == 0
    assert compute_atlas_reward(**args, reward_evidence=proof("map_entered")) == (
        .25 if execution == "run_same_tier" else 0)


@pytest.mark.parametrize("count", [True, float("inf"), float("nan"), -1, 0, 1])
def test_count(count):
    args = dict(action="stash_loot", executed_action="stash_loot")
    valid = type(count) is int and count == 1
    assert compute_atlas_reward(**args, deaths_delta=count) == (-.6 if valid else 0)
    assert compute_atlas_reward(**args, stashed_count=count,
                                reward_evidence=proof("stash_deposited")) == (.15 if valid else 0)
