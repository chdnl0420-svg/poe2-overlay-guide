import pytest

from play_runtime.vision_build_rl import BuildRLRuntime, BuildStateFeatures, compute_build_reward
from play_runtime.vision_trade_rl import TradeRLRuntime, TradeStateFeatures, compute_trade_reward


@pytest.mark.parametrize("trade", [True, False])
def test_verified_once(tmp_path, trade):
    runtime = (TradeRLRuntime if trade else BuildRLRuntime)(tmp_path)
    state = (TradeStateFeatures(True, .8, .4, .6, .7, .4, True) if trade
             else BuildStateFeatures(True, .6, .4, .2, .5, .5, .8))
    action = runtime.decide(state, greedy=True).action
    proof = dict(event_id="one", verified=True,
                 kind="craft_completed" if trade else "passive_allocated")
    delta = {"net_profit": 2} if trade else {"survival_delta": .3}
    if trade:
        proof.update(delta)
        delta = {}
    assert runtime.observe_outcome() is None
    for bad in (dict(verified=1), dict(kind="unknown"), dict(event_id=" "), {}):
        runtime.decide(state, greedy=True)
        assert runtime.observe_outcome(executed_action=action if bad else "unknown",
                                       reward_evidence=proof | bad, **delta) is None
        assert runtime.observe_outcome(executed_action=action, reward_evidence=proof, **delta) is None
    assert not runtime.policy_path.exists()
    for first in (True, False):
        runtime.decide(state, greedy=True)
        result = runtime.observe_outcome(executed_action=action, reward_evidence=proof, **delta)
        assert (result is not None) == first
    assert runtime.snapshot()["learns"] == 1


@pytest.mark.parametrize("action", ["hold_currency", "skip_trade", "unknown",
                                    "search_trade_upgrade", "list_on_angie_market"])
def test_only_completed_transaction(action):
    proof = dict(event_id="sale", verified=True, kind="trade_completed")
    args = dict(action=action, executed_action=action, reward_evidence=proof)
    assert compute_trade_reward(**args, profitable_craft_or_upgrade=True) == 0
    proof["net_profit"] = 1
    eligible = action in ("search_trade_upgrade", "list_on_angie_market")
    assert (compute_trade_reward(**args) > 0) == eligible
    proof["kind"] = "field_pickup"
    assert compute_trade_reward(**args) == 0


@pytest.mark.parametrize("value", [0, None, True, float("nan"), float("inf"), "1"])
def test_no_measured_change(value):
    proof = dict(event_id="x", verified=True, kind="trade_completed", net_profit=value)
    action = "list_on_angie_market"
    assert compute_trade_reward(action=action, executed_action=action, reward_evidence=proof,
                                cph_delta_norm=1, loss_or_unsold_stall=True) == 0
    action = "tune_weapon_set_split"
    assert compute_build_reward(action=action, executed_action=action,
                                reward_evidence=dict(proof, kind="build_equipped"),
                                clear_speed_delta=value, currency_rate_delta=1) == 0
