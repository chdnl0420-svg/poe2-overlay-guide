"""TDD tests for 4th-axis Trade/Crafting RL, 5th-axis Build Research RL, and full 6-axis hierarchy."""
from __future__ import annotations

import json
from play_runtime.vision_trade_rl import (
    TRADE_ACTIONS,
    TradePolicyAgent,
    TradeRLRuntime,
    TradeStateFeatures,
    allowed_trade_actions_for_state,
)
from play_runtime.vision_build_rl import (
    BUILD_ACTIONS,
    BuildPolicyAgent,
    BuildRLRuntime,
    BuildStateFeatures,
    allowed_build_actions_for_state,
)
from play_runtime.vision_meta_rl import MetaRLRuntime, MetaStateFeatures
from play_runtime.vision_combat_rl import CombatRLRuntime, CombatStateFeatures
from play_runtime.vision_atlas_rl import AtlasRLRuntime, AtlasStateFeatures


def test_trade_rl_masks_field_and_negative_ev_craft_and_persists_sha256_policy(tmp_path):
    """4th-axis Trade RL: 100% blocked in field, blocks negative-EV craft, learns currency rewards with SHA256 policy."""
    s_field = TradeStateFeatures(False, 0.8, 0.5, 0.9, 0.8, 0.5, True)
    assert allowed_trade_actions_for_state(s_field) == ("skip_trade",)

    s_neg_craft = TradeStateFeatures(True, 0.8, 0.5, 0.5, 0.5, -0.2, True)
    assert "craft_upgrade_or_profit" not in allowed_trade_actions_for_state(s_neg_craft)

    s_pos_craft = TradeStateFeatures(True, 0.8, 0.4, 0.6, 0.7, 0.4, True)
    assert "craft_upgrade_or_profit" in allowed_trade_actions_for_state(s_pos_craft)

    rt = TradeRLRuntime(tmp_path, model_hash="ed23b488_trade", seed=42)
    dec = rt.decide(s_pos_craft, greedy=True)
    assert dec.active is True and dec.action == "craft_upgrade_or_profit"
    entry = rt.observe_outcome(
        executed_action=dec.action,
        reward_evidence=dict(event_id="38", verified=True, kind="craft_completed", net_profit=2),
    )
    assert entry is not None and entry["reward"] > 0.5
    assert entry["prob_after"] > entry["prob_before"]

    # Atomic save + reload + SHA256 tamper rejection
    assert rt.policy_path.is_file()
    raw = json.loads(rt.policy_path.read_text(encoding="utf-8"))
    assert len(raw["sha256"]) == 64
    reloaded = TradeRLRuntime(tmp_path, model_hash="ed23b488_trade", seed=42)
    assert reloaded.agent.policy_id == rt.agent.policy_id
    tampered = dict(raw)
    tampered["actor_bias"] = [99.0, 0.0, 0.0, 0.0, 0.0]
    assert TradePolicyAgent().load_payload(tampered) is False

    # Loss lowers probability
    rt.decide(s_pos_craft, greedy=True)
    entry_loss = rt.observe_outcome(
        executed_action=dec.action,
        reward_evidence=dict(event_id="54", verified=True, kind="craft_completed", net_profit=-1),
    )
    assert entry_loss is not None and entry_loss["reward"] < 0
    assert entry_loss["prob_after"] < entry_loss["prob_before"]
    assert len(TRADE_ACTIONS) == 5


def test_build_rl_masks_field_and_no_budget_respec_and_persists_sha256_policy(tmp_path):
    """5th-axis Build RL: 100% blocked in field, blocks respec without budget, learns survival/clear speed rewards."""
    s_field = BuildStateFeatures(False, 0.8, 0.3, 0.2, 0.5, 0.5, 0.8)
    assert allowed_build_actions_for_state(s_field) == ("keep_current_build",)

    s_no_gold = BuildStateFeatures(True, 0.5, 0.4, 0.2, 0.5, 0.4, 0.0)
    assert "refund_and_respec" not in allowed_build_actions_for_state(s_no_gold)

    s_hub = BuildStateFeatures(True, 0.6, 0.4, 0.2, 0.5, 0.5, 0.8)
    assert "invest_defense_passive" in allowed_build_actions_for_state(s_hub)
    assert "tune_weapon_set_split" in allowed_build_actions_for_state(s_hub)
    assert "refund_and_respec" in allowed_build_actions_for_state(s_hub)

    rt = BuildRLRuntime(tmp_path, model_hash="ed23b488_build", seed=42)
    dec = rt.decide(s_hub, greedy=True)
    assert dec.active is True and dec.action == "invest_defense_passive"
    entry = rt.observe_outcome(
        executed_action=dec.action, survival_delta=0.5,
        reward_evidence=dict(event_id="76", verified=True, kind="passive_allocated"),
    )
    assert entry is not None and entry["reward"] >= 0.50
    assert entry["prob_after"] > entry["prob_before"]

    assert rt.policy_path.is_file()
    raw = json.loads(rt.policy_path.read_text(encoding="utf-8"))
    assert len(raw["sha256"]) == 64
    reloaded = BuildRLRuntime(tmp_path, model_hash="ed23b488_build", seed=42)
    assert reloaded.agent.policy_id == rt.agent.policy_id
    tampered = dict(raw)
    tampered["actor_bias"] = [99.0, 0.0, 0.0, 0.0, 0.0]
    assert BuildPolicyAgent().load_payload(tampered) is False

    # Regression lowers probability
    rt.decide(s_hub, greedy=True)
    entry_bad = rt.observe_outcome(
        executed_action=dec.action, survival_delta=-0.2,
        reward_evidence=dict(event_id="91", verified=True, kind="passive_allocated"),
    )
    assert entry_bad is not None and entry_bad["reward"] == -0.35
    assert entry_bad["prob_after"] < entry_bad["prob_before"]
    assert len(BUILD_ACTIONS) == 5


def test_full_six_axis_hierarchy_snapshots_share_model_hash_and_learn_coherently(tmp_path):
    """Verify 0th Meta + 2nd Combat + 3rd Atlas + 4th Trade + 5th Build share verified model_hash and persist snapshots."""
    mh = "ed23b488db07d5c1c93eb2bb819ae4c7d29900b38ded8f832412cee8621ee4ef"
    meta = MetaRLRuntime(tmp_path, model_hash=mh, seed=1)
    combat = CombatRLRuntime(tmp_path, model_hash=mh, seed=2)
    atlas = AtlasRLRuntime(tmp_path, model_hash=mh, seed=3)
    trade = TradeRLRuntime(tmp_path, model_hash=mh, seed=4)
    build = BuildRLRuntime(tmp_path, model_hash=mh, seed=5)

    selected = meta.decide(MetaStateFeatures(True, False, 0.0, 1.0, 0.0, False, 0.8, 0.2, 0.0), greedy=True)
    assert selected.selected_axis == "atlas_loop_rl"

    combat.decide(CombatStateFeatures(1, 0.3, 0.9, 0.0, 0.9, 0.5), zone_kind="combat")
    assert combat.observe_outcome(CombatStateFeatures(0, 1.0, 0.9, 0.0, 0.85, 0.1)) is None

    decision = atlas.decide(AtlasStateFeatures(0.1, 0.0, False, 0.8, 0.5, 0.2, True), greedy=True)
    assert decision.action == "restock_waystones"
    evidence = dict(event_id="r1", verified=True, kind="waystone_restocked")
    result = atlas.observe_outcome(restocked_count=2, executed_action=decision.action, reward_evidence=evidence)
    assert result is not None and result["reward"] > 0
    credit = meta.observe_outcome(credited_axis="atlas_loop_rl", event_id=evidence["event_id"],
                                  progress_reward=result["reward"])
    assert credit is not None and credit["reward"] > 0

    trade.decide(TradeStateFeatures(True, 0.6, 0.3, 0.5, 0.5, 0.3, True))
    assert trade.observe_outcome(cph_delta_norm=0.4, profitable_craft_or_upgrade=True) is None

    build.decide(BuildStateFeatures(True, 0.2, 0.5, 0.1, 0.3, 0.3, 0.5))
    assert build.observe_outcome(survival_delta=0.3) is None

    for rt in (meta, combat, atlas, trade, build):
        snap = rt.snapshot()
        assert snap["decisions"] == 1
        expected = rt in (meta, atlas)
        assert snap["learns"] == int(expected)
        assert snap["policy_changed"] is expected
        assert mh in snap["policy_path"]
