"""TDD tests for 3rd-axis Atlas & Stash Loop Reinforcement Learning (ppo_atlas_experiment)."""
from __future__ import annotations

import json
from play_runtime.vision_atlas_rl import (
    ATLAS_ACTIONS,
    AtlasPolicyAgent,
    AtlasRLRuntime,
    AtlasStateFeatures,
    STASH_ANCHORS_DEFAULT,
    allowed_atlas_actions_for_state,
    build_stash_loot_steps,
    build_stash_restock_steps,
)


def test_atlas_rl_restock_waystones_on_empty_and_raises_prob_with_sha256_policy(tmp_path):
    """When hideout has 0 waystones, restock_waystones is selected with Shrine Hideout steps (no Esc) and +0.20 raises prob."""
    rt = AtlasRLRuntime(tmp_path, model_hash="atlas_sha_test", seed=42)
    s_empty = AtlasStateFeatures(
        tier_norm=1 / 16.0,
        recent_death_rate=0.0,
        has_waystone=False,
        inventory_free_ratio=0.75,
        clear_speed_norm=0.5,
        currency_rate_norm=0.2,
        is_hideout=True,
    )
    dec = rt.decide(s_empty, greedy=True)
    assert dec.active is True
    assert dec.action == "restock_waystones"
    assert len(dec.stash_steps) == 6
    # Verify exact Shrine Hideout anchor coordinates and zero Esc usage
    assert dec.stash_steps[0].point == STASH_ANCHORS_DEFAULT["stash_label_norm"]
    assert dec.stash_steps[1].point == STASH_ANCHORS_DEFAULT["map_tab_norm"]
    assert dec.stash_steps[2].point == STASH_ANCHORS_DEFAULT["tier1_button_norm"]
    assert dec.stash_steps[3].action == "ctrl_click" and dec.stash_steps[3].point == (0.058, 0.357)
    assert dec.stash_steps[4].action == "ctrl_click" and dec.stash_steps[4].point == (0.034, 0.401)
    assert dec.stash_steps[5].label == "close_stash_x" and dec.stash_steps[5].point == (0.313, 0.087)
    assert all("esc" not in st.label.lower() and "esc" not in st.action.lower() for st in dec.stash_steps)

    entry = rt.observe_outcome(restocked_count=2, executed_action=dec.action,
                               reward_evidence=dict(event_id="r1", verified=True, kind="waystone_restocked"))
    assert entry is not None
    assert abs(entry["reward"] - 0.20) < 1e-6
    assert entry["prob_after"] > entry["prob_before"]

    # Atomic save + SHA256 integrity + reload
    assert rt.policy_path.is_file()
    raw = json.loads(rt.policy_path.read_text(encoding="utf-8"))
    assert "sha256" in raw and len(raw["sha256"]) == 64
    reloaded = AtlasRLRuntime(tmp_path, model_hash="atlas_sha_test", seed=42)
    assert reloaded.agent.policy_id == rt.agent.policy_id
    assert reloaded.agent.actor_bias == rt.agent.actor_bias

    tampered = dict(raw)
    tampered["actor_bias"] = [99.0, 0.0, 0.0, 0.0, 0.0]
    assert AtlasPolicyAgent().load_payload(tampered) is False

    lines = [json.loads(ln) for ln in rt.session_log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1
    assert lines[0]["action"] == "restock_waystones"
    assert rt.snapshot()["policy_changed"] is True


def test_atlas_rl_death_triggers_step_down_tier_and_penalty_learning(tmp_path):
    """After death, step_up_tier is blocked, step_down_tier is allowed, and death penalty (-0.60) lowers prob."""
    rt = AtlasRLRuntime(tmp_path, model_hash="death_atlas", seed=5)
    s_dying = AtlasStateFeatures(
        tier_norm=5 / 16.0,
        recent_death_rate=0.67,
        has_waystone=True,
        inventory_free_ratio=0.70,
        clear_speed_norm=0.3,
        currency_rate_norm=0.1,
        is_hideout=True,
    )
    allowed = allowed_atlas_actions_for_state(s_dying)
    assert "step_up_tier" not in allowed
    assert "step_down_tier" in allowed

    dec = rt.decide(s_dying, greedy=True)
    assert dec.active is True
    entry = rt.observe_outcome(deaths_delta=1, executed_action=dec.action)
    assert entry is not None
    assert abs(entry["reward"] - (-0.60)) < 1e-6
    assert entry["prob_after"] < entry["prob_before"]


def test_atlas_rl_blocks_stash_in_combat_field_and_blocks_equipped_gear_region(tmp_path):
    """Combat fields strictly block restock_waystones and stash_loot; stash_loot skips any equipped gear coordinates."""
    s_field = AtlasStateFeatures(
        tier_norm=1 / 16.0,
        recent_death_rate=0.0,
        has_waystone=False,
        inventory_free_ratio=0.20,
        clear_speed_norm=0.5,
        currency_rate_norm=0.3,
        is_hideout=False,
    )
    allowed = allowed_atlas_actions_for_state(s_field)
    assert "restock_waystones" not in allowed
    assert "stash_loot" not in allowed

    rt = AtlasRLRuntime(tmp_path, model_hash="field_guard", seed=9)
    for _ in range(10):
        dec = rt.decide(s_field)
        assert dec.active is True
        assert dec.action not in ("restock_waystones", "stash_loot")
        assert dec.stash_steps == ()

    # Equipped danger zone point (0.80, 0.30) MUST be stripped out while safe inventory point (0.75, 0.70) is kept
    loot_steps = build_stash_loot_steps([(0.80, 0.30), (0.75, 0.70)])
    ctrl_pts = [s.point for s in loot_steps if s.action == "ctrl_click"]
    assert (0.80, 0.30) not in ctrl_pts
    assert (0.75, 0.70) in ctrl_pts
    assert loot_steps[-1].label == "close_stash_x"
    assert len(ATLAS_ACTIONS) == 5
