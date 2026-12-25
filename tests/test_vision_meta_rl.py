"""TDD tests for 0th-axis Meta Reinforcement Learning (ppo_meta_experiment)."""
from __future__ import annotations

import json
from play_runtime.vision_meta_rl import (
    META_AXES,
    MetaPolicyAgent,
    MetaRLRuntime,
    MetaStateFeatures,
    allowed_axes_for_state,
    compute_learning_priority,
    compute_meta_reward,
)


def test_meta_rl_hard_safety_action_masks(tmp_path):
    """Hideout blocks combat_rl 100%; active field combat blocks trade_craft_rl & build_research_rl 100%."""
    hideout_state = MetaStateFeatures(
        is_hideout=True,
        is_field=False,
        enemy_count_norm=0.0,
        hp_ratio=1.0,
        recent_death_rate=0.0,
        has_waystone=True,
        inventory_free_ratio=0.8,
        currency_rate_norm=0.2,
        last_axis_reward=0.0,
    )
    allowed_hub = allowed_axes_for_state(hideout_state)
    assert "combat_rl" not in allowed_hub
    assert set(allowed_hub) == {"atlas_loop_rl", "trade_craft_rl", "build_research_rl"}

    combat_state = MetaStateFeatures(
        is_hideout=False,
        is_field=True,
        enemy_count_norm=0.4,
        hp_ratio=0.85,
        recent_death_rate=0.0,
        has_waystone=False,
        inventory_free_ratio=0.6,
        currency_rate_norm=0.2,
        last_axis_reward=0.0,
    )
    allowed_combat = allowed_axes_for_state(combat_state)
    assert set(allowed_combat) == {"combat_rl", "route_rl"}
    assert "trade_craft_rl" not in allowed_combat
    assert "build_research_rl" not in allowed_combat
    assert "atlas_loop_rl" not in allowed_combat

    explore_state = MetaStateFeatures(
        is_hideout=False,
        is_field=True,
        enemy_count_norm=0.0,
        hp_ratio=1.0,
        recent_death_rate=0.0,
        has_waystone=False,
        inventory_free_ratio=0.6,
        currency_rate_norm=0.2,
        last_axis_reward=0.0,
    )
    allowed_explore = allowed_axes_for_state(explore_state)
    assert set(allowed_explore) == {"route_rl", "combat_rl", "atlas_loop_rl"}
    assert "trade_craft_rl" not in allowed_explore
    assert "build_research_rl" not in allowed_explore

    # Verify runtime never selects a forbidden axis
    rt = MetaRLRuntime(tmp_path, model_hash="mask_check", seed=11)
    for _ in range(10):
        d_hub = rt.decide(hideout_state)
        assert d_hub.active is True and d_hub.selected_axis in allowed_hub and d_hub.selected_axis != "combat_rl"
        d_cbt = rt.decide(combat_state)
        assert d_cbt.active is True and d_cbt.selected_axis in allowed_combat


def test_meta_rl_positive_currency_progress_raises_prob_and_death_lowers_prob(tmp_path):
    """Positive currency+progress reward raises selected axis prob; death penalty lowers prob; policy persists with SHA256."""
    rt = MetaRLRuntime(tmp_path, model_hash="meta_model_sha", seed=42)
    s_field = MetaStateFeatures(
        is_hideout=False,
        is_field=True,
        enemy_count_norm=0.4,
        hp_ratio=0.90,
        recent_death_rate=0.0,
        has_waystone=True,
        inventory_free_ratio=0.7,
        currency_rate_norm=0.2,
        last_axis_reward=0.0,
    )
    dec1 = rt.decide(s_field, greedy=True)
    assert dec1.active is True and dec1.selected_axis == "combat_rl"

    entry_pos = rt.observe_outcome(currency_delta_exalted=1.0, progress_reward=0.35, deaths_delta=0, stalled=False)
    assert entry_pos is not None
    assert abs(entry_pos["reward"] - 0.85) < 1e-6
    assert entry_pos["prob_after"] > entry_pos["prob_before"]

    # Atomic policy JSON persisted with valid SHA256 and reloads identically
    assert rt.policy_path.is_file()
    raw = json.loads(rt.policy_path.read_text(encoding="utf-8"))
    assert "sha256" in raw and len(raw["sha256"]) == 64
    reloaded = MetaRLRuntime(tmp_path, model_hash="meta_model_sha", seed=42)
    assert reloaded.agent.policy_id == rt.agent.policy_id
    assert reloaded.agent.actor_bias == rt.agent.actor_bias

    # Tampered policy file is rejected
    tampered = dict(raw)
    tampered["actor_bias"] = [50.0, 0.0, 0.0, 0.0, 0.0]
    assert MetaPolicyAgent().load_payload(tampered) is False

    # Death penalty lowers selected axis probability
    dec2 = rt.decide(s_field, greedy=True)
    assert dec2.active is True
    entry_neg = rt.observe_outcome(currency_delta_exalted=0.0, progress_reward=0.0, deaths_delta=1, stalled=False)
    assert entry_neg is not None
    assert entry_neg["reward"] <= -1.0
    assert entry_neg["prob_after"] < entry_neg["prob_before"]

    # session.jsonl has both updates
    lines = [json.loads(ln) for ln in rt.session_log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 2
    assert lines[0]["selected_axis"] == "combat_rl"
    assert "learning_priority" in lines[0]
    snap = rt.snapshot()
    assert snap["decisions"] == 2
    assert snap["learns"] == 2
    assert snap["policy_changed"] is True


def test_meta_rl_learning_priority_sums_to_one_and_boosts_combat_build_on_high_deaths():
    """learning_priority sums to 1.0 and increases combat_rl & build_research_rl priority when death rate rises."""
    base_probs = [0.2, 0.2, 0.2, 0.2, 0.2]
    s_safe = MetaStateFeatures(False, True, 0.0, 1.0, 0.0, True, 0.8, 0.5, 0.0)
    s_dying = MetaStateFeatures(False, True, 0.4, 0.4, 1.0, True, 0.8, 0.5, -0.5)

    p_safe = compute_learning_priority(base_probs, s_safe)
    p_dying = compute_learning_priority(base_probs, s_dying)

    assert set(p_safe.keys()) == set(META_AXES)
    assert abs(sum(p_safe.values()) - 1.0) < 1e-5
    assert abs(sum(p_dying.values()) - 1.0) < 1e-5
    assert p_dying["combat_rl"] > p_safe["combat_rl"]
    assert p_dying["build_research_rl"] > p_safe["build_research_rl"]

    assert compute_meta_reward(currency_delta_exalted=0.0, progress_reward=0.0, deaths_delta=0, stalled=True) == -0.10
