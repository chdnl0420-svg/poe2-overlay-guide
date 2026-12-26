from __future__ import annotations

import json
from pathlib import Path

from play_runtime.vision_combat_rl import (
    CombatPolicyAgent,
    CombatRLRuntime,
    CombatStateFeatures,
    compute_combat_reward,
)


def test_dodge_evade_does_not_get_enemy_kill_reward_but_attack_does() -> None:
    s_before = CombatStateFeatures(
        enemy_count=2, enemy_dist_norm=0.35, hp_ratio=0.95, hp_drop=0.0, mp_ratio=0.90, since_attack_sec=1.0
    )
    s_after = CombatStateFeatures(
        enemy_count=1, enemy_dist_norm=0.60, hp_ratio=0.95, hp_drop=0.0, mp_ratio=0.90, since_attack_sec=1.2
    )
    # Dodging away so an enemy leaves screen MUST NOT receive REWARD_ENEMY_KILLED (+0.30)!
    r_dodge = compute_combat_reward(action="dodge_evade", prev_state=s_before, next_state=s_after, deaths_delta=0)
    assert r_dodge <= 0.0

    # Actual attack killing an enemy MUST receive REWARD_ENEMY_KILLED (+0.30)
    r_attack = compute_combat_reward(action="attack_burst", executed_action="attack_burst", reward_evidence=dict(event_id="e1", kind="enemy_kill", verified=True), prev_state=s_before, next_state=s_after, deaths_delta=0)
    assert abs(r_attack - 0.30) < 1e-6

    r_kite = compute_combat_reward(action="kite_attack", executed_action="kite_attack", reward_evidence=dict(event_id="e1", kind="enemy_kill", verified=True), prev_state=s_before, next_state=s_after, deaths_delta=0)
    assert abs(r_kite - 0.30) < 1e-6


def test_safe_ranged_blocks_dodge_evade_while_close_threat_allows_it(tmp_path: Path) -> None:
    rt = CombatRLRuntime(tmp_path, model_hash="ranged_mask_test", seed=11)
    # Even if dodge_evade had huge bias, safe ranged state MUST mask out dodge_evade
    rt.agent.actor_bias = [0.1, 0.1, 5.0, 0.0, -0.5]
    s_safe_ranged = CombatStateFeatures(
        enemy_count=2, enemy_dist_norm=0.70, hp_ratio=0.95, hp_drop=0.0, mp_ratio=0.90, since_attack_sec=0.5
    )
    dec_safe = rt.decide(s_safe_ranged, zone_kind="combat", greedy=True)
    assert dec_safe.active is True
    assert dec_safe.action in ("attack_burst", "kite_attack")

    # Close melee threat (dist=0.25) MUST still allow dodge_evade
    s_close = CombatStateFeatures(
        enemy_count=2, enemy_dist_norm=0.25, hp_ratio=0.95, hp_drop=0.0, mp_ratio=0.90, since_attack_sec=0.5
    )
    dec_close = rt.decide(s_close, zone_kind="combat", greedy=True)
    assert dec_close.active is True
    assert dec_close.action == "dodge_evade"


def test_legacy_v1_contaminated_policy_is_backed_up_and_realigned_to_v3(tmp_path: Path) -> None:
    agent = CombatPolicyAgent(seed=1)
    agent.actor_bias = [-0.0123, -0.4074, 1.0576, 0.0, -0.2]
    legacy_payload = agent.to_payload("model_abc")
    # Force legacy v1 payload without policy_version
    legacy_payload.pop("policy_version", None)
    policy_path = tmp_path / "ppo_combat_experiment" / "model_abc" / "combat_policy.json"
    policy_path.parent.mkdir(parents=True, exist_ok=True)
    policy_path.write_text(json.dumps(legacy_payload), encoding="utf-8")

    rt = CombatRLRuntime(tmp_path, model_hash="model_abc", seed=1)
    bak_path = policy_path.with_suffix(".json.v1.bak")
    assert bak_path.is_file()
    assert json.loads(bak_path.read_text(encoding="utf-8")) == legacy_payload
    assert rt.agent.actor_bias == [0.35, 0.15, 0.0, 0.05, -0.10]
    saved = json.loads(policy_path.read_text(encoding="utf-8"))
    assert saved["policy_version"] == 3


def test_v3_policy_preserves_learned_weights_across_reload(tmp_path: Path) -> None:
    rt1 = CombatRLRuntime(tmp_path, model_hash="model_v3", seed=5)
    s0 = CombatStateFeatures(2, 0.40, 0.95, 0.0, 0.90, 0.8)
    s1 = CombatStateFeatures(1, 0.45, 0.95, 0.0, 0.85, 0.2)
    decision = rt1.decide(s0, zone_kind="combat", greedy=True)
    assert rt1.observe_outcome(s1, executed_action=decision.action, reward_evidence=dict(event_id="e1", kind="enemy_kill", verified=True))
    learned_bias = list(rt1.agent.actor_bias)
    learned_id = rt1.agent.policy_id

    rt2 = CombatRLRuntime(tmp_path, model_hash="model_v3", seed=5)
    assert rt2.agent.policy_id == learned_id
    assert rt2.agent.actor_bias == learned_bias
