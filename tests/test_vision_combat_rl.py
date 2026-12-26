"""TDD tests for 2nd-axis combat reinforcement learning (ppo_combat_experiment)."""
from __future__ import annotations

import json
from types import SimpleNamespace
import numpy as np

from play_runtime.vision_combat_rl import (
    COMBAT_ACTIONS,
    CombatPolicyAgent,
    CombatRLRuntime,
    CombatStateFeatures,
    compute_combat_reward,
)
from play_runtime.vision_session import _inject_field_combat_priority


def test_combat_rl_enemy_kill_increases_attack_prob_and_persists_sha256_policy(tmp_path):
    """Killing an enemy rewards attack_burst (+0.30), raises prob_after > prob_before, and persists verified policy JSON."""
    rt = CombatRLRuntime(tmp_path, model_hash="test_model_sha", seed=42)
    s0 = CombatStateFeatures(
        enemy_count=2,
        enemy_dist_norm=0.35,
        hp_ratio=0.95,
        hp_drop=0.0,
        mp_ratio=0.90,
        since_attack_sec=1.0,
    )
    dec = rt.decide(s0, zone_kind="combat", greedy=True)
    assert dec.active is True
    assert dec.action == "attack_burst"

    s1 = CombatStateFeatures(
        enemy_count=1,
        enemy_dist_norm=0.40,
        hp_ratio=0.95,
        hp_drop=0.0,
        mp_ratio=0.85,
        since_attack_sec=0.2,
    )
    entry = rt.observe_outcome(s1, executed_action="attack_burst", reward_evidence=dict(event_id="e1", kind="enemy_kill", verified=True))
    assert entry is not None
    assert entry["action"] == "attack_burst"
    assert abs(entry["reward"] - 0.30) < 1e-6
    assert entry["prob_after"] > entry["prob_before"]

    # Policy file saved atomically with valid sha256 and reloads identically
    assert rt.policy_path.is_file()
    raw = json.loads(rt.policy_path.read_text(encoding="utf-8"))
    assert "sha256" in raw and len(raw["sha256"]) == 64
    reloaded = CombatRLRuntime(tmp_path, model_hash="test_model_sha", seed=42)
    assert reloaded.agent.policy_id == rt.agent.policy_id
    assert reloaded.agent.actor_bias == rt.agent.actor_bias

    # Tampered policy file is rejected by SHA256 integrity check
    tampered = dict(raw)
    tampered["actor_bias"] = [99.0, 0.0, 0.0, 0.0, 0.0]
    assert CombatPolicyAgent().load_payload(tampered) is False

    # session.jsonl logged
    assert rt.session_log_path.is_file()
    lines = [json.loads(ln) for ln in rt.session_log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1
    assert lines[0]["action"] == "attack_burst"
    assert lines[0]["prob_after"] > lines[0]["prob_before"]
    snap = rt.snapshot()
    assert snap["decisions"] == 1
    assert snap["learns"] == 1
    assert snap["attacks"] == 1
    assert snap["policy_changed"] is True


def test_combat_rl_defense_survival_reward_and_death_penalty_learning(tmp_path):
    """Low-HP dodge/flask survival gets +0.15; passive hit gets -0.35; death gets -1.0 and reduces action prob."""
    s_low = CombatStateFeatures(2, 0.25, 0.45, 0.15, 0.80, 0.5)
    s_safe = CombatStateFeatures(2, 0.40, 0.55, 0.0, 0.80, 0.6)
    r_flask = compute_combat_reward(action="flask_and_attack", prev_state=s_low, next_state=s_safe, executed_action="flask_and_attack", reward_evidence=dict(event_id="e1", kind="enemy_damage", verified=True))
    assert abs(r_flask - 0.08) < 1e-6

    r_dodge = compute_combat_reward(action="dodge_evade", prev_state=s_low, next_state=s_safe, executed_action="dodge_evade", reward_evidence=dict(event_id="e1", kind="verified_dodge", verified=True))
    assert abs(r_dodge - 0.15) < 1e-6

    s_hit = CombatStateFeatures(2, 0.20, 0.25, 0.20, 0.80, 1.0)
    r_passive = compute_combat_reward(action="reposition", prev_state=s_low, next_state=s_hit, deaths_delta=0)
    assert abs(r_passive - (-0.35)) < 1e-6  # -0.20 hit - 0.15 passive hit

    s_dead = CombatStateFeatures(2, 0.20, 0.0, 0.45, 0.80, 1.0)
    r_death = compute_combat_reward(action="attack_burst", prev_state=s_low, next_state=s_dead, deaths_delta=1)
    assert abs(r_death - (-1.20)) < 1e-6  # -0.20 hit - 1.00 death

    # Verify death penalty lowers probability of the chosen action
    rt = CombatRLRuntime(tmp_path, model_hash="death_test", seed=7)
    dec = rt.decide(s_low, zone_kind="combat", greedy=True)
    assert dec.active is True
    entry = rt.observe_outcome(s_dead, deaths_delta=1)
    assert entry is not None
    assert entry["reward"] <= -1.0
    assert entry["prob_after"] < entry["prob_before"]


def test_combat_rl_blocked_in_hideout_town_and_panels(tmp_path):
    """Combat RL must be 100% blocked in hideout, town, open UI panels, Esc, or lost focus."""
    rt = CombatRLRuntime(tmp_path, model_hash="safety_test", seed=1)
    s = CombatStateFeatures(1, 0.30, 0.90, 0.0, 0.90, 0.5)

    for kwargs, expected_reason in [
        ({"zone_kind": "hideout"}, "non_combat_zone"),
        ({"zone_kind": "town"}, "non_combat_zone"),
        ({"zone_kind": "combat", "panel_open": True}, "panel_open"),
        ({"zone_kind": "combat", "esc_pressed": True}, "esc_pressed"),
        ({"zone_kind": "combat", "foreground_ok": False}, "foreground_lost"),
    ]:
        dec = rt.decide(s, **kwargs)
        assert dec.active is False
        assert dec.action is None
        assert dec.blocked_reason == expected_reason
    assert rt.snapshot()["decisions"] == 0


def test_inject_field_combat_priority_integrates_combat_rl_without_unverified_learning(tmp_path):
    """_inject_field_combat_priority uses CombatRLRuntime in field, skips unsupported rewards, and stays blocked in hideout."""
    rt = CombatRLRuntime(tmp_path, model_hash="session_hook", seed=3)
    frame = np.zeros((576, 960, 3), dtype=np.uint8)
    bindings = {2: "mouse_right", 87: "move_up", 83: "move_down", 65: "move_left", 68: "move_right", 32: "dodge"}
    walk_pred = {"keys": ["move_right"], "cursor": [0.50, 0.50], "confidence": 0.85}

    # Frame 1: 2 monsters present -> combat_rl chooses an action & injects combat input
    bot1 = SimpleNamespace(
        estimate_hp_mp_ratio_bgr=lambda f: (0.95, 0.90),
        detect_monsters_bgr=lambda f: [(220, 340, 260.0, False), (700, 300, 300.0, False)],
    )
    out1, hp1, hit1, dodge1, flask1, gate1 = _inject_field_combat_priority(
        walk_pred,
        zone_kind="combat",
        frame=frame,
        bot=bot1,
        bindings=bindings,
        prev_hp_ratio=0.95,
        last_hit_mono=-999.0,
        last_flask_mono=-999.0,
        last_dodge_mono=-999.0,
        now_mono=10.0,
        combat_rl=rt,
        last_attack_mono=-999.0,
        deaths_delta=0,
    )
    assert rt.snapshot()["decisions"] == 1
    assert gate1.startswith("combat_rl_")
    assert any(k in ("mouse_right", "dodge") for k in out1["keys"])

    # Frame 2: count loss alone is inconclusive
    bot2 = SimpleNamespace(
        estimate_hp_mp_ratio_bgr=lambda f: (0.95, 0.85),
        detect_monsters_bgr=lambda f: [(700, 300, 300.0, False)],
    )
    _inject_field_combat_priority(
        walk_pred,
        zone_kind="combat",
        frame=frame,
        bot=bot2,
        bindings=bindings,
        prev_hp_ratio=hp1,
        last_hit_mono=hit1,
        last_flask_mono=-999.0,
        last_dodge_mono=dodge1,
        now_mono=10.5,
        combat_rl=rt,
        last_attack_mono=10.0,
        deaths_delta=0,
    )
    snap = rt.snapshot()
    assert snap["learns"] == 0
    assert snap["policy_changed"] is False
    assert snap["last_reward"] is None

    # Hideout safety: never decides or injects
    h_out, _, _, _, h_flask, h_gate = _inject_field_combat_priority(
        walk_pred,
        zone_kind="hideout",
        frame=frame,
        bot=bot1,
        bindings=bindings,
        prev_hp_ratio=0.95,
        last_hit_mono=-999.0,
        last_flask_mono=-999.0,
        last_dodge_mono=-999.0,
        now_mono=11.0,
        combat_rl=rt,
    )
    assert h_out["keys"] == ["move_right"]
    assert h_flask is False
    assert h_gate == ""
