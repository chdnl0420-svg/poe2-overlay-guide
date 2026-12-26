from __future__ import annotations

from pathlib import Path

from play_runtime.vision_combat_rl import CombatRLRuntime, CombatStateFeatures
from play_runtime import vision_session as vs


def test_post_dodge_counter_forces_counter_attack_even_at_close_range(tmp_path: Path) -> None:
    rt = CombatRLRuntime(tmp_path, model_hash="counter_test", seed=9)
    # Give dodge_evade huge bias so normally close-range would pick dodge_evade
    rt.agent.actor_bias = [0.2, 0.3, 4.0, 0.0, 0.1]
    s_close = CombatStateFeatures(
        enemy_count=2, enemy_dist_norm=0.20, hp_ratio=0.90, hp_drop=0.0, mp_ratio=0.85, since_attack_sec=0.5
    )

    # Normal close-range allows dodge_evade
    dec_normal = rt.decide(s_close, zone_kind="combat", greedy=True)
    assert dec_normal.active is True
    assert dec_normal.action == "dodge_evade"

    # Immediately after dodge (0.25~0.95s window): post_dodge_counter=True -> MUST counter-attack!
    dec_counter = rt.decide(s_close, zone_kind="combat", greedy=True, post_dodge_counter=True)
    assert dec_counter.active is True
    assert dec_counter.action in ("attack_burst", "kite_attack")


def test_preserve_combat_combo_keys_keeps_move_and_attack_together() -> None:
    combo_keys = ["move_left", "mouse_right"]

    # When combat_rl_combo_active=True, even if downstream chooser stripped attack or move, keep full combo!
    assert vs._preserve_combat_combo_keys(["move_left"], combo_keys, combo_active=True) == ["move_left", "mouse_right"]
    assert vs._preserve_combat_combo_keys(["mouse_right"], combo_keys, combo_active=True) == ["move_left", "mouse_right"]
    assert vs._preserve_combat_combo_keys(["move_left", "mouse_right"], combo_keys, combo_active=True) == ["move_left", "mouse_right"]

    # On non-combo turns, preserve downstream chooser output untouched
    assert vs._preserve_combat_combo_keys(["move_left"], combo_keys, combo_active=False) == ["move_left"]
    assert vs._preserve_combat_combo_keys(["mouse_right"], combo_keys, combo_active=False) == ["mouse_right"]
