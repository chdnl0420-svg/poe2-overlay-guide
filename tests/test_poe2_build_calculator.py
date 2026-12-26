from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from play_runtime.poe2_build_calculator import (
    calculate_build_metrics_tool,
    compute_poe2_dps,
    compute_poe2_survivability,
    diagnose_offense_vs_defense,
    evaluate_upgrade_delta,
)
from play_runtime.vision_build_rl import recommend_build_focus
from play_runtime.vision_trade_rl import score_trade_candidate_upgrade
from mcp_server import Poe2GuideMCPServer, TOOL_DEFINITIONS


def test_dps_additive_vs_multiplicative_crit_hit_penetration() -> None:
    stats = {
        "phys_min": 100.0,
        "phys_max": 200.0,  # avg 150
        "cold_min": 50.0,
        "cold_max": 50.0,   # avg 50 -> raw flat 200
        "extra_damage_pct": 25.0,  # -> 250
        "increased_damage_pct": 200.0,  # x3.0 -> 750
        "more_damage_multipliers": [1.3, 1.2],  # x1.56 -> 1170
        "base_aps": 1.5,
        "increased_speed_pct": 40.0,  # 2.1
        "more_speed_mult": 1.1,       # 2.31
        "hit_chance": 0.90,
        "crit_chance": 0.50,
        "crit_bonus_mult": 2.0,  # expected crit mult = 1 + 0.5*(2.0-1) = 1.5
        "enemy_res_pct": 30.0,
        "penetration_pct": 10.0,  # effective enemy res = 20% -> x0.8
    }
    res = compute_poe2_dps(stats)
    # phys = 150 * 3.0 * 1.56 * 1.0 = 702.0
    # ele = (50 + 150*0.25=87.5) * 3.0 * 1.56 * 0.8 = 327.6
    # non_crit = 1029.6, crit_mult = 1.5 -> hit_damage = 1544.4
    assert abs(res["hit_damage"] - 1544.4) < 0.05
    assert abs(res["effective_aps"] - 2.31) < 1e-3
    assert abs(res["crit_multiplier"] - 1.5) < 1e-4
    # total_dps = 1544.4 * 2.31 * 0.90 = 3210.8076
    assert abs(res["total_dps"] - 3210.81) < 0.05
    # Verify additive increased vs multiplicative more difference
    more_boosted = compute_poe2_dps({**stats, "more_damage_multipliers": [1.3, 1.2, 1.5]})
    assert abs(more_boosted["total_dps"] / res["total_dps"] - 1.5) < 1e-3


def test_survivability_poe2_armour_weakest_resist_evasion_block() -> None:
    stats = {
        "life": 2000.0,
        "energy_shield": 500.0,
        "mana_mom_pool": 0.0,
        "armour": 5000.0,
        "incoming_hit": 1000.0,  # 5000 / (5000 + 10*1000) = 0.3333
        "flat_phys_dr_pct": 10.0,  # total phys DR = 43.33%
        "evasion_chance": 0.40,
        "block_chance": 0.25,  # avoidance = 1 - 0.6*0.75 = 0.55
        "fire_res_pct": 75.0,
        "cold_res_pct": 75.0,
        "lightning_res_pct": 35.0,  # weakest resist!
        "chaos_res_pct": 0.0,
        "max_res_pct": 75.0,
        "recovery_per_sec": 350.0,
    }
    res = compute_poe2_survivability(stats)
    assert abs(res["raw_pool"] - 2500.0) < 1e-3
    assert abs(res["phys_dr_pct"] - 43.33) < 0.1
    assert res["avoid_mult"] > 1.3
    assert res["weakest_resist"]["element"] == "lightning"
    assert res["weakest_resist"]["value_pct"] == 35.0
    assert abs(res["recovery_per_sec"] - 350.0) < 1e-3
    # Fixing lightning res 35 -> 75 must dramatically raise ele_ehp & overall_ehp
    capped = compute_poe2_survivability({**stats, "lightning_res_pct": 75.0})
    assert capped["ele_ehp"] > res["ele_ehp"] * 1.5
    assert capped["overall_ehp"] > res["overall_ehp"] * 1.2


def test_upgrade_delta_and_offense_vs_defense_diagnosis() -> None:
    base = {
        "phys_min": 80, "phys_max": 120, "increased_damage_pct": 150,
        "base_aps": 1.4, "hit_chance": 0.92, "crit_chance": 0.2, "crit_bonus_mult": 1.6,
        "life": 1800, "energy_shield": 200, "armour": 2000,
        "fire_res_pct": 75, "cold_res_pct": 75, "lightning_res_pct": 40, "chaos_res_pct": -10,
        "recovery_per_sec": 120,
    }
    good_upgrade = {**base, "phys_min": 110, "phys_max": 160, "lightning_res_pct": 75, "life": 2100}
    glass_trap = {**base, "phys_min": 95, "phys_max": 140, "life": 1100, "lightning_res_pct": 10}

    up_eval = evaluate_upgrade_delta(base, good_upgrade)
    assert up_eval["recommend"] == "upgrade"
    assert up_eval["dps_delta_pct"] > 20.0
    assert up_eval["ehp_delta_pct"] > 20.0

    trap_eval = evaluate_upgrade_delta(base, glass_trap)
    assert trap_eval["recommend"] == "downgrade"

    # 4th-axis trade helper integration
    trade_eval = score_trade_candidate_upgrade(base, good_upgrade)
    assert trade_eval["recommend"] == "upgrade"

    # 5th-axis build diagnosis: low lightning res + high death rate -> need_defense
    diag_def = diagnose_offense_vs_defense(base, recent_death_rate=0.35, clear_speed_norm=0.7)
    assert diag_def["verdict"] == "need_defense"
    assert any("weak_resist" in r or "recent_death_rate_high" in r for r in diag_def["reasons"])

    # Healthy defense + slow clear speed -> need_offense
    tanky = {**base, "life": 3200, "lightning_res_pct": 75, "chaos_res_pct": 30, "armour": 8000, "recovery_per_sec": 450}
    diag_off = recommend_build_focus(tanky, recent_death_rate=0.0, clear_speed_norm=0.2)
    assert diag_off["verdict"] == "need_offense"


def test_mcp_calculate_build_metrics_tool_dispatch(tmp_path: Path) -> None:
    tool_names = [t["name"] for t in TOOL_DEFINITIONS]
    assert "calculate_build_metrics" in tool_names

    server = Poe2GuideMCPServer(base_dir=tmp_path)
    req = {
        "jsonrpc": "2.0",
        "id": 77,
        "method": "tools/call",
        "params": {
            "name": "calculate_build_metrics",
            "arguments": {
                "stats": {
                    "phys_min": 120, "phys_max": 180, "increased_damage_pct": 180,
                    "more_damage_multipliers": [1.35], "base_aps": 1.6,
                    "life": 2400, "energy_shield": 400, "armour": 4000,
                    "fire_res_pct": 75, "cold_res_pct": 75, "lightning_res_pct": 75,
                },
                "candidate_stats": {
                    "phys_min": 150, "phys_max": 220, "increased_damage_pct": 180,
                    "more_damage_multipliers": [1.35], "base_aps": 1.6,
                    "life": 2600, "energy_shield": 400, "armour": 4500,
                    "fire_res_pct": 75, "cold_res_pct": 75, "lightning_res_pct": 75,
                },
                "recent_death_rate": 0.0,
                "clear_speed_norm": 0.65,
            },
        },
    }
    resp = server.handle_request(req)
    assert resp is not None
    assert resp["result"]["isError"] is False
    body = json.loads(resp["result"]["content"][0]["text"])
    assert body["dps"]["total_dps"] > 0
    assert body["survivability"]["overall_ehp"] > 0
    assert body["upgrade_evaluation"]["recommend"] == "upgrade"
    assert body["diagnosis"]["verdict"] in ("need_defense", "need_offense", "balanced")


def test_conversion_local_vs_global_skill_level_debuffs_and_ailments() -> None:
    from play_runtime.poe2_build_calculator import compute_poe2_dps

    # 1) Ice Shot style: 60% phys -> cold conversion + 20% gain as extra cold
    # Local phys inc 100% multiplies weapon base (100 -> 200) BEFORE global inc!
    base = {
        "weapon_phys_min": 80, "weapon_phys_max": 120,  # avg 100
        "local_phys_inc_pct": 100.0,  # weapon -> 200
        "added_cold_min": 40, "added_cold_max": 60,  # avg 50
        "phys_to_cold_pct": 60.0,     # 120 cold, 80 phys
        "gain_extra_cold_pct": 20.0,  # +50 cold -> total base cold = 220
        "skill_tags": ["attack", "projectile", "bow"],
        "inc_projectile_pct": 100.0,
        "inc_cold_pct": 80.0,         # only scales cold, NOT phys!
        "inc_spell_pct": 500.0,       # spell tag NOT in skill_tags -> ignored!
        "base_aps": 1.2,
        "local_aps_inc_pct": 20.0,    # 1.44
        "increased_speed_pct": 25.0,  # 1.44 * 1.25 = 1.80
        "crit_chance": 0.10,
        "local_crit_inc_pct": 50.0,   # 0.15
        "inc_crit_chance_pct": 100.0, # 0.30
        "crit_bonus_mult": 2.0,
        "enemy_res_pct": 30.0,
    }
    res = compute_poe2_dps(base)
    assert abs(res["effective_aps"] - 1.80) < 1e-3
    assert abs(res["crit_chance"] - 0.30) < 1e-4
    # Spell damage must be ignored
    no_spell = compute_poe2_dps({**base, "inc_spell_pct": 0.0})
    assert abs(res["total_dps"] - no_spell["total_dps"]) < 1e-3

    # 2) +2 Skill Level -> ~1.12^2 = 1.2544x multiplier
    plus2 = compute_poe2_dps({**base, "skill_level_bonus": 2})
    assert abs(plus2["total_dps"] / res["total_dps"] - (1.12 ** 2)) < 1e-3

    # 3) Shock 25% + Cold Exposure 20% + Curse 20% + Ignite/Bleed/Poison DoT
    debuffed = compute_poe2_dps({
        **base,
        "added_fire_min": 50, "added_fire_max": 50,
        "shock_effect_pct": 25.0,
        "exposure_pct": 20.0,
        "curse_res_reduction_pct": 20.0,
        "ignite_chance": 1.0,
        "bleed_chance": 0.5,
        "poison_chance": 0.5,
        "max_poison_stacks": 3,
    })
    assert debuffed["hit_dps"] > res["hit_dps"] * 1.4
    assert debuffed["ailment_dps"] > 0.0
    assert debuffed["ailment_breakdown"]["ignite_dps"] > 0.0
    assert debuffed["ailment_breakdown"]["bleed_dps"] > 0.0
    assert debuffed["ailment_breakdown"]["poison_dps"] > 0.0
    assert abs(debuffed["total_dps"] - (debuffed["hit_dps"] + debuffed["ailment_dps"])) < 0.05


def test_korean_and_english_item_text_upgrade_and_mcp(tmp_path: Path) -> None:
    from play_runtime.poe2_build_calculator import evaluate_item_text_upgrade, parse_poe2_mods_text
    from play_runtime.vision_trade_rl import score_trade_item_text_upgrade
    from play_runtime.vision_build_rl import evaluate_passive_mods_delta

    cur_bow = """아이템 종류: 활
희귀도: 희귀
기본 활
--------
물리 피해 80% 증가
공격 속도 8% 증가
번개 저항 +15%
"""
    cand_bow = """아이템 종류: 활
희귀도: 희귀
서리 사냥꾼 활
--------
물리 피해 145% 증가
공격에 25~52의 냉기 피해 추가
공격 속도 18% 증가
치명타 확률 30% 증가
치명타 피해 보너스 +35%
피해의 15%를 추가 냉기 피해로 획득
모든 투사체 스킬의 레벨 +2
최대 생명력 +95
번개 저항 +42%
"""
    en_ring = """Item Class: Ring
Adds 15 to 30 Cold Damage
+2 to Level of all Projectile Skills
+70 to maximum Life
+35% to Lightning Resistance
+25 to Strength
"""
    p_cand = parse_poe2_mods_text(cand_bow)
    assert p_cand["is_weapon"] is True
    assert p_cand["stat_delta"]["local_phys_inc_pct"] == 145.0
    assert p_cand["stat_delta"]["local_aps_inc_pct"] == 18.0
    assert p_cand["stat_delta"]["skill_level_bonus"] == 2.0
    assert p_cand["stat_delta"]["gain_extra_cold_pct"] == 15.0
    assert p_cand["stat_delta"]["life"] == 95.0

    p_en = parse_poe2_mods_text(en_ring)
    assert p_en["is_weapon"] is False
    assert p_en["stat_delta"]["added_cold_min"] == 15.0
    assert p_en["stat_delta"]["strength"] == 25.0

    base_stats = {
        "weapon_phys_min": 60, "weapon_phys_max": 100,
        "local_phys_inc_pct": 80.0, "local_aps_inc_pct": 8.0,
        "phys_to_cold_pct": 60.0, "increased_damage_pct": 160.0,
        "base_aps": 1.3, "crit_chance": 0.12, "crit_bonus_mult": 2.0,
        "life": 1900, "armour": 2500,
        "fire_res_pct": 75, "cold_res_pct": 75, "lightning_res_pct": 35,
    }
    res = evaluate_item_text_upgrade(base_stats, cur_bow, cand_bow)
    assert res["recommend"] == "upgrade"
    assert res["dps_delta_pct"] > 50.0
    assert res["ehp_delta_pct"] > 20.0

    # 4th-axis & 5th-axis helpers
    assert score_trade_item_text_upgrade(base_stats, cur_bow, cand_bow)["recommend"] == "upgrade"
    pas = evaluate_passive_mods_delta(base_stats, "번개 저항 +10%", "투사체 피해 35% 증가\n번개 저항 +35%\n최대 생명력 +80")
    assert pas["recommend"] == "upgrade"

    # MCP server live dispatch with current_item_text + candidate_item_text
    server = Poe2GuideMCPServer(base_dir=tmp_path)
    resp = server.handle_request({
        "jsonrpc": "2.0",
        "id": 99,
        "method": "tools/call",
        "params": {
            "name": "calculate_build_metrics",
            "arguments": {
                "stats": base_stats,
                "current_item_text": cur_bow,
                "candidate_item_text": cand_bow,
            },
        },
    })
    assert resp is not None and resp["result"]["isError"] is False
    body = json.loads(resp["result"]["content"][0]["text"])
    assert body["item_text_upgrade"]["recommend"] == "upgrade"
    assert body["item_text_upgrade"]["dps_delta_pct"] > 50.0
    assert body["item_text_upgrade"]["slot"] == "bow"
    assert body["item_text_upgrade"]["slot_policy"] == "bow_phys_dps_only"


def test_bow_and_quiver_dps_only_vs_armour_ehp_guard() -> None:
    from play_runtime.poe2_build_calculator import (
        detect_item_slot,
        evaluate_item_text_upgrade,
        evaluate_upgrade_delta,
    )

    assert detect_item_slot("아이템 종류: 활\n서리 장궁") == "bow"
    assert detect_item_slot("아이템 종류: 화살통\n날카로운 화살통") == "quiver"
    assert detect_item_slot("Item Class: Quivers\nBroadhead Quiver") == "quiver"
    assert detect_item_slot("아이템 종류: 갑옷\n사냥꾼의 흉갑") == "body_armour"

    base = {
        "weapon_phys_min": 80, "weapon_phys_max": 120,
        "local_phys_inc_pct": 100.0, "increased_damage_pct": 150.0,
        "base_aps": 1.4, "crit_chance": 0.15, "crit_bonus_mult": 2.0,
        "life": 2200, "armour": 3000,
        "fire_res_pct": 75, "cold_res_pct": 75, "lightning_res_pct": 75,
    }
    # 1) Bow: drops life & lightning res (>20% EHP drop), raises phys DPS -> UPGRADE
    high_dps_low_ehp = {
        **base,
        "local_phys_inc_pct": 150.0,
        "life": 1600,
        "lightning_res_pct": 40,
    }
    bow_eval = evaluate_upgrade_delta(base, high_dps_low_ehp, slot="bow")
    assert bow_eval["slot"] == "bow"
    assert bow_eval["slot_policy"] == "bow_phys_dps_only"
    assert bow_eval["ehp_delta_pct"] <= -20.0
    assert bow_eval["bow_phys_delta_pct"] >= 20.0
    assert bow_eval["mana_on_kill_bonus"] == 0.0
    assert bow_eval["recommend"] == "upgrade"

    # Bow: mana on kill / mana regen MUST give 0% bonus on bow!
    bow_mana_only = evaluate_item_text_upgrade(
        base,
        "아이템 종류: 활\n물리 피해 100% 증가\n",
        "아이템 종류: 활\n물리 피해 100% 증가\n처치 시 마나 30 획득\n마나 재생 속도 50% 증가\n",
    )
    assert bow_mana_only["slot_policy"] == "bow_phys_dps_only"
    assert bow_mana_only["mana_on_kill_bonus"] == 0.0
    assert bow_mana_only["combined_score_delta"] == 0.0
    assert bow_mana_only["recommend"] == "sidegrade"

    # Bow: arrow fork + additional arrow + skill level + attack speed -> big UPGRADE
    bow_fork_eval = evaluate_item_text_upgrade(
        base,
        "아이템 종류: 활\n물리 피해 100% 증가\n",
        "아이템 종류: 활\n물리 피해 110% 증가\n공격 속도 15% 증가\n모든 투사체 스킬의 레벨 +2\n화살 갈라짐\n추가 화살 발사 +1\n",
    )
    assert bow_fork_eval["slot_policy"] == "bow_phys_dps_only"
    assert bow_fork_eval["bow_phys_delta_pct"] > 80.0
    assert bow_fork_eval["recommend"] == "upgrade"

    # 2) Quiver: EHP drop ignored, DPS + ONLY mana_on_kill counts!
    quiver_cur = """아이템 종류: 화살통
최대 생명력 +120
번개 저항 +40%
"""
    quiver_cand = """아이템 종류: 화살통
공격에 25~50의 냉기 피해 추가
공격 속도 14% 증가
투사체 피해 35% 증가
모든 투사체 스킬의 레벨 +2
처치 시 마나 25 획득
"""
    q_eval = evaluate_item_text_upgrade(base, quiver_cur, quiver_cand)
    assert q_eval["slot"] == "quiver"
    assert q_eval["slot_policy"] == "quiver_dps_plus_mana_on_kill"
    assert q_eval["ehp_delta_pct"] < -15.0
    assert q_eval["dps_delta_pct"] > 30.0
    assert q_eval["mana_on_kill_bonus"] > 0.0
    assert q_eval["recommend"] == "upgrade"

    # Quiver: mana_on_kill tie-breaker works, but mana_regen / mana_leech give 0.0 bonus!
    q_mok_tie = evaluate_item_text_upgrade(
        base,
        "아이템 종류: 화살통\n투사체 피해 20% 증가\n",
        "아이템 종류: 화살통\n투사체 피해 20% 증가\n처치 시 마나 20 획득\n",
    )
    assert q_mok_tie["mana_on_kill_bonus"] >= 3.0
    assert q_mok_tie["recommend"] == "upgrade"

    q_regen_ignored = evaluate_item_text_upgrade(
        base,
        "아이템 종류: 화살통\n투사체 피해 20% 증가\n",
        "아이템 종류: 화살통\n투사체 피해 20% 증가\n마나 재생 속도 60% 증가\n공격 피해의 2%를 마나로 흡수\n",
    )
    assert q_regen_ignored["mana_on_kill_bonus"] == 0.0
    assert q_regen_ignored["recommend"] == "sidegrade"

    # 3) Same EHP drop on body_armour MUST be blocked as downgrade!
    armour_eval = evaluate_upgrade_delta(base, high_dps_low_ehp, slot="body_armour")
    assert armour_eval["slot"] == "body_armour"
    assert armour_eval["slot_policy"] == "defense_priority"
    assert armour_eval["recommend"] == "downgrade"


def test_dynamic_combat_balance_two_way_tradeoffs() -> None:
    from play_runtime.poe2_build_calculator import (
        CombatBalanceTracker,
        evaluate_upgrade_delta,
    )

    base = {
        "weapon_phys_min": 100, "weapon_phys_max": 140,
        "local_phys_inc_pct": 100.0, "increased_damage_pct": 180.0,
        "base_aps": 1.4, "crit_chance": 0.20, "crit_bonus_mult": 2.0,
        "life": 2000, "armour": 3000,
        "fire_res_pct": 75, "cold_res_pct": 75, "lightning_res_pct": 65,
    }
    # Case 1: Frequent deaths -> sacrifice -5% DPS for +25% EHP MUST be UPGRADE!
    tankier_cand = {
        **base,
        "increased_damage_pct": 166.0,  # ~-5% DPS
        "life": 2400,
        "lightning_res_pct": 75,        # >+25% EHP
    }
    res_def = evaluate_upgrade_delta(
        base, tankier_cand, slot="ring", recent_death_rate=0.40, hit_rate=0.5, clear_speed_norm=0.6
    )
    assert res_def["tradeoff_mode"] == "favor_ehp"
    assert res_def["ehp_weight"] >= 0.65
    assert res_def["dps_delta_pct"] < 0.0
    assert res_def["ehp_delta_pct"] > 20.0
    assert res_def["recommend"] == "upgrade"

    # Case 2: Zero deaths & slow clear -> sacrifice -8% EHP for +22% DPS MUST be UPGRADE!
    faster_cand = {
        **base,
        "increased_damage_pct": 242.0,  # ~+22% DPS
        "life": 1840,                   # ~-8% EHP
    }
    res_off = evaluate_upgrade_delta(
        base, faster_cand, slot="ring", recent_death_rate=0.0, hit_rate=0.0, clear_speed_norm=0.15
    )
    assert res_off["tradeoff_mode"] == "favor_dps"
    assert res_off["dps_weight"] >= 0.65
    assert res_off["ehp_delta_pct"] < -5.0
    assert res_off["dps_delta_pct"] > 18.0
    assert res_off["recommend"] == "upgrade"

    # Case 3: Online CombatBalanceTracker updates weights from live combat samples
    tracker = CombatBalanceTracker()
    snap_die = tracker.record_combat_sample(died=True, hp_drop=0.4, clear_speed_norm=0.6)
    assert snap_die["combat_samples"] == 1
    assert snap_die["ehp_weight"] > 0.60
    assert snap_die["tradeoff_mode"] == "favor_ehp"

    tracker2 = CombatBalanceTracker()
    for _ in range(5):
        snap_slow = tracker2.record_combat_sample(died=False, hp_drop=0.0, clear_speed_norm=0.15, currency_rate_norm=0.2)
    assert snap_slow["dps_weight"] >= 0.62
    assert snap_slow["tradeoff_mode"] == "favor_dps"


def test_high_tier_map_failure_three_way_strategy() -> None:
    from play_runtime.poe2_build_calculator import (
        calculate_build_metrics_tool,
        decide_high_tier_failure_strategy,
    )

    mid_build = {
        "weapon_phys_min": 140, "weapon_phys_max": 220,
        "local_phys_inc_pct": 140.0, "increased_damage_pct": 220.0,
        "more_damage_multipliers": [1.4, 1.3],
        "base_aps": 1.6, "crit_chance": 0.35, "crit_bonus_mult": 2.2,
        "life": 2400, "energy_shield": 500, "armour": 4500,
        "fire_res_pct": 75, "cold_res_pct": 75, "lightning_res_pct": 50,
    }
    # 1) No budget & no unspent passives -> lower_tier (atlas_loop_rl)
    s_lower = decide_high_tier_failure_strategy(
        mid_build, map_tier=12, deaths=2, clear_failed=True,
        clear_speed_norm=0.35, currency_exalt_budget=0.5, unspent_passives=0,
    )
    assert s_lower["strategy"] == "lower_tier"
    assert s_lower["target_axis"] == "atlas_loop_rl"
    assert s_lower["recommended_action"] == "step_down_tier"

    # 2) Has budget/passives + high deaths & uncapped lightning res -> raise_ehp
    s_ehp = decide_high_tier_failure_strategy(
        mid_build, map_tier=10, deaths=3, clear_failed=True,
        clear_speed_norm=0.60, currency_exalt_budget=15.0, unspent_passives=2,
    )
    assert s_ehp["strategy"] == "raise_ehp"
    assert s_ehp["target_axis"] == "build_research_rl"

    # 3) Has budget + capped resists + 0 deaths but slow clear speed -> raise_dps
    capped_tanky = {**mid_build, "lightning_res_pct": 75, "life": 3200, "armour": 8000}
    s_dps = decide_high_tier_failure_strategy(
        capped_tanky, map_tier=10, deaths=0, clear_failed=True,
        clear_speed_norm=0.25, currency_exalt_budget=20.0, unspent_passives=0,
    )
    assert s_dps["strategy"] == "raise_dps"
    assert s_dps["target_axis"] == "trade_craft_rl"

    # 4) Unified tool entry point exposes high_tier_strategy
    tool_out = calculate_build_metrics_tool({
        "stats": capped_tanky,
        "failure_context": {
            "map_tier": 10,
            "deaths": 0,
            "clear_failed": True,
            "clear_speed_norm": 0.25,
            "currency_exalt_budget": 20.0,
            "unspent_passives": 0,
        },
    })
    assert tool_out["high_tier_strategy"]["strategy"] == "raise_dps"


