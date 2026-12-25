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
