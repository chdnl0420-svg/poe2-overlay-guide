"""Precise Path of Exile 2 DPS & Survivability (EHP) Calculator Tool for AI & RL Axes."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _f(d: Dict[str, Any], key: str, default: float = 0.0) -> float:
    try:
        v = float(d.get(key, default))
        return v if math.isfinite(v) else float(default)
    except (TypeError, ValueError):
        return float(default)


def _pair_avg(d: Dict[str, Any], min_key: str, max_key: str, flat_key: Optional[str] = None) -> float:
    if min_key in d or max_key in d:
        lo = max(0.0, _f(d, min_key, 0.0))
        hi = max(lo, _f(d, max_key, lo))
        return 0.5 * (lo + hi)
    if flat_key and flat_key in d:
        return max(0.0, _f(d, flat_key, 0.0))
    return 0.0


def compute_poe2_dps(stats: Dict[str, Any]) -> Dict[str, Any]:
    """Compute PoE2 hit damage, effective APS, crit multiplier, and total effective DPS."""
    s = stats if isinstance(stats, dict) else {}

    # 1) Base flat damage (min/max average per type)
    phys = _pair_avg(s, "phys_min", "phys_max", "phys_flat")
    fire = _pair_avg(s, "fire_min", "fire_max", "fire_flat")
    cold = _pair_avg(s, "cold_min", "cold_max", "cold_flat")
    lightning = _pair_avg(s, "lightning_min", "lightning_max", "lightning_flat")
    chaos = _pair_avg(s, "chaos_min", "chaos_max", "chaos_flat")
    ele_raw = fire + cold + lightning

    # Extra damage gained (e.g., % of physical gained as extra elemental/chaos)
    extra_as_ele_pct = max(0.0, _f(s, "extra_damage_pct", 0.0))
    extra_ele = phys * (extra_as_ele_pct / 100.0)
    base_phys = phys
    base_ele = ele_raw + extra_ele
    base_chaos = chaos
    base_total = base_phys + base_ele + base_chaos

    # 2) Additive increased% x Multiplicative more%
    inc_pct = _f(s, "increased_damage_pct", 0.0)
    inc_mult = max(0.01, 1.0 + inc_pct / 100.0)

    more_list = s.get("more_damage_multipliers")
    more_mult = 1.0
    if isinstance(more_list, (list, tuple)):
        for m in more_list:
            try:
                mv = float(m)
                if math.isfinite(mv):
                    # Accept either percentage (e.g. 30 for 30% more) or factor (e.g. 1.30)
                    if mv > 3.0 or mv < -0.5:
                        more_mult *= max(0.01, 1.0 + mv / 100.0)
                    elif mv > 0.0:
                        more_mult *= mv
            except (TypeError, ValueError):
                continue

    # Skill damage effectiveness (default 1.0)
    dmg_eff = max(0.01, _f(s, "skill_damage_effectiveness", 1.0))

    # 3) Resistance & penetration vs target (boss default: 0 phys, 30% ele, 0% chaos unless specified)
    enemy_ele_res = _f(s, "enemy_res_pct", 30.0)
    pen_pct = max(0.0, _f(s, "penetration_pct", 0.0))
    eff_ele_res = max(-100.0, min(90.0, enemy_ele_res - pen_pct))
    ele_res_mult = 1.0 - eff_ele_res / 100.0

    enemy_phys_dr = max(0.0, min(90.0, _f(s, "enemy_phys_dr_pct", 0.0)))
    phys_res_mult = 1.0 - enemy_phys_dr / 100.0

    enemy_chaos_res = max(-100.0, min(90.0, _f(s, "enemy_chaos_res_pct", 0.0)))
    chaos_res_mult = 1.0 - enemy_chaos_res / 100.0

    scaled_phys = base_phys * dmg_eff * inc_mult * more_mult * phys_res_mult
    scaled_ele = base_ele * dmg_eff * inc_mult * more_mult * ele_res_mult
    scaled_chaos = base_chaos * dmg_eff * inc_mult * more_mult * chaos_res_mult
    non_crit_hit = scaled_phys + scaled_ele + scaled_chaos

    # 4) Crit expected multiplier: 1 + crit_chance * (crit_bonus_mult - 1)
    raw_crit = _f(s, "crit_chance", 0.05)
    crit_chance = max(0.0, min(1.0, raw_crit / 100.0 if raw_crit > 1.0 else raw_crit))
    # PoE2 default crit damage bonus is +100% (total 2.0x)
    crit_bonus_mult = max(1.0, _f(s, "crit_bonus_mult", 2.0))
    crit_multiplier = 1.0 + crit_chance * (crit_bonus_mult - 1.0)

    # 5) Accuracy / hit chance (0.05..1.0)
    raw_hit = _f(s, "hit_chance", 1.0)
    hit_chance = max(0.05, min(1.0, raw_hit / 100.0 if raw_hit > 1.0 else raw_hit))

    # 6) Effective attack/cast speed
    base_aps = max(0.1, _f(s, "base_aps", 1.2))
    inc_speed_pct = _f(s, "increased_speed_pct", 0.0)
    more_speed = max(0.1, _f(s, "more_speed_mult", 1.0))
    effective_aps = base_aps * max(0.1, 1.0 + inc_speed_pct / 100.0) * more_speed

    hit_damage = non_crit_hit * crit_multiplier
    total_dps = hit_damage * effective_aps * hit_chance

    return {
        "hit_damage": round(hit_damage, 2),
        "effective_aps": round(effective_aps, 4),
        "crit_multiplier": round(crit_multiplier, 4),
        "hit_chance": round(hit_chance, 4),
        "total_dps": round(total_dps, 2),
        "breakdown": {
            "base_total": round(base_total, 2),
            "inc_mult": round(inc_mult, 4),
            "more_mult": round(more_mult, 4),
            "ele_res_mult": round(ele_res_mult, 4),
            "phys_hit": round(scaled_phys * crit_multiplier, 2),
            "ele_hit": round(scaled_ele * crit_multiplier, 2),
            "chaos_hit": round(scaled_chaos * crit_multiplier, 2),
        },
    }


def compute_poe2_survivability(stats: Dict[str, Any]) -> Dict[str, Any]:
    """Compute PoE2 Effective HP (phys/ele/chaos/overall EHP), weakest resist, and recovery/sec."""
    s = stats if isinstance(stats, dict) else {}

    life = max(1.0, _f(s, "life", 1000.0))
    es = max(0.0, _f(s, "energy_shield", 0.0))
    mana_mom = max(0.0, _f(s, "mana_mom_pool", 0.0))
    raw_pool = life + es + mana_mom

    # 1) Physical mitigation: PoE2 armour formula armour / (armour + 10 * incoming_hit) + flat phys DR% (cap 90%)
    armour = max(0.0, _f(s, "armour", 0.0))
    incoming_hit = max(100.0, _f(s, "incoming_phys_hit", _f(s, "incoming_hit", 1000.0)))
    armour_dr = armour / (armour + 10.0 * incoming_hit) if armour > 0.0 else 0.0
    extra_phys_dr = max(0.0, _f(s, "phys_dr_pct", _f(s, "flat_phys_dr_pct", 0.0))) / 100.0
    total_phys_dr = min(0.90, max(0.0, armour_dr + extra_phys_dr))

    # Evasion & block avoidance multipliers (capped to prevent infinite EHP distortion)
    raw_ev = _f(s, "evasion_chance", 0.0)
    evasion = max(0.0, min(0.85, raw_ev / 100.0 if raw_ev > 1.0 else raw_ev))
    raw_blk = _f(s, "block_chance", 0.0)
    block = max(0.0, min(0.75, raw_blk / 100.0 if raw_blk > 1.0 else raw_blk))
    # Combine hit-avoidance conservatively (dampened by 0.65 so one-shot risk still weighs heavily)
    avoid_prob = 1.0 - (1.0 - evasion) * (1.0 - block)
    avoid_mult = 1.0 / max(0.25, 1.0 - avoid_prob * 0.65)

    phys_ehp = (raw_pool / max(0.10, 1.0 - total_phys_dr)) * avoid_mult

    # 2) Elemental resistances (fire, cold, lightning) with max_res cap (default 75%)
    max_res = max(50.0, min(90.0, _f(s, "max_res_pct", 75.0)))
    fire_res = max(-100.0, min(max_res, _f(s, "fire_res_pct", 0.0)))
    cold_res = max(-100.0, min(max_res, _f(s, "cold_res_pct", 0.0)))
    light_res = max(-100.0, min(max_res, _f(s, "lightning_res_pct", 0.0)))
    res_map = {"fire": fire_res, "cold": cold_res, "lightning": light_res}
    weakest_name = min(res_map, key=lambda k: res_map[k])
    weakest_val = res_map[weakest_name]
    ele_ehp = (raw_pool / max(0.10, 1.0 - weakest_val / 100.0)) * (1.0 + (avoid_mult - 1.0) * 0.5)

    # 3) Chaos resistance (cap 75% or max_chaos_res)
    max_chaos = max(50.0, min(90.0, _f(s, "max_chaos_res_pct", 75.0)))
    chaos_res = max(-100.0, min(max_chaos, _f(s, "chaos_res_pct", 0.0)))
    chaos_ehp = raw_pool / max(0.10, 1.0 - chaos_res / 100.0)

    # 4) Recovery per second (life regen + leech + flask, or direct recovery_per_sec)
    recovery_per_sec = (
        max(0.0, _f(s, "recovery_per_sec", 0.0))
        + max(0.0, _f(s, "life_regen_per_sec", 0.0))
        + max(0.0, _f(s, "leech_per_sec", 0.0))
        + max(0.0, _f(s, "flask_recovery_per_sec", 0.0))
    )
    # Sustained recovery bonus (up to +25% effective survivability weight)
    recovery_mult = 1.0 + min(0.25, recovery_per_sec / max(200.0, raw_pool) * 1.5)

    # Overall EHP weighted toward the weakest link (ele + phys + chaos)
    min_ehp = min(phys_ehp, ele_ehp, chaos_ehp)
    weighted_ehp = (0.45 * min_ehp + 0.30 * ele_ehp + 0.25 * phys_ehp) * recovery_mult

    return {
        "raw_pool": round(raw_pool, 1),
        "phys_ehp": round(phys_ehp, 1),
        "ele_ehp": round(ele_ehp, 1),
        "chaos_ehp": round(chaos_ehp, 1),
        "overall_ehp": round(weighted_ehp, 1),
        "weakest_resist": {"element": weakest_name, "value_pct": round(weakest_val, 1), "cap_pct": round(max_res, 1)},
        "phys_dr_pct": round(total_phys_dr * 100.0, 2),
        "avoid_mult": round(avoid_mult, 4),
        "recovery_per_sec": round(recovery_per_sec, 2),
    }


def evaluate_upgrade_delta(
    base_stats: Dict[str, Any],
    candidate_stats: Dict[str, Any],
    *,
    dps_weight: float = 0.55,
    ehp_weight: float = 0.45,
) -> Dict[str, Any]:
    """Compare before/after gear, passive, or crafting candidate on DPS & EHP."""
    base_dps = compute_poe2_dps(base_stats)
    cand_dps = compute_poe2_dps(candidate_stats)
    base_surv = compute_poe2_survivability(base_stats)
    cand_surv = compute_poe2_survivability(candidate_stats)

    b_dps = max(1e-6, float(base_dps["total_dps"]))
    c_dps = float(cand_dps["total_dps"])
    dps_delta_pct = round(((c_dps - b_dps) / b_dps) * 100.0, 2)

    b_ehp = max(1e-6, float(base_surv["overall_ehp"]))
    c_ehp = float(cand_surv["overall_ehp"])
    ehp_delta_pct = round(((c_ehp - b_ehp) / b_ehp) * 100.0, 2)

    combined = round(dps_weight * dps_delta_pct + ehp_weight * ehp_delta_pct, 2)
    # Hard safety guard: severe EHP loss (>15% drop) cannot be recommended as an upgrade
    if ehp_delta_pct <= -15.0:
        recommend = "downgrade"
    elif combined >= 3.0:
        recommend = "upgrade"
    elif combined <= -3.0:
        recommend = "downgrade"
    else:
        recommend = "sidegrade"

    return {
        "dps_delta_pct": dps_delta_pct,
        "ehp_delta_pct": ehp_delta_pct,
        "combined_score_delta": combined,
        "recommend": recommend,
        "before": {"total_dps": base_dps["total_dps"], "overall_ehp": base_surv["overall_ehp"]},
        "after": {"total_dps": cand_dps["total_dps"], "overall_ehp": cand_surv["overall_ehp"]},
    }


def diagnose_offense_vs_defense(
    stats: Dict[str, Any],
    *,
    recent_death_rate: float = 0.0,
    clear_speed_norm: float = 0.5,
) -> Dict[str, Any]:
    """Diagnose whether the build needs defense, offense, or is balanced."""
    dps_info = compute_poe2_dps(stats)
    surv_info = compute_poe2_survivability(stats)
    reasons: List[str] = []

    weak_res = float(surv_info["weakest_resist"]["value_pct"])
    weak_el = str(surv_info["weakest_resist"]["element"])
    overall_ehp = float(surv_info["overall_ehp"])
    total_dps = float(dps_info["total_dps"])

    def_pressure = 0.0
    off_pressure = 0.0

    if float(recent_death_rate) >= 0.25:
        def_pressure += 2.0
        reasons.append(f"recent_death_rate_high:{recent_death_rate:.2f}")
    if weak_res < 60.0:
        def_pressure += 1.5
        reasons.append(f"weak_resist:{weak_el}={weak_res:.0f}%")
    if overall_ehp < 4000.0:
        def_pressure += 1.0
        reasons.append(f"low_overall_ehp:{overall_ehp:.0f}")

    if float(clear_speed_norm) < 0.40:
        off_pressure += 1.5
        reasons.append(f"slow_clear_speed:{clear_speed_norm:.2f}")
    if total_dps < 2500.0:
        off_pressure += 1.0
        reasons.append(f"low_total_dps:{total_dps:.0f}")

    if def_pressure > off_pressure and def_pressure >= 1.0:
        verdict = "need_defense"
    elif off_pressure > def_pressure and off_pressure >= 1.0:
        verdict = "need_offense"
    else:
        verdict = "balanced"
        if not reasons:
            reasons.append("dps_and_ehp_balanced")

    return {
        "verdict": verdict,
        "reasons": reasons,
        "total_dps": dps_info["total_dps"],
        "overall_ehp": surv_info["overall_ehp"],
        "weakest_resist": surv_info["weakest_resist"],
    }


def calculate_build_metrics_tool(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Unified entry point for MCP & AI agents to evaluate DPS, EHP, upgrades, and defense/offense diagnosis."""
    args = arguments if isinstance(arguments, dict) else {}
    stats = args.get("stats") if isinstance(args.get("stats"), dict) else args
    dps = compute_poe2_dps(stats)
    surv = compute_poe2_survivability(stats)
    diag = diagnose_offense_vs_defense(
        stats,
        recent_death_rate=_f(args, "recent_death_rate", 0.0),
        clear_speed_norm=_f(args, "clear_speed_norm", 0.5),
    )
    out: Dict[str, Any] = {
        "dps": dps,
        "survivability": surv,
        "diagnosis": diag,
    }
    cand = args.get("candidate_stats")
    if isinstance(cand, dict):
        out["upgrade_evaluation"] = evaluate_upgrade_delta(stats, cand)
    return out
