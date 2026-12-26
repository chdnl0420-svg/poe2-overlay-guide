"""Precise Path of Exile 2 Full-Mod DPS & Survivability (EHP) Calculator Tool for AI & RL Axes.

Supports:
- Local weapon vs global flat/increased/speed/crit calculations
- Damage conversion (phys -> fire/cold/lightning/chaos with >100% normalization) & Gain as Extra
- Per-type & per-tag additive increased% x multiplicative more% + skill level (+N) scaling
- Enemy resistance, exposure, curse reduction, penetration, armour break
- Damage taken multipliers (shock, withered stacks, mark/vulnerability)
- Ailment DoT DPS (ignite, bleed, poison) + hit DPS + per-type breakdown
- Attributes (strength, dexterity, intelligence) & defensive local/global scaling, per-element max res
- Korean & English PoE2 Ctrl+C item / passive mod text parser (`parse_poe2_mods_text`, `evaluate_item_text_upgrade`)
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple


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


SKILL_PRESETS: Dict[str, Dict[str, Any]] = {
    "ice_shot": {
        "phys_to_cold_pct": 70.0,
        "skill_tags": ["attack", "projectile", "bow", "cold"],
    },
}


def _apply_skill_preset(stats: Dict[str, Any]) -> Dict[str, Any]:
    s = dict(stats) if isinstance(stats, dict) else {}
    preset_name = str(s.get("skill_preset") or "").strip().lower()
    if preset_name in SKILL_PRESETS:
        for k, v in SKILL_PRESETS[preset_name].items():
            if k not in s or s[k] is None:
                s[k] = v
    return s


def compute_poe2_dps(stats: Dict[str, Any]) -> Dict[str, Any]:
    """Compute PoE2 full-mod hit DPS, ailment DoT DPS, per-type DPS, and total effective DPS."""
    s = _apply_skill_preset(stats)

    # 1) Local weapon base damage + local weapon increased% vs global added flat damage
    local_phys_inc = max(-90.0, _f(s, "local_phys_inc_pct", 0.0))
    local_phys_mult = max(0.05, 1.0 + local_phys_inc / 100.0)

    wpn_phys = _pair_avg(s, "weapon_phys_min", "weapon_phys_max", "weapon_phys_flat")
    wpn_phys += _pair_avg(s, "local_phys_min", "local_phys_max", "local_phys_flat")
    if wpn_phys > 0.0:
        wpn_phys_after_local = wpn_phys * local_phys_mult
        added_phys = _pair_avg(s, "phys_min", "phys_max", "phys_flat") + _pair_avg(
            s, "added_phys_min", "added_phys_max", "added_phys_flat"
        )
    else:
        # Backward-compatible path: phys_min/max treated as weapon base if local_phys_inc_pct is provided
        base_p = _pair_avg(s, "phys_min", "phys_max", "phys_flat")
        wpn_phys_after_local = base_p * local_phys_mult
        added_phys = _pair_avg(s, "added_phys_min", "added_phys_max", "added_phys_flat")

    phys_pre = wpn_phys_after_local + added_phys
    fire_pre = (
        _pair_avg(s, "fire_min", "fire_max", "fire_flat")
        + _pair_avg(s, "local_fire_min", "local_fire_max", "local_fire_flat")
        + _pair_avg(s, "added_fire_min", "added_fire_max", "added_fire_flat")
    )
    cold_pre = (
        _pair_avg(s, "cold_min", "cold_max", "cold_flat")
        + _pair_avg(s, "local_cold_min", "local_cold_max", "local_cold_flat")
        + _pair_avg(s, "added_cold_min", "added_cold_max", "added_cold_flat")
    )
    light_pre = (
        _pair_avg(s, "lightning_min", "lightning_max", "lightning_flat")
        + _pair_avg(s, "local_lightning_min", "local_lightning_max", "local_lightning_flat")
        + _pair_avg(s, "added_lightning_min", "added_lightning_max", "added_lightning_flat")
    )
    chaos_pre = (
        _pair_avg(s, "chaos_min", "chaos_max", "chaos_flat")
        + _pair_avg(s, "local_chaos_min", "local_chaos_max", "local_chaos_flat")
        + _pair_avg(s, "added_chaos_min", "added_chaos_max", "added_chaos_flat")
    )

    # 2) Physical Damage Conversion (PoE2: sum > 100% normalized proportionally)
    c_fire = max(0.0, _f(s, "phys_to_fire_pct", 0.0))
    c_cold = max(0.0, _f(s, "phys_to_cold_pct", 0.0))
    c_light = max(0.0, _f(s, "phys_to_lightning_pct", 0.0))
    c_chaos = max(0.0, _f(s, "phys_to_chaos_pct", 0.0))
    c_sum = c_fire + c_cold + c_light + c_chaos
    if c_sum > 100.0:
        scale = 100.0 / c_sum
        c_fire *= scale
        c_cold *= scale
        c_light *= scale
        c_chaos *= scale
        c_sum = 100.0

    conv_fire = phys_pre * (c_fire / 100.0)
    conv_cold = phys_pre * (c_cold / 100.0)
    conv_light = phys_pre * (c_light / 100.0)
    conv_chaos = phys_pre * (c_chaos / 100.0)
    rem_phys = phys_pre * max(0.0, 1.0 - c_sum / 100.0)

    # 3) Gain as Extra Damage (calculated from pre-conversion base)
    # Legacy extra_damage_pct adds physical as extra elemental (cold bucket by default)
    legacy_extra_pct = max(0.0, _f(s, "extra_damage_pct", 0.0))
    pre_ele_and_phys = phys_pre + fire_pre + cold_pre + light_pre
    extra_fire = pre_ele_and_phys * (max(0.0, _f(s, "gain_extra_fire_pct", 0.0)) / 100.0)
    extra_cold = (
        pre_ele_and_phys * (max(0.0, _f(s, "gain_extra_cold_pct", 0.0)) / 100.0)
        + phys_pre * (legacy_extra_pct / 100.0)
    )
    extra_light = pre_ele_and_phys * (max(0.0, _f(s, "gain_extra_lightning_pct", 0.0)) / 100.0)
    extra_chaos = pre_ele_and_phys * (max(0.0, _f(s, "gain_extra_chaos_pct", 0.0)) / 100.0)

    base_phys = rem_phys
    base_fire = fire_pre + conv_fire + extra_fire
    base_cold = cold_pre + conv_cold + extra_cold
    base_light = light_pre + conv_light + extra_light
    base_chaos = chaos_pre + conv_chaos + extra_chaos
    base_total = base_phys + base_fire + base_cold + base_light + base_chaos

    # 4) Skill tags & per-type additive Increased%
    raw_tags = s.get("skill_tags")
    tags = {str(t).strip().lower() for t in raw_tags} if isinstance(raw_tags, (list, tuple, set)) else None

    def _tag_inc(tag_name: str, key: str) -> float:
        if tags is None or tag_name in tags:
            return _f(s, key, 0.0)
        return 0.0

    shared_inc = (
        _f(s, "increased_damage_pct", 0.0)
        + _tag_inc("attack", "inc_attack_pct")
        + _tag_inc("spell", "inc_spell_pct")
        + _tag_inc("projectile", "inc_projectile_pct")
        + _tag_inc("melee", "inc_melee_pct")
        + _tag_inc("area", "inc_area_pct")
        + _tag_inc("bow", "inc_bow_pct")
    )
    inc_ele = _f(s, "inc_elemental_pct", 0.0)
    inc_phys_mult = max(0.01, 1.0 + (shared_inc + _f(s, "inc_phys_pct", 0.0)) / 100.0)
    inc_fire_mult = max(0.01, 1.0 + (shared_inc + inc_ele + _f(s, "inc_fire_pct", 0.0)) / 100.0)
    inc_cold_mult = max(0.01, 1.0 + (shared_inc + inc_ele + _f(s, "inc_cold_pct", 0.0)) / 100.0)
    inc_light_mult = max(0.01, 1.0 + (shared_inc + inc_ele + _f(s, "inc_lightning_pct", 0.0)) / 100.0)
    inc_chaos_mult = max(0.01, 1.0 + (shared_inc + _f(s, "inc_chaos_pct", 0.0)) / 100.0)

    # 5) Multiplicative More% + Skill Level (+N -> ~12% more per level)
    more_list = s.get("more_damage_multipliers")
    more_mult = 1.0
    if isinstance(more_list, (list, tuple)):
        for m in more_list:
            try:
                mv = float(m)
                if math.isfinite(mv):
                    if mv > 3.0 or mv < -0.5:
                        more_mult *= max(0.01, 1.0 + mv / 100.0)
                    elif mv > 0.0:
                        more_mult *= mv
            except (TypeError, ValueError):
                continue

    skill_lvl_bonus = _f(s, "skill_level_bonus", 0.0)
    skill_level_mult = 1.12 ** skill_lvl_bonus if skill_lvl_bonus != 0.0 else 1.0
    dmg_eff = max(0.01, _f(s, "skill_damage_effectiveness", 1.0))
    total_more = more_mult * skill_level_mult * dmg_eff

    # 6) Enemy resistances, exposure, curse reduction, penetration, armour break
    default_ele_res = _f(s, "enemy_res_pct", 30.0)
    global_exp = max(0.0, _f(s, "exposure_pct", 0.0))
    global_curse = max(0.0, _f(s, "curse_res_reduction_pct", 0.0))
    global_pen = max(0.0, _f(s, "penetration_pct", 0.0))

    def _ele_res_mult(res_key: str, exp_key: str, pen_key: str) -> float:
        base_r = _f(s, res_key, default_ele_res)
        eff_r = base_r - (global_exp + max(0.0, _f(s, exp_key, 0.0))) - global_curse - (
            global_pen + max(0.0, _f(s, pen_key, 0.0))
        )
        eff_r = max(-100.0, min(90.0, eff_r))
        return 1.0 - eff_r / 100.0

    fire_res_mult = _ele_res_mult("enemy_fire_res_pct", "fire_exposure_pct", "fire_penetration_pct")
    cold_res_mult = _ele_res_mult("enemy_cold_res_pct", "cold_exposure_pct", "cold_penetration_pct")
    light_res_mult = _ele_res_mult("enemy_lightning_res_pct", "lightning_exposure_pct", "lightning_penetration_pct")

    enemy_chaos_res = _f(s, "enemy_chaos_res_pct", 0.0) - max(0.0, _f(s, "chaos_curse_reduction_pct", 0.0))
    chaos_res_mult = 1.0 - max(-100.0, min(90.0, enemy_chaos_res)) / 100.0

    armour_break_pct = max(0.0, min(100.0, _f(s, "armour_break_pct", 0.0)))
    enemy_phys_dr = max(0.0, min(90.0, _f(s, "enemy_phys_dr_pct", 0.0))) * (1.0 - armour_break_pct / 100.0)
    # Full armour break (100%) grants +20% physical damage taken in PoE2
    full_break_bonus = 1.20 if armour_break_pct >= 99.9 else 1.0
    phys_res_mult = (1.0 - enemy_phys_dr / 100.0) * full_break_bonus

    # 7) Damage taken debuffs (Shock, Withered, Mark/Vulnerability)
    shock_pct = max(0.0, min(100.0, _f(s, "shock_effect_pct", 0.0)))
    dmg_taken_pct = _f(s, "increased_damage_taken_pct", 0.0)
    all_taken_mult = max(0.1, 1.0 + (shock_pct + dmg_taken_pct) / 100.0)
    withered_stacks = max(0.0, min(10.0, _f(s, "withered_stacks", 0.0)))
    chaos_taken_mult = max(0.1, 1.0 + (shock_pct + dmg_taken_pct + withered_stacks * 5.0) / 100.0)

    scaled_phys = base_phys * inc_phys_mult * total_more * phys_res_mult * all_taken_mult
    scaled_fire = base_fire * inc_fire_mult * total_more * fire_res_mult * all_taken_mult
    scaled_cold = base_cold * inc_cold_mult * total_more * cold_res_mult * all_taken_mult
    scaled_light = base_light * inc_light_mult * total_more * light_res_mult * all_taken_mult
    scaled_chaos = base_chaos * inc_chaos_mult * total_more * chaos_res_mult * chaos_taken_mult
    non_crit_hit = scaled_phys + scaled_fire + scaled_cold + scaled_light + scaled_chaos

    # 8) Crit chance (local x global increased%) & Crit damage bonus multiplier
    raw_crit = _f(s, "crit_chance", _f(s, "weapon_base_crit", 0.05))
    base_crit = max(0.0, min(1.0, raw_crit / 100.0 if raw_crit > 1.0 else raw_crit))
    local_crit_mult = max(0.1, 1.0 + _f(s, "local_crit_inc_pct", 0.0) / 100.0)
    global_crit_mult = max(0.1, 1.0 + _f(s, "inc_crit_chance_pct", 0.0) / 100.0)
    eff_crit_chance = max(0.0, min(1.0, base_crit * local_crit_mult * global_crit_mult))

    crit_bonus_mult = max(1.0, _f(s, "crit_bonus_mult", 2.0) + _f(s, "crit_damage_bonus_pct", 0.0) / 100.0)
    crit_multiplier = 1.0 + eff_crit_chance * (crit_bonus_mult - 1.0)

    # 9) Accuracy / hit chance (Dexterity adds mild accuracy resilience when hit_chance < 1)
    raw_hit = _f(s, "hit_chance", 1.0)
    hit_chance = max(0.05, min(1.0, raw_hit / 100.0 if raw_hit > 1.0 else raw_hit))
    dex = max(0.0, _f(s, "dexterity", 0.0))
    if hit_chance < 1.0 and dex > 0.0:
        hit_chance = min(1.0, hit_chance + min(0.05, dex * 0.00015))

    # 10) Attack / Cast speed (weapon local speed x global increased% x more)
    base_aps = max(0.1, _f(s, "base_aps", _f(s, "weapon_base_aps", 1.2)))
    local_aps_mult = max(0.1, 1.0 + _f(s, "local_aps_inc_pct", 0.0) / 100.0)
    inc_speed_pct = _f(s, "increased_speed_pct", 0.0) + _f(s, "inc_attack_speed_pct", 0.0) + _f(s, "inc_cast_speed_pct", 0.0)
    more_speed = max(0.1, _f(s, "more_speed_mult", 1.0))
    effective_aps = base_aps * local_aps_mult * max(0.1, 1.0 + inc_speed_pct / 100.0) * more_speed

    hits_per_action = max(0.1, _f(s, "hits_per_action", 1.0))
    hit_damage = non_crit_hit * crit_multiplier
    hit_dps = hit_damage * effective_aps * hit_chance * hits_per_action

    # 11) Ailment DoT DPS (Ignite, Bleed, Poison)
    inc_ailment_mult = max(0.1, 1.0 + _f(s, "inc_ailment_pct", 0.0) / 100.0)
    raw_ignite = _f(s, "ignite_chance", 0.0)
    ignite_chance = max(0.0, min(1.0, raw_ignite / 100.0 if raw_ignite > 1.0 else raw_ignite))
    ignite_dps = (scaled_fire * crit_multiplier) * 0.20 * ignite_chance * inc_ailment_mult if ignite_chance > 0.0 else 0.0

    raw_bleed = _f(s, "bleed_chance", 0.0)
    bleed_chance = max(0.0, min(1.0, raw_bleed / 100.0 if raw_bleed > 1.0 else raw_bleed))
    bleed_dps = (scaled_phys * crit_multiplier) * 0.15 * bleed_chance * inc_ailment_mult if bleed_chance > 0.0 else 0.0

    raw_poison = _f(s, "poison_chance", 0.0)
    poison_chance = max(0.0, min(1.0, raw_poison / 100.0 if raw_poison > 1.0 else raw_poison))
    poison_stacks = max(1.0, _f(s, "max_poison_stacks", 1.0))
    poison_dps = (
        ((scaled_phys + scaled_chaos) * crit_multiplier) * 0.20 * poison_chance * poison_stacks * inc_ailment_mult
        if poison_chance > 0.0
        else 0.0
    )

    ailment_dps = ignite_dps + bleed_dps + poison_dps
    total_dps = hit_dps + ailment_dps

    dps_scale = effective_aps * hit_chance * hits_per_action * crit_multiplier
    return {
        "hit_damage": round(hit_damage, 2),
        "effective_aps": round(effective_aps, 4),
        "crit_chance": round(eff_crit_chance, 4),
        "crit_multiplier": round(crit_multiplier, 4),
        "hit_chance": round(hit_chance, 4),
        "hit_dps": round(hit_dps, 2),
        "ailment_dps": round(ailment_dps, 2),
        "total_dps": round(total_dps, 2),
        "per_type_dps": {
            "phys": round(scaled_phys * dps_scale + bleed_dps, 2),
            "fire": round(scaled_fire * dps_scale + ignite_dps, 2),
            "cold": round(scaled_cold * dps_scale, 2),
            "lightning": round(scaled_light * dps_scale, 2),
            "chaos": round(scaled_chaos * dps_scale + poison_dps, 2),
        },
        "ailment_breakdown": {
            "ignite_dps": round(ignite_dps, 2),
            "bleed_dps": round(bleed_dps, 2),
            "poison_dps": round(poison_dps, 2),
        },
        "breakdown": {
            "base_total": round(base_total, 2),
            "inc_mult": round(max(0.01, 1.0 + shared_inc / 100.0), 4),
            "more_mult": round(more_mult, 4),
            "skill_level_mult": round(skill_level_mult, 4),
            "ele_res_mult": round((fire_res_mult + cold_res_mult + light_res_mult) / 3.0, 4),
            "all_taken_mult": round(all_taken_mult, 4),
            "phys_hit": round(scaled_phys * crit_multiplier, 2),
            "ele_hit": round((scaled_fire + scaled_cold + scaled_light) * crit_multiplier, 2),
            "chaos_hit": round(scaled_chaos * crit_multiplier, 2),
        },
    }


def compute_poe2_survivability(stats: Dict[str, Any]) -> Dict[str, Any]:
    """Compute PoE2 Effective HP (phys/ele/chaos/overall EHP) with attributes, local/global% defense, and per-element caps."""
    s = stats if isinstance(stats, dict) else {}

    # Attributes contribution (PoE2: 1 Str = +2 Life, 1 Int = +2 Mana)
    strength = max(0.0, _f(s, "strength", 0.0))
    dexterity = max(0.0, _f(s, "dexterity", 0.0))
    intelligence = max(0.0, _f(s, "intelligence", 0.0))

    base_life = max(1.0, _f(s, "life", 1000.0) + strength * 2.0)
    life = base_life * max(0.1, 1.0 + _f(s, "inc_life_pct", 0.0) / 100.0)

    base_es = max(0.0, _f(s, "energy_shield", 0.0)) * max(0.1, 1.0 + _f(s, "local_es_inc_pct", 0.0) / 100.0)
    es = base_es * max(0.1, 1.0 + (_f(s, "inc_es_pct", 0.0) + intelligence * 0.1) / 100.0)

    mana_mom = max(0.0, _f(s, "mana_mom_pool", 0.0))
    if mana_mom > 0.0 and intelligence > 0.0:
        mana_mom += intelligence * 2.0
    raw_pool = life + es + mana_mom

    # 1) Physical mitigation: PoE2 armour formula armour / (armour + 10 * incoming_hit) + flat phys DR% (cap 90%)
    base_armour = max(0.0, _f(s, "armour", 0.0)) * max(0.1, 1.0 + _f(s, "local_armour_inc_pct", 0.0) / 100.0)
    armour = base_armour * max(0.1, 1.0 + _f(s, "inc_armour_pct", 0.0) / 100.0)
    incoming_hit = max(100.0, _f(s, "incoming_phys_hit", _f(s, "incoming_hit", 1000.0)))
    armour_dr = armour / (armour + 10.0 * incoming_hit) if armour > 0.0 else 0.0
    extra_phys_dr = max(0.0, _f(s, "phys_dr_pct", _f(s, "flat_phys_dr_pct", 0.0))) / 100.0
    total_phys_dr = min(0.90, max(0.0, armour_dr + extra_phys_dr))

    # Evasion (rating or direct chance) & block avoidance
    raw_ev = _f(s, "evasion_chance", 0.0)
    evasion = max(0.0, min(0.85, raw_ev / 100.0 if raw_ev > 1.0 else raw_ev))
    ev_rating = max(0.0, _f(s, "evasion_rating", 0.0)) * max(0.1, 1.0 + _f(s, "local_evasion_inc_pct", 0.0) / 100.0)
    ev_rating *= max(0.1, 1.0 + (_f(s, "inc_evasion_pct", 0.0) + dexterity * 0.1) / 100.0)
    if evasion == 0.0 and ev_rating > 0.0:
        # PoE2 approximate evasion chance vs endgame monster accuracy (~3000)
        evasion = min(0.85, ev_rating / (ev_rating + 4500.0))

    raw_blk = _f(s, "block_chance", 0.0)
    block = max(0.0, min(0.75, raw_blk / 100.0 if raw_blk > 1.0 else raw_blk))
    avoid_prob = 1.0 - (1.0 - evasion) * (1.0 - block)
    avoid_mult = 1.0 / max(0.25, 1.0 - avoid_prob * 0.65)

    phys_ehp = (raw_pool / max(0.10, 1.0 - total_phys_dr)) * avoid_mult

    # 2) Per-element max resistances (fire, cold, lightning)
    default_max_res = max(50.0, min(90.0, _f(s, "max_res_pct", 75.0)))
    max_fire = max(50.0, min(90.0, _f(s, "max_fire_res_pct", default_max_res)))
    max_cold = max(50.0, min(90.0, _f(s, "max_cold_res_pct", default_max_res)))
    max_light = max(50.0, min(90.0, _f(s, "max_lightning_res_pct", default_max_res)))

    all_ele_bonus = _f(s, "all_ele_res_pct", 0.0)
    fire_res = max(-100.0, min(max_fire, _f(s, "fire_res_pct", 0.0) + all_ele_bonus))
    cold_res = max(-100.0, min(max_cold, _f(s, "cold_res_pct", 0.0) + all_ele_bonus))
    light_res = max(-100.0, min(max_light, _f(s, "lightning_res_pct", 0.0) + all_ele_bonus))
    res_map = {"fire": (fire_res, max_fire), "cold": (cold_res, max_cold), "lightning": (light_res, max_light)}
    weakest_name = min(res_map, key=lambda k: res_map[k][0])
    weakest_val, weakest_cap = res_map[weakest_name]
    ele_ehp = (raw_pool / max(0.10, 1.0 - weakest_val / 100.0)) * (1.0 + (avoid_mult - 1.0) * 0.5)

    # 3) Chaos resistance
    max_chaos = max(50.0, min(90.0, _f(s, "max_chaos_res_pct", 75.0)))
    chaos_res = max(-100.0, min(max_chaos, _f(s, "chaos_res_pct", 0.0)))
    chaos_ehp = raw_pool / max(0.10, 1.0 - chaos_res / 100.0)

    # 4) Recovery per second (regen + leech + flask)
    recovery_per_sec = (
        max(0.0, _f(s, "recovery_per_sec", 0.0))
        + max(0.0, _f(s, "life_regen_per_sec", 0.0))
        + max(0.0, _f(s, "leech_per_sec", 0.0))
        + max(0.0, _f(s, "flask_recovery_per_sec", 0.0))
    )
    recovery_mult = 1.0 + min(0.25, recovery_per_sec / max(200.0, raw_pool) * 1.5)

    min_ehp = min(phys_ehp, ele_ehp, chaos_ehp)
    weighted_ehp = (0.45 * min_ehp + 0.30 * ele_ehp + 0.25 * phys_ehp) * recovery_mult

    return {
        "raw_pool": round(raw_pool, 1),
        "phys_ehp": round(phys_ehp, 1),
        "ele_ehp": round(ele_ehp, 1),
        "chaos_ehp": round(chaos_ehp, 1),
        "overall_ehp": round(weighted_ehp, 1),
        "weakest_resist": {"element": weakest_name, "value_pct": round(weakest_val, 1), "cap_pct": round(weakest_cap, 1)},
        "phys_dr_pct": round(total_phys_dr * 100.0, 2),
        "avoid_mult": round(avoid_mult, 4),
        "recovery_per_sec": round(recovery_per_sec, 2),
        "movement_speed_pct": round(_f(s, "movement_speed_pct", 0.0), 1),
    }


DPS_ONLY_SLOTS = frozenset({"bow", "quiver"})
ARMOUR_SLOTS = frozenset({"body_armour", "helmet", "gloves", "boots", "belt", "shield"})
JEWELLERY_SLOTS = frozenset({"ring", "amulet"})

_SLOT_ALIASES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("quiver", ("화살통", "quiver")),
    ("bow", ("장궁", "단궁", "활", "bow")),
    ("body_armour", ("갑옷", "가슴 방어구", "body armour", "body_armour", "chest")),
    ("helmet", ("투구", "helmet")),
    ("gloves", ("장갑", "gloves")),
    ("boots", ("장화", "신발", "boots")),
    ("belt", ("허리띠", "벨트", "belt")),
    ("shield", ("방패", "shield")),
    ("ring", ("반지", "ring")),
    ("amulet", ("목걸이", "amulet")),
)


def detect_item_slot(text: str = "", explicit_slot: Optional[str] = None) -> str:
    """Detect item equipment slot (bow/quiver/armour/jewellery/general) from explicit hint or Ctrl+C text."""
    if isinstance(explicit_slot, str) and explicit_slot.strip():
        low = explicit_slot.strip().lower()
        for canonical, aliases in _SLOT_ALIASES:
            if low == canonical or any(a in low for a in aliases):
                return canonical
        return low
    if isinstance(text, str) and text.strip():
        lines = text.splitlines()[:8]
        header_lines = [ln for ln in lines if "아이템 종류:" in ln or "item class:" in ln.lower()]
        search_targets = header_lines if header_lines else lines[:4]
        joined = "\n".join(search_targets).lower()
        for canonical, aliases in _SLOT_ALIASES:
            if any(a in joined for a in aliases):
                return canonical
    return "general"


def _mana_on_kill_score(stats: Dict[str, Any]) -> float:
    """Quiver-only auxiliary score: ONLY Mana Gained on Kill (regen/leech excluded)."""
    s = stats if isinstance(stats, dict) else {}
    return max(0.0, _f(s, "mana_on_kill", 0.0)) * 0.20


def _bow_projectile_utility_mult(stats: Dict[str, Any]) -> float:
    """Bow-specific clear/overlap multiplier from fork, additional arrows, and chains."""
    s = stats if isinstance(stats, dict) else {}
    add_arrows = max(0.0, _f(s, "additional_arrows", 0.0))
    fork = 1.0 if _f(s, "projectile_fork", 0.0) > 0.0 else 0.0
    chains = max(0.0, _f(s, "projectile_chains", 0.0))
    return (1.0 + add_arrows * 0.18) * (1.0 + fork * 0.22) * (1.0 + chains * 0.12)


def _bow_phys_effective_dps(stats: Dict[str, Any]) -> float:
    """Ultimate Ice Shot effective DPS for bows: full Ice Shot DPS (phys->cold, APS, skill level, crit) x arrow fork/additional/chain."""
    s = _apply_skill_preset(stats)
    if "phys_to_cold_pct" not in s and "skill_preset" not in s:
        s["phys_to_cold_pct"] = 70.0
    full_dps = compute_poe2_dps(s)
    return float(full_dps["total_dps"]) * _bow_projectile_utility_mult(s)


def compute_dynamic_balance_weights(
    *,
    recent_death_rate: float = 0.0,
    hit_rate: float = 0.0,
    clear_speed_norm: float = 0.5,
    currency_rate_norm: float = 0.5,
    slot: str = "general",
) -> Dict[str, Any]:
    """Dynamically learn/adjust DPS vs EHP weights (sum=1.0, range 0.20..0.80) from live combat metrics."""
    dr = max(0.0, min(1.0, float(recent_death_rate)))
    hr = max(0.0, min(1.0, float(hit_rate)))
    cs = max(0.0, min(1.0, float(clear_speed_norm)))
    cr = max(0.0, min(1.0, float(currency_rate_norm)))

    # Base prior by slot
    ehp_w = 0.55 if slot in ARMOUR_SLOTS else 0.45
    # High deaths / frequent hits shift weight strongly toward EHP
    ehp_w += 0.40 * min(1.0, dr * 2.0) + 0.12 * hr
    # Safe combat (low deaths) with slow clear speed or low currency shifts weight toward DPS
    if dr <= 0.08:
        if cs < 0.5:
            ehp_w -= 0.45 * (0.5 - cs)
        if cr < 0.4:
            ehp_w -= 0.15 * (0.4 - cr)

    ehp_w = round(max(0.20, min(0.80, ehp_w)), 3)
    dps_w = round(1.0 - ehp_w, 3)
    if ehp_w >= 0.60:
        mode = "favor_ehp"
    elif dps_w >= 0.62:
        mode = "favor_dps"
    else:
        mode = "balanced"
    return {
        "dps_weight": dps_w,
        "ehp_weight": ehp_w,
        "tradeoff_mode": mode,
    }


class CombatBalanceTracker:
    """Online EMA tracker that updates DPS vs EHP balance weights from live combat outcomes."""

    def __init__(self, alpha: float = 0.20) -> None:
        self.alpha = max(0.05, min(0.8, float(alpha)))
        self.combat_samples = 0
        self.ema_death_rate = 0.0
        self.ema_hit_rate = 0.0
        self.ema_clear_speed = 0.5
        self.ema_currency_rate = 0.5

    def record_combat_sample(
        self,
        *,
        died: bool = False,
        hp_drop: float = 0.0,
        clear_speed_norm: float = 0.5,
        currency_rate_norm: float = 0.5,
    ) -> Dict[str, Any]:
        self.combat_samples += 1
        a = 1.0 if self.combat_samples == 1 else self.alpha
        d_val = 1.0 if died else 0.0
        h_val = 1.0 if float(hp_drop) >= 0.08 else max(0.0, min(1.0, float(hp_drop) * 5.0))
        cs = max(0.0, min(1.0, float(clear_speed_norm)))
        cr = max(0.0, min(1.0, float(currency_rate_norm)))
        self.ema_death_rate = (1.0 - a) * self.ema_death_rate + a * d_val
        self.ema_hit_rate = (1.0 - a) * self.ema_hit_rate + a * h_val
        self.ema_clear_speed = (1.0 - a) * self.ema_clear_speed + a * cs
        self.ema_currency_rate = (1.0 - a) * self.ema_currency_rate + a * cr
        return self.snapshot()

    def snapshot(self, *, slot: str = "general") -> Dict[str, Any]:
        w = compute_dynamic_balance_weights(
            recent_death_rate=self.ema_death_rate,
            hit_rate=self.ema_hit_rate,
            clear_speed_norm=self.ema_clear_speed,
            currency_rate_norm=self.ema_currency_rate,
            slot=slot,
        )
        return {
            "tool_ready": True,
            "tool_name": "calculate_build_metrics",
            "combat_samples": self.combat_samples,
            "dps_weight": w["dps_weight"],
            "ehp_weight": w["ehp_weight"],
            "tradeoff_mode": w["tradeoff_mode"],
            "ema_death_rate": round(self.ema_death_rate, 4),
            "ema_hit_rate": round(self.ema_hit_rate, 4),
            "ema_clear_speed": round(self.ema_clear_speed, 4),
        }


def evaluate_upgrade_delta(
    base_stats: Dict[str, Any],
    candidate_stats: Dict[str, Any],
    *,
    dps_weight: Optional[float] = None,
    ehp_weight: Optional[float] = None,
    slot: Optional[str] = None,
    recent_death_rate: float = 0.0,
    hit_rate: float = 0.0,
    clear_speed_norm: float = 0.5,
    currency_rate_norm: float = 0.5,
) -> Dict[str, Any]:
    """Compare before/after gear, passive, or crafting candidate on DPS & EHP with slot-specific & live-combat dynamic balance rules.

    - bow: ultimate Ice Shot effective DPS + arrow fork/additional/chain ONLY (`slot_policy="bow_phys_dps_only"`, EHP 0%, mana 0%).
    - quiver: Ice Shot DPS + Mana Gained on Kill ONLY (`slot_policy="quiver_dps_plus_mana_on_kill"`, EHP 0%, mana regen/leech 0%).
    - armour / jewellery / passive / general: live combat dynamic balance (`dps_weight + ehp_weight = 1.0`, allowing two-way DPS<->EHP tradeoffs).
    """
    resolved_slot = detect_item_slot("", slot)
    if resolved_slot == "bow":
        eff_dps_w = 1.0 if dps_weight is None else float(dps_weight)
        eff_ehp_w = 0.0 if ehp_weight is None else float(ehp_weight)
        slot_policy = "bow_phys_dps_only"
        tradeoff_mode = "bow_dps_only"
    elif resolved_slot == "quiver":
        eff_dps_w = 1.0 if dps_weight is None else float(dps_weight)
        eff_ehp_w = 0.0 if ehp_weight is None else float(ehp_weight)
        slot_policy = "quiver_dps_plus_mana_on_kill"
        tradeoff_mode = "quiver_dps_mana_on_kill"
    else:
        dyn = compute_dynamic_balance_weights(
            recent_death_rate=recent_death_rate,
            hit_rate=hit_rate,
            clear_speed_norm=clear_speed_norm,
            currency_rate_norm=currency_rate_norm,
            slot=resolved_slot,
        )
        eff_dps_w = dyn["dps_weight"] if dps_weight is None else float(dps_weight)
        eff_ehp_w = dyn["ehp_weight"] if ehp_weight is None else float(ehp_weight)
        slot_policy = "defense_priority" if resolved_slot in ARMOUR_SLOTS else "dynamic_balance"
        tradeoff_mode = dyn["tradeoff_mode"]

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

    mana_on_kill_bonus = 0.0
    bow_phys_delta_pct = None
    if slot_policy == "bow_phys_dps_only":
        b_bow = max(1e-6, _bow_phys_effective_dps(base_stats))
        c_bow = _bow_phys_effective_dps(candidate_stats)
        bow_phys_delta_pct = round(((c_bow - b_bow) / b_bow) * 100.0, 2)
        combined = round(eff_dps_w * bow_phys_delta_pct, 2)
        if combined >= 1.5:
            recommend = "upgrade"
        elif combined <= -1.5:
            recommend = "downgrade"
        else:
            recommend = "sidegrade"
    elif slot_policy == "quiver_dps_plus_mana_on_kill":
        raw_mok_delta = _mana_on_kill_score(candidate_stats) - _mana_on_kill_score(base_stats)
        mana_on_kill_bonus = round(max(-3.0, min(4.0, raw_mok_delta)), 2)
        combined = round(eff_dps_w * dps_delta_pct + mana_on_kill_bonus, 2)
        if dps_delta_pct <= -5.0:
            recommend = "downgrade"
        elif combined >= 1.5:
            recommend = "upgrade"
        elif combined <= -1.5:
            recommend = "downgrade"
        else:
            recommend = "sidegrade"
    else:
        combined = round(eff_dps_w * dps_delta_pct + eff_ehp_w * ehp_delta_pct, 2)
        # Allow flexible two-way DPS<->EHP tradeoffs; only hard-block catastrophic EHP collapse
        ehp_collapse_limit = -25.0 if tradeoff_mode == "favor_dps" else -15.0
        if ehp_delta_pct <= ehp_collapse_limit:
            recommend = "downgrade"
        elif combined >= 3.0:
            recommend = "upgrade"
        elif combined <= -3.0:
            recommend = "downgrade"
        else:
            recommend = "sidegrade"

    out = {
        "slot": resolved_slot,
        "slot_policy": slot_policy,
        "tradeoff_mode": tradeoff_mode,
        "dps_weight": round(eff_dps_w, 3),
        "ehp_weight": round(eff_ehp_w, 3),
        "dps_delta_pct": dps_delta_pct,
        "ehp_delta_pct": ehp_delta_pct,
        "mana_on_kill_bonus": mana_on_kill_bonus,
        "combined_score_delta": combined,
        "recommend": recommend,
        "before": {"total_dps": base_dps["total_dps"], "overall_ehp": base_surv["overall_ehp"]},
        "after": {"total_dps": cand_dps["total_dps"], "overall_ehp": cand_surv["overall_ehp"]},
    }
    if bow_phys_delta_pct is not None:
        out["bow_phys_delta_pct"] = bow_phys_delta_pct
    return out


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

    if float(clear_speed_norm) < 0.4:
        off_pressure += 1.8
        reasons.append(f"slow_clear_speed:{clear_speed_norm:.2f}")
    if total_dps < 8000.0:
        off_pressure += 1.0
        reasons.append(f"low_total_dps:{total_dps:.0f}")

    if def_pressure >= off_pressure + 0.5 and def_pressure >= 1.5:
        verdict = "need_defense"
    elif off_pressure >= def_pressure + 0.5 and off_pressure >= 1.5:
        verdict = "need_offense"
    else:
        verdict = "balanced"

    return {
        "verdict": verdict,
        "reasons": reasons,
        "total_dps": dps_info["total_dps"],
        "overall_ehp": surv_info["overall_ehp"],
        "weakest_resist": surv_info["weakest_resist"],
    }


# ---------- PoE2 Korean & English Item / Passive Mod Text Parser ----------

_WEAPON_KEYWORDS = (
    "활", "석궁", "지팡이", "마법봉", "검", "도끼", "철퇴", "단검", "창", "육척봉",
    "bow", "crossbow", "staff", "wand", "sword", "axe", "mace", "dagger", "spear", "quarterstaff",
)

_KO_ELE_MAP = {
    "물리": "phys",
    "화염": "fire",
    "냉기": "cold",
    "번개": "lightning",
    "카오스": "chaos",
}
_EN_ELE_MAP = {
    "physical": "phys",
    "fire": "fire",
    "cold": "cold",
    "lightning": "lightning",
    "chaos": "chaos",
}


def _detect_is_weapon(text: str) -> bool:
    low = text.lower()
    if "아이템 종류:" in text or "item class:" in low:
        for line in text.splitlines()[:6]:
            ll = line.lower()
            if "아이템 종류:" in line or "item class:" in ll:
                return any(k in ll for k in _WEAPON_KEYWORDS)
    return any(k in low for k in ("물리 피해:", "physical damage:", "초당 공격 횟수:", "attacks per second:"))


def parse_poe2_mods_text(text: str, *, is_weapon: Optional[bool] = None) -> Dict[str, Any]:
    """Parse Korean & English PoE2 item / passive mod lines into numeric stat deltas."""
    if not isinstance(text, str) or not text.strip():
        return {"is_weapon": False, "stat_delta": {}, "parsed_lines": []}

    weapon = _detect_is_weapon(text) if is_weapon is None else bool(is_weapon)
    delta: Dict[str, float] = {}
    parsed_lines: List[str] = []

    def _add(key: str, val: float) -> None:
        if math.isfinite(val) and val != 0.0:
            delta[key] = round(delta.get(key, 0.0) + val, 4)

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("---"):
            continue
        matched = False

        # 1) Added flat damage (KR): "공격에 25~52의 냉기 피해 추가" / "25~52의 물리 피해 추가"
        m = re.search(r"(\d+(?:\.\d+)?)\s*[~\-]\s*(\d+(?:\.\d+)?)\s*의\s*(물리|화염|냉기|번개|카오스)\s*피해\s*추가", line)
        if m:
            lo, hi, el = float(m.group(1)), float(m.group(2)), _KO_ELE_MAP[m.group(3)]
            prefix = "local_" if weapon and "공격에" not in line else "added_"
            _add(f"{prefix}{el}_min", lo)
            _add(f"{prefix}{el}_max", hi)
            matched = True

        # 2) Added flat damage (EN): "Adds 15 to 30 Cold Damage"
        if not matched:
            m = re.search(
                r"adds\s+(\d+(?:\.\d+)?)\s+to\s+(\d+(?:\.\d+)?)\s+(physical|fire|cold|lightning|chaos)\s+damage",
                line,
                re.IGNORECASE,
            )
            if m:
                lo, hi, el = float(m.group(1)), float(m.group(2)), _EN_ELE_MAP[m.group(3).lower()]
                prefix = "local_" if weapon and "to attacks" not in line.lower() else "added_"
                _add(f"{prefix}{el}_min", lo)
                _add(f"{prefix}{el}_max", hi)
                matched = True

        # 3) Gain as Extra (KR/EN): "피해의 15%를 추가 냉기 피해로 획득" / "Gain 15% of Damage as Extra Cold Damage"
        if not matched:
            m = re.search(r"(\d+(?:\.\d+)?)%\s*를?\s*추가\s*(화염|냉기|번개|카오스)\s*피해로\s*획득", line)
            if m:
                _add(f"gain_extra_{_KO_ELE_MAP[m.group(2)]}_pct", float(m.group(1)))
                matched = True
        if not matched:
            m = re.search(r"gain\s+(\d+(?:\.\d+)?)%.*?extra\s+(fire|cold|lightning|chaos)\s+damage", line, re.IGNORECASE)
            if m:
                _add(f"gain_extra_{_EN_ELE_MAP[m.group(2).lower()]}_pct", float(m.group(1)))
                matched = True

        # 4) Skill Level +N (KR/EN): "모든 투사체 스킬의 레벨 +2" / "+2 to Level of all Projectile Skills"
        if not matched:
            m = re.search(r"스킬(?:의| 젬)?\s*레벨\s*\+(\d+)", line)
            if m:
                _add("skill_level_bonus", float(m.group(1)))
                matched = True
        if not matched:
            m = re.search(r"\+(\d+)\s+to\s+level\s+of\s+.*skills?", line, re.IGNORECASE)
            if m:
                _add("skill_level_bonus", float(m.group(1)))
                matched = True

        # 5) Increased Damage% (KR): "물리 피해 140% 증가", "원소 피해 35% 증가", "투사체 피해 25% 증가", "공격 피해 20% 증가"
        if not matched:
            m = re.search(r"(물리|화염|냉기|번개|카오스|원소|공격|주문|투사체|근접|활|범위)\s*피해\s*(\d+(?:\.\d+)?)%\s*증가", line)
            if m:
                kind, val = m.group(1), float(m.group(2))
                if kind == "물리":
                    _add("local_phys_inc_pct" if weapon else "inc_phys_pct", val)
                elif kind == "원소":
                    _add("inc_elemental_pct", val)
                elif kind in _KO_ELE_MAP:
                    _add(f"inc_{_KO_ELE_MAP[kind]}_pct", val)
                else:
                    tag_map = {"공격": "inc_attack_pct", "주문": "inc_spell_pct", "투사체": "inc_projectile_pct", "근접": "inc_melee_pct", "활": "inc_bow_pct", "범위": "inc_area_pct"}
                    _add(tag_map[kind], val)
                matched = True

        # 6) Increased Damage% (EN): "140% increased Physical Damage", "35% increased Elemental Damage with Attacks"
        if not matched:
            m = re.search(
                r"(\d+(?:\.\d+)?)%\s+increased\s+(physical|fire|cold|lightning|chaos|elemental|attack|spell|projectile|melee|bow|area)\s+damage",
                line,
                re.IGNORECASE,
            )
            if m:
                val, kind = float(m.group(1)), m.group(2).lower()
                if kind == "physical":
                    _add("local_phys_inc_pct" if weapon else "inc_phys_pct", val)
                elif kind == "elemental":
                    _add("inc_elemental_pct", val)
                elif kind in _EN_ELE_MAP:
                    _add(f"inc_{_EN_ELE_MAP[kind]}_pct", val)
                else:
                    _add(f"inc_{kind}_pct", val)
                matched = True

        # 7) Attack / Cast Speed (KR/EN)
        if not matched:
            m = re.search(r"(공격|시전)\s*속도\s*(\d+(?:\.\d+)?)%\s*증가", line)
            if m:
                val = float(m.group(2))
                if m.group(1) == "공격":
                    _add("local_aps_inc_pct" if weapon else "increased_speed_pct", val)
                else:
                    _add("inc_cast_speed_pct", val)
                matched = True
        if not matched:
            m = re.search(r"(\d+(?:\.\d+)?)%\s+increased\s+(attack|cast)\s+speed", line, re.IGNORECASE)
            if m:
                val = float(m.group(1))
                if m.group(2).lower() == "attack":
                    _add("local_aps_inc_pct" if weapon else "increased_speed_pct", val)
                else:
                    _add("inc_cast_speed_pct", val)
                matched = True

        # 8) Crit chance & Crit damage bonus (KR/EN)
        if not matched:
            m = re.search(r"치명타\s*피해\s*보너스\s*\+?(\d+(?:\.\d+)?)%", line)
            if m:
                _add("crit_damage_bonus_pct", float(m.group(1)))
                matched = True
        if not matched:
            m = re.search(r"\+?(\d+(?:\.\d+)?)%\s+to\s+critical\s+(?:damage\s+bonus|strike\s+multiplier)", line, re.IGNORECASE)
            if m:
                _add("crit_damage_bonus_pct", float(m.group(1)))
                matched = True
        if not matched:
            m = re.search(r"치명타\s*확률\s*(\d+(?:\.\d+)?)%\s*증가", line)
            if m:
                _add("local_crit_inc_pct" if weapon else "inc_crit_chance_pct", float(m.group(1)))
                matched = True
        if not matched:
            m = re.search(r"(\d+(?:\.\d+)?)%\s+increased\s+critical\s+(?:hit\s+)?chance", line, re.IGNORECASE)
            if m:
                _add("local_crit_inc_pct" if weapon else "inc_crit_chance_pct", float(m.group(1)))
                matched = True

        # 9) Defenses: Life, ES, Armour, Evasion, Resists, Attributes, Movement Speed (KR/EN)
        if not matched:
            m = re.search(r"최대\s*생명력\s*\+(\d+(?:\.\d+)?)", line)
            if m:
                _add("life", float(m.group(1)))
                matched = True
        if not matched:
            m = re.search(r"\+(\d+(?:\.\d+)?)\s+to\s+maximum\s+life", line, re.IGNORECASE)
            if m:
                _add("life", float(m.group(1)))
                matched = True
        if not matched:
            m = re.search(r"최대\s*에너지\s*보호막\s*\+(\d+(?:\.\d+)?)", line)
            if m:
                _add("energy_shield", float(m.group(1)))
                matched = True
        if not matched:
            m = re.search(r"\+(\d+(?:\.\d+)?)\s+to\s+maximum\s+energy\s+shield", line, re.IGNORECASE)
            if m:
                _add("energy_shield", float(m.group(1)))
                matched = True
        if not matched:
            m = re.search(r"모든\s*원소\s*저항\s*\+(\d+(?:\.\d+)?)%", line)
            if m:
                _add("all_ele_res_pct", float(m.group(1)))
                matched = True
        if not matched:
            m = re.search(r"\+(\d+(?:\.\d+)?)%\s+to\s+all\s+elemental\s+resistances", line, re.IGNORECASE)
            if m:
                _add("all_ele_res_pct", float(m.group(1)))
                matched = True
        if not matched:
            m = re.search(r"(화염|냉기|번개|카오스)\s*저항\s*\+(\d+(?:\.\d+)?)%", line)
            if m:
                _add(f"{_KO_ELE_MAP[m.group(1)]}_res_pct", float(m.group(2)))
                matched = True
        if not matched:
            m = re.search(r"\+(\d+(?:\.\d+)?)%\s+to\s+(fire|cold|lightning|chaos)\s+resistance", line, re.IGNORECASE)
            if m:
                _add(f"{_EN_ELE_MAP[m.group(2).lower()]}_res_pct", float(m.group(1)))
                matched = True
        if not matched:
            m = re.search(r"이동\s*속도\s*(\d+(?:\.\d+)?)%\s*증가", line)
            if m:
                _add("movement_speed_pct", float(m.group(1)))
                matched = True
        if not matched:
            m = re.search(r"(\d+(?:\.\d+)?)%\s+increased\s+movement\s+speed", line, re.IGNORECASE)
            if m:
                _add("movement_speed_pct", float(m.group(1)))
                matched = True
        if not matched:
            m = re.search(r"(힘|민첩|지능|모든\s*능력치)\s*\+(\d+(?:\.\d+)?)", line)
            if m:
                attr, val = m.group(1), float(m.group(2))
                if "모든" in attr:
                    _add("strength", val)
                    _add("dexterity", val)
                    _add("intelligence", val)
                elif attr == "힘":
                    _add("strength", val)
                elif attr == "민첩":
                    _add("dexterity", val)
                elif attr == "지능":
                    _add("intelligence", val)
                matched = True
        if not matched:
            m = re.search(r"\+(\d+(?:\.\d+)?)\s+to\s+(strength|dexterity|intelligence|all\s+attributes)", line, re.IGNORECASE)
            if m:
                val, attr = float(m.group(1)), m.group(2).lower()
                if "all" in attr:
                    _add("strength", val)
                    _add("dexterity", val)
                    _add("intelligence", val)
                else:
                    _add(attr, val)
                matched = True

        # 10) Mana recovery mods (KR/EN): mana regen%, mana on kill, mana leech%
        if not matched:
            m = re.search(r"마나\s*재생\s*(?:속도\s*)?(\d+(?:\.\d+)?)%\s*증가", line)
            if m:
                _add("mana_regen_pct", float(m.group(1)))
                matched = True
        if not matched:
            m = re.search(r"(\d+(?:\.\d+)?)%\s+increased\s+mana\s+regeneration", line, re.IGNORECASE)
            if m:
                _add("mana_regen_pct", float(m.group(1)))
                matched = True
        if not matched:
            m = re.search(r"처치\s*시\s*마나\s*(\d+(?:\.\d+)?)\s*획득", line)
            if m:
                _add("mana_on_kill", float(m.group(1)))
                matched = True
        if not matched:
            m = re.search(r"(?:gain\s+)?(\d+(?:\.\d+)?)\s+mana\s+(?:per\s+enemy\s+killed|on\s+kill)", line, re.IGNORECASE)
            if m:
                _add("mana_on_kill", float(m.group(1)))
                matched = True
        if not matched:
            m = re.search(r"(\d+(?:\.\d+)?)%.*?마나(?:로)?\s*흡수", line)
            if m:
                _add("mana_leech_pct", float(m.group(1)))
                matched = True
        if not matched:
            m = re.search(r"(\d+(?:\.\d+)?)%.*?leeched\s+as\s+mana", line, re.IGNORECASE)
            if m:
                _add("mana_leech_pct", float(m.group(1)))
                matched = True

        # 11) Bow projectile utility mods (KR/EN): fork, additional arrows, chain
        if not matched:
            if re.search(r"(?:화살|투사체).*?갈라짐|projectiles?\s+fork", line, re.IGNORECASE):
                _add("projectile_fork", 1.0)
                matched = True
        if not matched:
            m = re.search(r"추가\s*(?:화살|투사체)\s*(?:발사\s*)?\+?(\d+)", line)
            if m:
                _add("additional_arrows", float(m.group(1)))
                matched = True
        if not matched:
            m = re.search(r"fires?\s+(?:an|\+?(\d+))\s+additional\s+arrows?", line, re.IGNORECASE)
            if m:
                _add("additional_arrows", float(m.group(1) or 1.0))
                matched = True
        if not matched:
            m = re.search(r"(?:화살|투사체)\s*연쇄\s*\+?(\d+)|chains?\s*\+(\d+)\s*times?", line, re.IGNORECASE)
            if m:
                _add("projectile_chains", float(m.group(1) or m.group(2) or 1.0))
                matched = True

        if matched:
            parsed_lines.append(line)

    return {
        "is_weapon": weapon,
        "stat_delta": delta,
        "parsed_lines": parsed_lines,
    }


def apply_stat_delta(base_stats: Dict[str, Any], delta: Dict[str, float], *, sign: float = 1.0) -> Dict[str, Any]:
    """Return a new stats dict with numeric delta added (sign=+1) or subtracted (sign=-1)."""
    out = dict(base_stats) if isinstance(base_stats, dict) else {}
    for k, v in (delta or {}).items():
        cur = _f(out, k, 0.0)
        out[k] = round(cur + sign * float(v), 4)
    return out


def evaluate_item_text_upgrade(
    base_stats: Dict[str, Any],
    current_item_text: str,
    candidate_item_text: str,
    *,
    is_weapon: Optional[bool] = None,
    slot: Optional[str] = None,
    recent_death_rate: float = 0.0,
    hit_rate: float = 0.0,
    clear_speed_norm: float = 0.5,
) -> Dict[str, Any]:
    """Compare swapping current_item_text -> candidate_item_text directly from PoE2 Ctrl+C item text."""
    resolved_slot = detect_item_slot(candidate_item_text or current_item_text or "", slot)
    if resolved_slot == "general" and current_item_text:
        resolved_slot = detect_item_slot(current_item_text, None)
    parsed_cur = parse_poe2_mods_text(current_item_text or "", is_weapon=is_weapon)
    parsed_cand = parse_poe2_mods_text(candidate_item_text or "", is_weapon=is_weapon)
    stripped = apply_stat_delta(base_stats, parsed_cur["stat_delta"], sign=-1.0)
    after_stats = apply_stat_delta(stripped, parsed_cand["stat_delta"], sign=1.0)
    delta_eval = evaluate_upgrade_delta(
        base_stats,
        after_stats,
        slot=resolved_slot,
        recent_death_rate=recent_death_rate,
        hit_rate=hit_rate,
        clear_speed_norm=clear_speed_norm,
    )
    return {
        **delta_eval,
        "parsed_current": parsed_cur,
        "parsed_candidate": parsed_cand,
    }


def decide_high_tier_failure_strategy(
    stats: Dict[str, Any],
    *,
    map_tier: int = 1,
    deaths: int = 0,
    clear_failed: bool = True,
    clear_speed_norm: float = 0.5,
    currency_exalt_budget: float = 0.0,
    unspent_passives: int = 0,
    balance_tracker: Optional[CombatBalanceTracker] = None,
) -> Dict[str, Any]:
    """Decide among raise_dps / raise_ehp / lower_tier when failing a high-tier map."""
    tier = max(1, min(16, int(map_tier)))
    death_cnt = max(0, int(deaths))
    cs = max(0.0, min(1.0, float(clear_speed_norm)))
    budget = max(0.0, float(currency_exalt_budget))
    passives = max(0, int(unspent_passives))

    dps_info = compute_poe2_dps(stats)
    surv_info = compute_poe2_survivability(stats)
    total_dps = float(dps_info["total_dps"])
    overall_ehp = float(surv_info["overall_ehp"])
    weak_res = float(surv_info["weakest_resist"]["value_pct"])
    weak_el = str(surv_info["weakest_resist"]["element"])

    req_ehp = 3200.0 + (tier - 1) * 420.0
    req_dps = 3000.0 + (tier - 1) * 1400.0
    ehp_ratio = overall_ehp / max(1.0, req_ehp)
    dps_ratio = total_dps / max(1.0, req_dps)

    if balance_tracker is not None:
        snap = balance_tracker.snapshot()
        dps_w, ehp_w = float(snap["dps_weight"]), float(snap["ehp_weight"])
    else:
        dyn = compute_dynamic_balance_weights(
            recent_death_rate=min(1.0, death_cnt * 0.25),
            clear_speed_norm=cs,
        )
        dps_w, ehp_w = float(dyn["dps_weight"]), float(dyn["ehp_weight"])

    can_upgrade = (budget >= 2.0) or (passives > 0)
    reasons: List[str] = []

    if not can_upgrade:
        reasons.append(f"insufficient_upgrade_resources:exalt={budget:.1f},passives={passives}")
        strategy = "lower_tier"
        target_axis = "atlas_loop_rl"
        recommended_action = "step_down_tier"
    elif ehp_ratio < 0.55 and dps_ratio < 0.55 and cs < 0.45:
        reasons.append(f"both_dps_and_ehp_far_below_t{tier}:dps_ratio={dps_ratio:.2f},ehp_ratio={ehp_ratio:.2f}")
        strategy = "lower_tier"
        target_axis = "atlas_loop_rl"
        recommended_action = "step_down_tier"
    elif death_cnt >= 2 or weak_res < 75.0 or (ehp_w > dps_w + 0.08 and ehp_ratio < 1.0):
        if death_cnt >= 2:
            reasons.append(f"high_deaths:{death_cnt}")
        if weak_res < 75.0:
            reasons.append(f"uncapped_resist:{weak_el}={weak_res:.0f}%")
        if ehp_w > dps_w + 0.08:
            reasons.append(f"combat_balance_favors_ehp:{ehp_w:.2f}")
        strategy = "raise_ehp"
        target_axis = "build_research_rl" if passives > 0 else "trade_craft_rl"
        recommended_action = "upgrade_defense"
    else:
        if cs < 0.45:
            reasons.append(f"slow_clear_speed:{cs:.2f}")
        if dps_ratio < 1.0:
            reasons.append(f"dps_below_t{tier}_target:{total_dps:.0f}/{req_dps:.0f}")
        if not reasons:
            reasons.append("survived_but_insufficient_damage_for_clear")
        strategy = "raise_dps"
        target_axis = "build_research_rl" if passives > 0 else "trade_craft_rl"
        recommended_action = "upgrade_offense"

    return {
        "strategy": strategy,
        "target_axis": target_axis,
        "recommended_action": recommended_action,
        "map_tier": tier,
        "clear_failed": bool(clear_failed),
        "reasons": reasons,
        "dps_ratio": round(dps_ratio, 3),
        "ehp_ratio": round(ehp_ratio, 3),
        "dps_weight": round(dps_w, 3),
        "ehp_weight": round(ehp_w, 3),
    }


def calculate_build_metrics_tool(arguments: Dict[str, Any]) -> Dict[str, Any]:
    """Unified tool entry point for AI/MCP/RL axes."""
    args = arguments if isinstance(arguments, dict) else {}
    stats = dict(args.get("stats") or {})

    # Optional extra mods text applied onto stats
    mods_text = args.get("mods_text") or args.get("mods")
    parsed_mods = None
    if isinstance(mods_text, str) and mods_text.strip():
        parsed_mods = parse_poe2_mods_text(mods_text)
        stats = apply_stat_delta(stats, parsed_mods["stat_delta"], sign=1.0)

    recent_death_rate = _f(args, "recent_death_rate", 0.0)
    clear_speed_norm = _f(args, "clear_speed_norm", 0.5)

    dps = compute_poe2_dps(stats)
    survivability = compute_poe2_survivability(stats)
    diagnosis = diagnose_offense_vs_defense(
        stats,
        recent_death_rate=recent_death_rate,
        clear_speed_norm=clear_speed_norm,
    )

    result: Dict[str, Any] = {
        "dps": dps,
        "survivability": survivability,
        "diagnosis": diagnosis,
    }
    if parsed_mods is not None:
        result["parsed_mods"] = parsed_mods

    slot = args.get("slot")
    hit_rate = _f(args, "hit_rate", 0.0)
    candidate_stats = args.get("candidate_stats")
    if isinstance(candidate_stats, dict) and candidate_stats:
        result["upgrade_evaluation"] = evaluate_upgrade_delta(
            stats,
            candidate_stats,
            slot=slot,
            recent_death_rate=recent_death_rate,
            hit_rate=hit_rate,
            clear_speed_norm=clear_speed_norm,
        )

    cur_item_text = args.get("current_item_text")
    cand_item_text = args.get("candidate_item_text")
    if (isinstance(cur_item_text, str) and cur_item_text.strip()) or (
        isinstance(cand_item_text, str) and cand_item_text.strip()
    ):
        result["item_text_upgrade"] = evaluate_item_text_upgrade(
            stats,
            str(cur_item_text or ""),
            str(cand_item_text or ""),
            slot=slot,
            recent_death_rate=recent_death_rate,
            hit_rate=hit_rate,
            clear_speed_norm=clear_speed_norm,
        )

    if "map_tier" in args or isinstance(args.get("failure_context"), dict):
        fc = args.get("failure_context") if isinstance(args.get("failure_context"), dict) else args
        result["high_tier_strategy"] = decide_high_tier_failure_strategy(
            stats,
            map_tier=int(_f(fc, "map_tier", 1)),
            deaths=int(_f(fc, "deaths", 0)),
            clear_failed=bool(fc.get("clear_failed", True)),
            clear_speed_norm=_f(fc, "clear_speed_norm", clear_speed_norm),
            currency_exalt_budget=_f(fc, "currency_exalt_budget", 0.0),
            unspent_passives=int(_f(fc, "unspent_passives", 0)),
        )
    return result
