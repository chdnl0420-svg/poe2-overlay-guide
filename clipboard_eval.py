from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class MatchedMod:
    label: str
    line: str
    weight: int


@dataclass
class ItemEvaluation:
    is_poe_item: bool
    slot_key: str = "unknown"
    slot_label_ko: str = "미분류 장비"
    item_class: str = ""
    rarity: str = ""
    name: str = ""
    item_level: Optional[int] = None
    req_level: Optional[int] = None
    req_level_warning: str = ""
    context_summary: str = ""
    score: int = 0
    grade: str = "C"
    verdict: str = ""
    stage_tip: str = ""
    matched_mods: List[MatchedMod] = field(default_factory=list)
    req_attributes: Dict[str, int] = field(default_factory=dict)
    estimated_dps: Optional[float] = None


class ItemClipboardEvaluator:
    ITEM_CLASS_RE = re.compile(r"^(?:아이템\s*종류|Item Class):\s*(.+)$", re.MULTILINE)
    RARITY_RE = re.compile(r"^(?:아이템\s*희귀도|희귀도|Rarity):\s*(.+)$", re.MULTILINE)
    ILVL_RE = re.compile(r"^(?:아이템\s*레벨|Item Level):\s*(\d+)", re.MULTILINE)

    BASE_STAT_LINE_RE = re.compile(
        r"^(?:"
        r"물리\s*피해|원소\s*피해|화염\s*피해|냉기\s*피해|번개\s*피해|카오스\s*피해|"
        r"치명타\s*명중\s*확률|초당\s*공격\s*횟수|무기\s*사거리|"
        r"방어도|회피|에너지\s*보호막|막기\s*확률|품질|"
        r"Physical\s+Damage|Elemental\s+Damage|Fire\s+Damage|Cold\s+Damage|Lightning\s+Damage|Chaos\s+Damage|"
        r"Critical\s+Hit\s+Chance|Attacks\s+per\s+Second|Weapon\s+Range|"
        r"Armour|Evasion\s+Rating|Energy\s+Shield|Block\s+Chance|Quality"
        r")\s*:",
        re.IGNORECASE,
    )

    REQ_SECTION_HEADER_RE = re.compile(r"^(?:요구\s*사항|Requirements)\s*:", re.IGNORECASE)
    META_ONLY_LINE_RE = re.compile(
        r"^(?:아이템\s*레벨|Item\s+Level|소켓|Sockets|참고|Note|타락함|Corrupted|미확인|Unidentified|복제됨|Mirrored)\b",
        re.IGNORECASE,
    )
    DEFAULT_SINGLE_CHARM_RE = re.compile(r"^(?:호신부|참)\s*슬롯\s*:\s*1\b|^Charm\s+Slots?\s*:\s*1\b", re.IGNORECASE)
    UNIDENTIFIED_RE = re.compile(r"^(?:미확인|Unidentified)$", re.MULTILINE | re.IGNORECASE)

    REQ_LEVEL_PATTERNS = [
        re.compile(r"요구\s*레벨\s*[:：]?\s*(\d+)", re.IGNORECASE),
        re.compile(r"Requires\s+Level\s+(\d+)", re.IGNORECASE),
        re.compile(r"^레벨\s*[:：]\s*(\d+)", re.MULTILINE),
        re.compile(r"^Level\s*[:：]\s*(\d+)", re.MULTILINE | re.IGNORECASE),
    ]

    REQ_STR_RE = re.compile(r"(?:^힘\s*[:：]\s*(\d+)|^Str(?:ength)?\s*[:：]\s*(\d+)|(\d+)\s+Str\b)", re.MULTILINE | re.IGNORECASE)
    REQ_DEX_RE = re.compile(r"(?:^민첩\s*[:：]\s*(\d+)|^Dex(?:terity)?\s*[:：]\s*(\d+)|(\d+)\s+Dex\b)", re.MULTILINE | re.IGNORECASE)
    REQ_INT_RE = re.compile(r"(?:^지능\s*[:：]\s*(\d+)|^Int(?:elligence)?\s*[:：]\s*(\d+)|(\d+)\s+Int\b)", re.MULTILINE | re.IGNORECASE)

    PHYS_BASE_RE = re.compile(r"^(?:물리\s*피해|Physical\s+Damage)\s*:\s*(.+)$", re.IGNORECASE)
    ELE_BASE_RE = re.compile(r"^(?:원소\s*피해|Elemental\s+Damage)\s*:\s*(.+)$", re.IGNORECASE)
    COLD_BASE_RE = re.compile(r"^(?:냉기\s*피해|Cold\s+Damage)\s*:\s*(.+)$", re.IGNORECASE)
    LTG_BASE_RE = re.compile(r"^(?:번개\s*피해|Lightning\s+Damage)\s*:\s*(.+)$", re.IGNORECASE)
    FIRE_BASE_RE = re.compile(r"^(?:화염\s*피해|Fire\s+Damage)\s*:\s*(.+)$", re.IGNORECASE)
    APS_BASE_RE = re.compile(r"^(?:초당\s*공격\s*횟수|Attacks\s+per\s+Second)\s*:\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
    EVASION_BASE_RE = re.compile(r"^(?:회피|Evasion\s+Rating)\s*:\s*(\d+)", re.IGNORECASE)
    ES_BASE_RE = re.compile(r"^(?:에너지\s*보호막|Energy\s+Shield)\s*:\s*(\d+)", re.IGNORECASE)

    RANGE_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:[~-]|to)\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
    SINGLE_NUM_RE = re.compile(r"([+-]?\d+(?:\.\d+)?)")
    TAG_SUFFIX_RE = re.compile(r"\s*\((?:implicit|enchant|fractured|crafted|desecrated|rune|augmented|unmet|미충족)\)\s*", re.IGNORECASE)

    NEGATIVE_MOD_RE = re.compile(
        r"(?:감소|덜\s*줌|줄어듦|\breduced\b|\bless\b|\bdecreased\b|(?:^|[\s:])-\d+(?:\.\d+)?%?)",
        re.IGNORECASE,
    )
    ENEMY_SCOPE_RE = re.compile(r"(?:적의|적이\s|적에게|Enemies\b)", re.IGNORECASE)
    MINION_SCOPE_RE = re.compile(
        r"(?:소환수|동료|토템|함정|지뢰|\bMinions?\b|\bAllies\b|\bCompanion\b|\bTotems?\b|\bTraps?\b|\bMines?\b)",
        re.IGNORECASE,
    )
    SPELL_SCOPE_RE = re.compile(r"(?:주문|시전\s*속도|\bSpells?\b|\bCast\s+Speed\b)", re.IGNORECASE)
    OFF_WEAPON_SCOPE_RE = re.compile(
        r"(?:근접|철퇴|지팡이|육척봉|석궁|도끼|검|창|방패|\bMelee\b|\bMaces?\b|\bStaves?\b|\bStaff\b|\bQuarterstaff\b|\bCrossbows?\b|\bAxes?\b|\bSwords?\b|\bSpears?\b|\bShield\b)",
        re.IGNORECASE,
    )
    ES_RECHARGE_RE = re.compile(r"(?:에너지\s*보호막\s*재충전|Energy\s+Shield\s+Recharge)", re.IGNORECASE)
    SPIRIT_COST_RE = re.compile(r"(?:정신력\s*(?:점유|소모|예약)|Spirit\s+(?:Reservation|Cost))", re.IGNORECASE)
    CRIT_TAKEN_RE = re.compile(r"(?:받는\s*치명타|치명타로\s*(?:인한|받는)|Extra\s+Damage\s+from\s+Critical)", re.IGNORECASE)
    ATTR_REQ_LINE_RE = re.compile(r"(?:요구\s*(?:능력치|사항|힘|지능|민첩)|Attribute\s+Requirements?)", re.IGNORECASE)
    FLAVOR_STAT_HINT_RE = re.compile(
        r"(?:\d|추가|증가|감소|면역|회복|흡수|발사|additional|increased|reduced|cannot|immune|always|grants?|more|less)",
        re.IGNORECASE,
    )

    LIGHTNING_FLAT_RE = re.compile(
        r"(번개\s*피해\s*\d+\s*[~-]\s*\d+\s*추가|Adds\s+\d+\s+to\s+\d+\s+Lightning\s+Damage)", re.IGNORECASE
    )
    CHAOS_RES_RE = re.compile(r"(카오스\s*저항\s*\+\d+%|\+\d+%\s+to\s+Chaos\s+Resistance)", re.IGNORECASE)

    def __init__(self, rules: Dict[str, Any]) -> None:
        self.rules = rules

    def update_rules(self, rules: Dict[str, Any]) -> None:
        self.rules = rules

    @classmethod
    def is_poe_item_text(cls, text: str) -> bool:
        if not text or "--------" not in text:
            return False
        has_class = bool(cls.ITEM_CLASS_RE.search(text))
        has_rarity = bool(cls.RARITY_RE.search(text))
        return has_class and has_rarity

    @classmethod
    def parse_req_level(cls, normalized_text: str) -> Optional[int]:
        for pat in cls.REQ_LEVEL_PATTERNS:
            m = pat.search(normalized_text)
            if m:
                try:
                    return int(m.group(1))
                except ValueError:
                    pass
        return None

    @classmethod
    def parse_req_attributes(cls, sections: List[str]) -> Dict[str, int]:
        attrs: Dict[str, int] = {}
        for sec in sections[1:]:
            lines = [ln.strip() for ln in sec.splitlines() if ln.strip()]
            if not lines:
                continue
            if not (cls.REQ_SECTION_HEADER_RE.match(lines[0]) or "Requires Level" in sec or "요구 레벨" in sec):
                continue
            cleaned = cls.TAG_SUFFIX_RE.sub(" ", sec)
            for key, pat in (("str", cls.REQ_STR_RE), ("dex", cls.REQ_DEX_RE), ("int", cls.REQ_INT_RE)):
                m = pat.search(cleaned)
                if m:
                    val_str = next((g for g in m.groups() if g is not None), None)
                    if val_str:
                        try:
                            attrs[key] = int(val_str)
                        except ValueError:
                            pass
        return attrs

    @classmethod
    def _parse_base_stats(cls, sections: List[str]) -> Dict[str, float]:
        stats: Dict[str, float] = {
            "phys_avg": 0.0,
            "cold_avg": 0.0,
            "ltg_avg": 0.0,
            "fire_avg": 0.0,
            "ele_avg": 0.0,
            "aps": 0.0,
            "evasion": 0.0,
            "es": 0.0,
        }
        for sec in sections[1:]:
            for raw_ln in sec.splitlines():
                ln = raw_ln.strip()
                if not ln:
                    continue
                for key, pat in (
                    ("phys_avg", cls.PHYS_BASE_RE),
                    ("cold_avg", cls.COLD_BASE_RE),
                    ("ltg_avg", cls.LTG_BASE_RE),
                    ("fire_avg", cls.FIRE_BASE_RE),
                    ("ele_avg", cls.ELE_BASE_RE),
                ):
                    m = pat.match(ln)
                    if m:
                        ranges = cls.RANGE_NUM_RE.findall(m.group(1))
                        if ranges:
                            stats[key] += sum((float(a) + float(b)) * 0.5 for a, b in ranges)
                m_aps = cls.APS_BASE_RE.match(ln)
                if m_aps:
                    stats["aps"] = float(m_aps.group(1))
                m_ev = cls.EVASION_BASE_RE.match(ln)
                if m_ev:
                    stats["evasion"] = max(stats["evasion"], float(m_ev.group(1)))
                m_es = cls.ES_BASE_RE.match(ln)
                if m_es:
                    stats["es"] = max(stats["es"], float(m_es.group(1)))
        return stats

    def _is_deadeye_iceshot_profile(self) -> bool:
        profile = str(self.rules.get("ruleset_profile", "")).strip().lower()
        if profile:
            return profile == "deadeye_iceshot"
        bname = str(self.rules.get("build_name", "")).lower()
        return any(tok in bname for tok in ("데드아이", "아이스샷", "얼음 화살", "deadeye", "ice shot", "iceshot"))

    @staticmethod
    def _detect_phase(
        current_level: int,
        stage_id: str,
        checked_nodes: Optional[Dict[str, bool]],
        is_deadeye: bool,
    ) -> str:
        if not is_deadeye:
            return "custom"
        st_low = (stage_id or "").lower()
        has_hybrid = False
        if checked_nodes:
            for k, val in checked_nodes.items():
                if not val:
                    continue
                kl = k.lower()
                if any(
                    tok in kl
                    for tok in (
                        "교묘한 가면",
                        "기만의 가면",
                        "영혼 보호막",
                        "영체 수호",
                        "스펙트럴 수호",
                        "subterfuge mask",
                        "spectral ward",
                    )
                ):
                    has_hybrid = True
                    break

        if st_low.startswith(("stage5", "stage6")) or current_level >= 80 or has_hybrid:
            return "endgame_crit_es"
        if st_low.startswith("stage1"):
            return "early_lightning"
        if st_low.startswith(("stage2", "stage3", "stage4")):
            return "mid_iceshot"
        if current_level >= 14:
            return "mid_iceshot"
        return "early_lightning"

    @classmethod
    def _extract_mod_lines(cls, sections: List[str], rarity: str) -> List[str]:
        if len(sections) <= 1:
            return []
        body_sections = list(sections[1:])
        rar_low = rarity.strip().lower()
        is_unique = rar_low in ("고유", "unique")
        if is_unique and len(body_sections) >= 2:
            tail_lines = [ln.strip() for ln in body_sections[-1].splitlines() if ln.strip()]
            if tail_lines and not any(cls.FLAVOR_STAT_HINT_RE.search(ln) for ln in tail_lines):
                body_sections = body_sections[:-1]

        mod_lines: List[str] = []
        for sec in body_sections:
            lines = [ln.strip() for ln in sec.splitlines() if ln.strip()]
            if not lines:
                continue
            if cls.REQ_SECTION_HEADER_RE.match(lines[0]):
                continue
            if cls.UNIDENTIFIED_RE.match(lines[0]):
                continue
            for ln_s in lines:
                if cls.META_ONLY_LINE_RE.match(ln_s):
                    continue
                if cls.DEFAULT_SINGLE_CHARM_RE.match(ln_s):
                    continue
                if ln_s.startswith(("요구 레벨:", "Requires Level", "레벨:", "Level:")):
                    continue
                if cls.BASE_STAT_LINE_RE.match(ln_s):
                    continue
                mod_lines.append(ln_s)
        return mod_lines

    @classmethod
    def _is_line_usable_for_rule(
        cls,
        line: str,
        pattern: str,
        label: str,
        stat_kind: str,
        is_deadeye: bool,
    ) -> bool:
        cleaned = cls.TAG_SUFFIX_RE.sub(" ", line).strip()
        pat_low = pattern.lower()
        if not any(tok in pat_low for tok in ("감소", "reduced", "less")):
            if cls.NEGATIVE_MOD_RE.search(cleaned):
                return False
        if not any(tok in pat_low for tok in ("적의", "적이", "enem")):
            if cls.ENEMY_SCOPE_RE.search(cleaned):
                return False
        if not any(tok in pat_low for tok in ("소환수", "minion", "토템", "totem", "동료", "allies")):
            if cls.MINION_SCOPE_RE.search(cleaned):
                return False
        if cls.ATTR_REQ_LINE_RE.search(cleaned) and stat_kind == "attribute":
            return False
        if stat_kind == "energy_shield" or ("에너지 보호막" in label or "Energy Shield" in pattern):
            if cls.ES_RECHARGE_RE.search(cleaned):
                return False
        if stat_kind == "spirit" or ("정신력" in label or "Spirit" in pattern):
            if cls.SPIRIT_COST_RE.search(cleaned):
                return False
        if stat_kind in ("crit_chance", "crit_bonus") or ("치명타" in label or "Critical" in pattern):
            if cls.CRIT_TAKEN_RE.search(cleaned):
                return False

        if is_deadeye:
            if cls.SPELL_SCOPE_RE.search(cleaned):
                return False
            if cls.OFF_WEAPON_SCOPE_RE.search(cleaned):
                return False
        return True

    @classmethod
    def _infer_stat_kind(cls, mod_rule: Dict[str, Any], slot_key: str) -> str:
        explicit = str(mod_rule.get("stat_kind", "")).strip()
        if explicit:
            return explicit
        label = str(mod_rule.get("label", ""))
        pat = str(mod_rule.get("pattern", ""))
        blob = f"{label} {pat}".lower()
        if "화살통" in blob and "보너스" in blob:
            return "quiver_bonus"
        if "이동 속도" in blob or "movement speed" in blob:
            return "movement_speed"
        if "카오스 저항" in blob or "chaos resistance" in blob:
            return "chaos_res"
        if "저항" in blob or "resistance" in blob:
            return "elemental_res"
        if "호신부" in blob or "참 슬롯" in blob or "charm slot" in blob:
            return "charm_slot"
        if "정신력" in blob or "spirit" in blob:
            return "spirit"
        if "생명력" in blob or "maximum life" in blob:
            return "life"
        if "회피" in blob or "evasion" in blob:
            return "evasion"
        if "에너지 보호막" in blob or "energy shield" in blob:
            return "energy_shield"
        if "추가 발사" in blob or "추가 화살" in blob or "additional arrow" in blob:
            return "extra_arrow"
        if "스킬 레벨" in blob or "스킬의 레벨" in blob or "level of all" in blob:
            return "skill_level"
        if "공격 속도" in blob or "attack speed" in blob:
            return "attack_speed"
        if "투사체 속도" in blob or "projectile speed" in blob:
            return "proj_speed"
        if "치명타 피해" in blob or "critical damage" in blob or "multiplier" in blob:
            return "crit_bonus"
        if "치명타" in blob or "critical" in blob:
            return "crit_chance"
        if "물리 피해" in blob and ("%" in blob or "increased physical" in blob):
            return "pct_phys"
        if "추가" in blob or "adds" in blob:
            return "flat_dmg_weapon" if slot_key == "bow" else "flat_dmg_accessory"
        if "활 스킬" in blob or "원소 피해" in blob or "bow skills" in blob:
            return "bow_dmg_pct"
        if any(tok in blob for tok in ("능력치", "힘", "지능", "민첩", "strength", "intelligence", "dexterity", "attributes")):
            return "attribute"
        return "generic"

    @classmethod
    def _extract_value_metrics(cls, line: str) -> Tuple[Optional[float], bool]:
        cleaned = cls.TAG_SUFFIX_RE.sub(" ", line).strip()
        m_range = cls.RANGE_NUM_RE.search(cleaned)
        if m_range:
            avg = (float(m_range.group(1)) + float(m_range.group(2))) * 0.5
            return avg, True
        m_num = cls.SINGLE_NUM_RE.search(cleaned)
        if m_num:
            return abs(float(m_num.group(1))), False
        return None, False

    @classmethod
    def _scale_weight_by_value(
        cls,
        stat_kind: str,
        line: str,
        adj_weight: int,
        eff_level: int,
    ) -> int:
        val, is_range = cls._extract_value_metrics(line)
        cleaned = cls.TAG_SUFFIX_RE.sub(" ", line).strip()
        if val is None:
            if stat_kind == "extra_arrow" and any(tok in cleaned.lower() for tok in ("an additional", "추가 화살")):
                val = 1.0
            else:
                return adj_weight

        factor = 1.0
        if stat_kind == "pct_phys":
            if val < 25:
                factor = 0.25
            elif val < 60:
                factor = 0.45
            elif val < 100:
                factor = 0.78
            elif val < 140:
                factor = 1.00
            else:
                factor = 1.15
        elif stat_kind in ("flat_dmg_weapon", "flat_dmg_accessory"):
            if not is_range:
                return adj_weight
            if stat_kind == "flat_dmg_weapon":
                ref = 12.0 + eff_level * 0.62
            else:
                ref = 5.0 + eff_level * 0.28
            ratio = val / max(1.0, ref)
            if ratio < 0.22:
                factor = 0.20
            elif ratio < 0.45:
                factor = 0.45
            elif ratio < 0.75:
                factor = 0.75
            elif ratio < 1.10:
                factor = 1.00
            else:
                factor = 1.12
        elif stat_kind == "attack_speed":
            if val <= 5:
                factor = 0.35
            elif val <= 9:
                factor = 0.62
            elif val <= 14:
                factor = 0.86
            elif val <= 19:
                factor = 1.00
            else:
                factor = 1.14
        elif stat_kind == "skill_level":
            if val <= 1:
                factor = 0.76
            elif val <= 2:
                factor = 1.00
            else:
                factor = 1.18
        elif stat_kind == "bow_dmg_pct":
            if val < 15:
                factor = 0.35
            elif val < 25:
                factor = 0.68
            elif val < 40:
                factor = 0.96
            else:
                factor = 1.14
        elif stat_kind == "proj_speed":
            if val < 15:
                factor = 0.40
            elif val < 25:
                factor = 0.80
            else:
                factor = 1.05
        elif stat_kind == "quiver_bonus":
            if val < 150:
                factor = 0.55
            elif val < 200:
                factor = 0.80
            elif val < 240:
                factor = 1.00
            else:
                factor = 1.15
        elif stat_kind == "extra_arrow":
            factor = 1.00 if val <= 1 else 1.22
        elif stat_kind == "movement_speed":
            if val < 10:
                factor = 0.25
            elif val < 15:
                factor = 0.40
            elif val < 20:
                factor = 0.58
            elif val < 25:
                factor = 0.76
            elif val < 30:
                factor = 0.92
            else:
                factor = 1.05
        elif stat_kind == "life":
            ref_life = 45.0 if eff_level <= 25 else 75.0
            ratio = val / ref_life
            if ratio < 0.28:
                factor = 0.25
            elif ratio < 0.55:
                factor = 0.50
            elif ratio < 0.85:
                factor = 0.80
            elif ratio < 1.15:
                factor = 1.00
            else:
                factor = 1.15
        elif stat_kind == "evasion":
            if "%" in cleaned:
                if val < 25:
                    factor = 0.35
                elif val < 60:
                    factor = 0.65
                elif val < 95:
                    factor = 0.95
                else:
                    factor = 1.10
            else:
                if val < 30:
                    factor = 0.30
                elif val < 80:
                    factor = 0.62
                elif val < 150:
                    factor = 0.92
                else:
                    factor = 1.10
        elif stat_kind == "energy_shield":
            if "%" in cleaned:
                if val < 25:
                    factor = 0.35
                elif val < 60:
                    factor = 0.65
                elif val < 95:
                    factor = 0.95
                else:
                    factor = 1.12
            else:
                if val < 25:
                    factor = 0.30
                elif val < 60:
                    factor = 0.62
                elif val < 120:
                    factor = 0.95
                else:
                    factor = 1.12
        elif stat_kind == "spirit":
            if val < 15:
                factor = 0.42
            elif val < 30:
                factor = 0.72
            elif val < 45:
                factor = 1.00
            else:
                factor = 1.14
        elif stat_kind == "chaos_res":
            if val < 10:
                factor = 0.40
            elif val < 18:
                factor = 0.72
            elif val < 27:
                factor = 1.00
            else:
                factor = 1.15
        elif stat_kind == "crit_chance":
            is_local_flat = "+" in cleaned and "증가" not in cleaned and "increased" not in cleaned.lower()
            if is_local_flat:
                if val < 1.5:
                    factor = 0.65
                elif val < 3.0:
                    factor = 1.00
                else:
                    factor = 1.20
            else:
                if val < 15:
                    factor = 0.45
                elif val < 28:
                    factor = 0.85
                else:
                    factor = 1.08
        elif stat_kind == "crit_bonus":
            if val < 15:
                factor = 0.45
            elif val < 28:
                factor = 0.85
            else:
                factor = 1.08
        elif stat_kind == "attribute":
            is_all_attr = "모든 능력치" in cleaned or "all attributes" in cleaned.lower()
            effective_attr = val * 2.2 if is_all_attr else val
            if effective_attr < 10:
                factor = 0.40
            elif effective_attr < 20:
                factor = 0.72
            elif effective_attr < 32:
                factor = 1.00
            else:
                factor = 1.14
        elif stat_kind == "charm_slot":
            if ":" in cleaned:
                factor = 0.88 if val <= 2 else 1.15
            else:
                factor = 0.88 if val <= 1 else 1.15
        else:
            factor = 1.0

        return max(1, int(round(adj_weight * factor)))

    @classmethod
    def _parse_elemental_res_line(cls, line: str) -> Tuple[List[str], float]:
        cleaned = cls.TAG_SUFFIX_RE.sub(" ", line).strip()
        low = cleaned.lower()
        m_num = cls.SINGLE_NUM_RE.search(cleaned)
        if not m_num:
            return [], 0.0
        val = abs(float(m_num.group(1)))
        if "모든 원소" in cleaned or "all elemental" in low:
            return ["fire", "cold", "lightning"], val
        elems: List[str] = []
        if "화염" in cleaned or "fire" in low:
            elems.append("fire")
        if "냉기" in cleaned or "cold" in low:
            elems.append("cold")
        if "번개" in cleaned or "lightning" in low:
            elems.append("lightning")
        return elems, val

    @classmethod
    def _score_elemental_resist_lines(
        cls,
        lines: List[str],
        label: str,
        character_resists: Optional[Dict[str, int]],
    ) -> Tuple[int, List[MatchedMod]]:
        elem_acc: Dict[str, float] = {"fire": 0.0, "cold": 0.0, "lightning": 0.0}
        rem_shortfall: Dict[str, Optional[float]] = {"fire": None, "cold": None, "lightning": None}
        if isinstance(character_resists, dict):
            for e in ("fire", "cold", "lightning"):
                if e in character_resists:
                    rem_shortfall[e] = float(max(0, 75 - int(character_resists[e])))

        total_effective_pct = 0.0
        total_pts = 0
        matched_out: List[MatchedMod] = []
        max_total_pts = 35

        for ln in lines:
            elems, val = cls._parse_elemental_res_line(ln)
            if not elems or val <= 0:
                continue
            line_eff = 0.0
            has_shortfall_hit = False
            has_overcap_only = True
            for e in elems:
                rem = rem_shortfall[e]
                if rem is not None:
                    fill = min(val, rem)
                    over = val - fill
                    rem_shortfall[e] = max(0.0, rem - fill)
                    if fill > 0:
                        has_shortfall_hit = True
                        has_overcap_only = False
                    line_eff += fill * 1.0 + over * 0.20
                else:
                    has_overcap_only = False
                    headroom_elem = max(0.0, 45.0 - elem_acc[e])
                    elem_full = min(val, headroom_elem)
                    elem_over = val - elem_full
                    elem_acc[e] += val
                    headroom_item = max(0.0, 75.0 - total_effective_pct)
                    item_full = min(elem_full, headroom_item)
                    item_over = (elem_full - item_full) + elem_over
                    total_effective_pct += item_full
                    line_eff += item_full * 1.0 + item_over * 0.22

            if character_resists is not None:
                pts = max(1, int(round(line_eff * 0.45)))
            else:
                pts = max(1, int(round(line_eff * 0.42)))
            pts = min(pts, max(0, max_total_pts - total_pts))
            if pts <= 0:
                continue
            total_pts += pts
            if character_resists is not None and has_shortfall_hit:
                mod_label = f"{label} (75% 미달 보충)"
            elif character_resists is not None and has_overcap_only:
                mod_label = f"{label} (오버캡 구간)"
            else:
                mod_label = label if not matched_out else f"{label} (추가)"
            matched_out.append(MatchedMod(label=mod_label, line=ln, weight=pts))

        return total_pts, matched_out

    def evaluate(
        self,
        text: str,
        current_level: int = 1,
        stage_id: str = "",
        checked_nodes: Optional[Dict[str, bool]] = None,
        character_resists: Optional[Dict[str, int]] = None,
    ) -> ItemEvaluation:
        if not self.is_poe_item_text(text):
            return ItemEvaluation(is_poe_item=False)

        normalized = text.replace("\r\n", "\n").strip()
        sections = [s.strip() for s in normalized.split("--------") if s.strip()]

        item_class = ""
        rarity = ""
        name_lines: List[str] = []

        if sections:
            header_lines = [ln.strip() for ln in sections[0].splitlines() if ln.strip()]
            for ln in header_lines:
                m_cls = self.ITEM_CLASS_RE.match(ln)
                m_rar = self.RARITY_RE.match(ln)
                if m_cls:
                    item_class = m_cls.group(1).strip()
                elif m_rar:
                    rarity = m_rar.group(1).strip()
                else:
                    name_lines.append(ln)

        item_name = " / ".join(name_lines) if name_lines else item_class
        ilvl_m = self.ILVL_RE.search(normalized)
        item_level = int(ilvl_m.group(1)) if ilvl_m else None
        req_level = self.parse_req_level(normalized)
        req_attributes = self.parse_req_attributes(sections)
        base_stats = self._parse_base_stats(sections)

        req_level_warning = ""
        if req_level is not None and current_level > 0 and req_level > current_level:
            req_level_warning = f"요구 레벨 Lv.{req_level} (현재 Lv.{current_level} → 창고 보관 추천)"

        is_deadeye = self._is_deadeye_iceshot_profile()
        phase = self._detect_phase(current_level, stage_id, checked_nodes, is_deadeye)
        eff_level = current_level if current_level > 1 else (item_level or req_level or 45)

        slot_key, slot_cfg = self._detect_slot(item_class)
        if not slot_cfg:
            return ItemEvaluation(
                is_poe_item=True,
                slot_key="unknown",
                slot_label_ko=item_class or "기타 아이템",
                item_class=item_class,
                rarity=rarity,
                name=item_name,
                item_level=item_level,
                req_level=req_level,
                req_level_warning=req_level_warning,
                context_summary=self._phase_headline(phase, current_level),
                score=0,
                grade="B",
                verdict="장비 평가 규칙에 등록되지 않은 부위입니다. 주력 장비(활·화살통·방어구·장신구)를 복사해 보세요.",
                stage_tip="데드아이 핵심 부위: 활(물리·냉기 DPS) > 화살통 > 장화(이속) > 갑옷(생명력·회피) > 장갑·장신구"
                if is_deadeye
                else "",
                req_attributes=req_attributes,
            )

        mod_lines = self._extract_mod_lines(sections, rarity)

        matched: List[MatchedMod] = []
        total_score = 0
        has_crit_mod = False
        has_es_helmet_mod = False
        has_quiver_amp_mod = False
        used_elemental_res_lines: set[str] = set()

        for mod_rule in slot_cfg.get("good_mods", []):
            pattern = mod_rule.get("pattern", "")
            label = mod_rule.get("label", pattern)
            base_weight = int(mod_rule.get("weight", 15))
            if not pattern:
                continue
            stat_kind = self._infer_stat_kind(mod_rule, slot_key)
            multi_match = bool(mod_rule.get("multi_match", stat_kind == "elemental_res"))
            try:
                regex = re.compile(pattern, re.IGNORECASE)
            except re.error:
                regex = re.compile(re.escape(pattern), re.IGNORECASE)

            if stat_kind == "elemental_res" and multi_match:
                res_lines = [
                    ln
                    for ln in mod_lines
                    if ln not in used_elemental_res_lines
                    and regex.search(ln)
                    and self._is_line_usable_for_rule(ln, pattern, label, stat_kind, is_deadeye)
                ]
                if res_lines:
                    used_elemental_res_lines.update(res_lines)
                    if is_deadeye:
                        res_pts, res_mods = self._score_elemental_resist_lines(
                            res_lines, label, character_resists
                        )
                        total_score += res_pts
                        matched.extend(res_mods)
                    else:
                        for idx, ln in enumerate(res_lines):
                            pts = base_weight if idx == 0 else max(10, base_weight // 2)
                            total_score += pts
                            matched.append(
                                MatchedMod(
                                    label=label if idx == 0 else f"{label} (추가)",
                                    line=ln,
                                    weight=pts,
                                )
                            )
                continue

            best_match: Optional[Tuple[int, str]] = None
            for ln in mod_lines:
                if not regex.search(ln):
                    continue
                if not self._is_line_usable_for_rule(ln, pattern, label, stat_kind, is_deadeye):
                    continue
                if is_deadeye:
                    adj_weight = self._adjust_weight(phase, slot_key, stat_kind, label, pattern, base_weight)
                    scored_weight = self._scale_weight_by_value(stat_kind, ln, adj_weight, eff_level)
                else:
                    scored_weight = base_weight
                if best_match is None or scored_weight > best_match[0]:
                    best_match = (scored_weight, ln)
            if best_match is not None:
                scored_weight, best_line = best_match
                if stat_kind in ("crit_chance", "crit_bonus"):
                    has_crit_mod = True
                if slot_key == "helmet" and stat_kind == "energy_shield":
                    has_es_helmet_mod = True
                if stat_kind == "quiver_bonus":
                    has_quiver_amp_mod = True
                total_score += scored_weight
                matched.append(MatchedMod(label=label, line=best_line, weight=scored_weight))

        estimated_dps: Optional[float] = None
        is_normal_rarity = rarity.strip().lower() in ("일반", "normal")

        if is_deadeye and slot_key == "bow" and base_stats["aps"] > 0:
            p_dps = base_stats["phys_avg"] * base_stats["aps"]
            c_dps = base_stats["cold_avg"] * base_stats["aps"]
            l_dps = base_stats["ltg_avg"] * base_stats["aps"]
            f_dps = base_stats["fire_avg"] * base_stats["aps"]
            e_dps = base_stats["ele_avg"] * base_stats["aps"]
            eff_dps = p_dps + c_dps + e_dps + l_dps * 0.85 + f_dps * 0.60
            if eff_dps > 0:
                estimated_dps = round(eff_dps, 1)
            if not is_normal_rarity and not has_quiver_amp_mod and eff_dps > 0:
                expected_dps = 18.0 + eff_level * 2.4 + (eff_level ** 2) * 0.025
                dps_ratio = eff_dps / max(1.0, expected_dps)
                if dps_ratio >= 0.60:
                    dps_bonus = min(26, max(4, int(round(min(1.45, dps_ratio) * 18.0))))
                    total_score += dps_bonus
                    if p_dps >= (c_dps + e_dps):
                        dps_label = f"실제 활 물리 DPS ({p_dps:.0f} pDPS · 냉기 80% 전환)"
                    else:
                        dps_label = f"실제 활 유효 DPS ({eff_dps:.0f} DPS)"
                    matched.insert(
                        0,
                        MatchedMod(
                            label=dps_label,
                            line=f"pDPS {p_dps:.1f} / 유효 DPS {eff_dps:.1f} (초당 공격 {base_stats['aps']:.2f})",
                            weight=dps_bonus,
                        ),
                    )

        if is_deadeye and slot_key in ("body", "body_armour") and not is_normal_rarity and base_stats["evasion"] > 0:
            exp_ev = 80.0 + eff_level * 10.0
            ev_ratio = base_stats["evasion"] / max(1.0, exp_ev)
            if ev_ratio >= 0.65:
                cap_ev_bonus = 22 if phase == "endgame_crit_es" else 16
                ev_bonus = min(cap_ev_bonus, max(4, int(round(min(1.45, ev_ratio) * (cap_ev_bonus * 0.72)))))
                total_score += ev_bonus
                matched.append(
                    MatchedMod(
                        label="갑옷 실측 회피 수치",
                        line=f"회피: {int(round(base_stats['evasion']))}",
                        weight=ev_bonus,
                    )
                )

        if is_deadeye and phase == "early_lightning" and slot_key in ("bow", "quiver", "gloves", "ring"):
            for ln in mod_lines:
                if self.LIGHTNING_FLAT_RE.search(ln) and self._is_line_usable_for_rule(
                    ln, self.LIGHTNING_FLAT_RE.pattern, "번개", "flat_dmg_accessory", True
                ):
                    if not any("번개" in m.label for m in matched):
                        kind = "flat_dmg_weapon" if slot_key == "bow" else "flat_dmg_accessory"
                        w = self._scale_weight_by_value(kind, ln, 26, eff_level)
                        total_score += w
                        matched.append(MatchedMod(label="번개 고정 피해 (Lv.1~13 초반 핵심)", line=ln, weight=w))
                    break

        if is_deadeye and phase == "endgame_crit_es":
            for ln in mod_lines:
                if self.CHAOS_RES_RE.search(ln) and self._is_line_usable_for_rule(
                    ln, self.CHAOS_RES_RE.pattern, "카오스 저항", "chaos_res", True
                ):
                    if not any("카오스 저항" in m.label for m in matched):
                        w = self._scale_weight_by_value("chaos_res", ln, 22, eff_level)
                        total_score += w
                        matched.append(MatchedMod(label="카오스 저항 (엔드게임 핵심)", line=ln, weight=w))
                    break

        if self.UNIDENTIFIED_RE.search(normalized) and not matched:
            grade = "C"
            verdict = "미확인 아이템입니다. 감정 주문서로 옵션을 확인한 뒤 다시 평가하세요."
        elif total_score >= 75:
            grade = "S"
            verdict = "강력 추천! 현재 레벨·빌드 구간에 맞는 핵심 옵션과 수치가 잘 붙었습니다."
        elif total_score >= 50:
            grade = "A"
            verdict = "우수한 장비입니다. 요구 능력치·저항 75%를 유지하면서 딜·생존이 오르면 교체하세요."
        elif total_score >= 25:
            grade = "B"
            verdict = "무난한 거쳐가기용 장비입니다. 핵심 옵션이나 수치가 부족하므로 임시 사용 권장."
        else:
            grade = "C"
            verdict = "비추천. 현재 구간에 필요한 핵심 유효 옵션 또는 수치가 부족합니다. 상점행 또는 제작용."

        if slot_key == "boots" and not any("이동 속도" in m.label for m in matched):
            if grade in ("S", "A"):
                grade = "B"
            verdict = "주의: 장화에 '이동 속도'가 없습니다! 카이팅 생존을 위해 이속 붙은 장화를 우선하세요."

        context_summary = self._build_context_summary(
            phase, current_level, has_crit_mod, has_es_helmet_mod, req_attributes
        )

        return ItemEvaluation(
            is_poe_item=True,
            slot_key=slot_key,
            slot_label_ko=slot_cfg.get("label_ko", item_class),
            item_class=item_class,
            rarity=rarity,
            name=item_name,
            item_level=item_level,
            req_level=req_level,
            req_level_warning=req_level_warning,
            context_summary=context_summary,
            score=total_score,
            grade=grade,
            verdict=verdict,
            stage_tip=slot_cfg.get("stage_tip", ""),
            matched_mods=matched,
            req_attributes=req_attributes,
            estimated_dps=estimated_dps,
        )

    @staticmethod
    def _adjust_weight(
        phase: str,
        slot_key: str,
        stat_kind: str,
        label: str,
        pattern: str,
        base_weight: int,
    ) -> int:
        is_crit = stat_kind in ("crit_chance", "crit_bonus") or ("치명타" in label) or ("Critical" in pattern)
        is_phys = stat_kind == "pct_phys" or ("물리" in label) or ("Physical" in pattern)
        is_ltg = ("번개" in label) or ("Lightning" in pattern)
        is_es = stat_kind == "energy_shield" or ("에너지 보호막" in label) or ("Energy Shield" in pattern)
        is_ev = stat_kind == "evasion" or ("회피" in label) or ("Evasion" in pattern)
        is_chaos = stat_kind == "chaos_res"
        is_body = slot_key in ("body", "body_armour")

        w = base_weight
        if phase == "early_lightning":
            if is_ltg:
                w += 8
            if is_phys:
                w += 2
            if is_crit:
                w = max(4, int(round(w * 0.25)))
            if slot_key == "helmet" and is_es:
                w = max(6, int(round(w * 0.35)))
        elif phase == "mid_iceshot":
            if is_crit:
                w = max(6, int(round(w * 0.35)))
            if slot_key == "helmet" and is_es:
                w = max(8, int(round(w * 0.45)))
        elif phase == "endgame_crit_es":
            if stat_kind == "crit_chance":
                w += 14
            elif stat_kind == "crit_bonus":
                w += 12
            if slot_key == "helmet" and is_es:
                w += 14
            if is_body and is_ev:
                w += 10
            if is_chaos:
                w += 6
        return w

    def _phase_headline(self, phase: str, current_level: int) -> str:
        if phase == "custom":
            bname = str(self.rules.get("build_name", "커스텀 빌드")).strip() or "커스텀 빌드"
            return f"Lv.{current_level} {bname} 맞춤 기준"
        if phase == "early_lightning":
            return f"Lv.{current_level} 번개 육성 구간 — 활 물리·번개 깡딜·공속·이속 최우선 (초반 치명타 비효율)"
        if phase == "endgame_crit_es":
            return f"Lv.{current_level} 엔드게임 치명타·회피/ES 하이브리드 — 치명타·활 물리/냉기 DPS·고ES투구·고회피갑옷·미달 저항 최우선"
        return f"Lv.{current_level} 얼음 화살·저격·회오리 사격 비치명타 구간 — 활 물리 DPS(80% 냉기 전환)·플랫 물리/냉기·공속·이속·생명력/회피·75% 미달 저항 우선"

    def _build_context_summary(
        self,
        phase: str,
        current_level: int,
        has_crit_mod: bool,
        has_es_helmet_mod: bool,
        req_attributes: Optional[Dict[str, int]] = None,
    ) -> str:
        base = self._phase_headline(phase, current_level)
        if phase == "custom":
            return base
        notes: List[str] = []
        if phase == "early_lightning" and has_crit_mod:
            notes.append("초반 비치명타 구간이라 치명타 비효율")
        elif phase == "mid_iceshot" and (has_crit_mod or has_es_helmet_mod):
            notes.append("치명타·고ES 투구는 Lv.80+ 전환 전 비효율(보관 추천)")
        if req_attributes:
            req_parts: List[str] = []
            if req_attributes.get("str", 0) >= 60:
                req_parts.append(f"힘 {req_attributes['str']}")
            if req_attributes.get("int", 0) >= 60:
                req_parts.append(f"지능 {req_attributes['int']}")
            if req_parts:
                notes.append(f"요구 능력치 확인({', '.join(req_parts)})")
        if notes:
            return f"{base} · {' / '.join(notes)}"
        return base

    def _detect_slot(self, item_class: str) -> tuple[str, Optional[Dict[str, Any]]]:
        cls_low = item_class.strip().lower()
        slots = self.rules.get("slots", {})
        for slot_key, cfg in slots.items():
            for kw in cfg.get("class_keywords", []):
                if kw.lower() in cls_low or cls_low == kw.lower():
                    return slot_key, cfg
        return "unknown", None
