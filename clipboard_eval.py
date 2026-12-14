"""POE2 인게임 Ctrl+C 클립보드 아이템 파서 및 레벨·패시브 맞춤 자동 평가기."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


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


class ItemClipboardEvaluator:
    """한글/영문 POE2 Ctrl+C 아이템 텍스트를 파싱해 현재 레벨·패시브 기준으로 판정합니다."""

    ITEM_CLASS_RE = re.compile(r"^(?:아이템\s*종류|Item Class):\s*(.+)$", re.MULTILINE)
    RARITY_RE = re.compile(r"^(?:아이템\s*희귀도|희귀도|Rarity):\s*(.+)$", re.MULTILINE)
    ILVL_RE = re.compile(r"^(?:아이템\s*레벨|Item Level):\s*(\d+)", re.MULTILINE)

    # 일반/고유 장비의 기본 스펙 헤더 라인(명시적 옵션이 아닌 기본 능력치) 제외
    BASE_STAT_LINE_RE = re.compile(
        r"^(?:"
        r"물리\s*피해|원소\s*피해|화염\s*피해|냉기\s*피해|번개\s*피해|카오스\s*피해|"
        r"치명타\s*명중\s*확률|초당\s*공격\s*횟수|무기\s*사거리|"
        r"방어도|회피|에너지\s*보호막|막기\s*확률|품질|"
        r"Physical\s+Damage|Elemental\s+Damage|Critical\s+Hit\s+Chance|Attacks\s+per\s+Second|"
        r"Armour|Evasion\s+Rating|Energy\s+Shield|Block\s+Chance|Quality"
        r")\s*:",
        re.IGNORECASE,
    )

    REQ_LEVEL_PATTERNS = [
        re.compile(r"요구\s*레벨\s*[:：]?\s*(\d+)", re.IGNORECASE),
        re.compile(r"Requires\s+Level\s+(\d+)", re.IGNORECASE),
        re.compile(r"^레벨\s*[:：]\s*(\d+)", re.MULTILINE),
        re.compile(r"^Level\s*[:：]\s*(\d+)", re.MULTILINE | re.IGNORECASE),
    ]

    LIGHTNING_FLAT_RE = re.compile(
        r"(번개\s*피해.*추가|Adds\s+\d+\s+to\s+\d+\s+Lightning\s+Damage)", re.IGNORECASE
    )
    CHAOS_RES_RE = re.compile(r"(카오스\s*저항|Chaos\s+Resistance)", re.IGNORECASE)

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

    @staticmethod
    def _detect_phase(
        current_level: int,
        stage_id: str,
        checked_nodes: Optional[Dict[str, bool]],
    ) -> str:
        st_low = (stage_id or "").lower()
        has_hybrid = False
        if checked_nodes:
            for k, val in checked_nodes.items():
                if not val:
                    continue
                kl = k.lower()
                if any(
                    tok in kl
                    for tok in ("교묘한 가면", "영혼 보호막", "스펙트럴 수호", "subterfuge mask", "spectral ward")
                ):
                    has_hybrid = True
                    break

        if st_low.startswith(("stage5", "stage6")) or current_level >= 80 or has_hybrid:
            return "endgame_crit_es"
        if st_low.startswith("stage1") or current_level <= 30:
            return "early_lightning"
        return "mid_iceshot"

    def evaluate(
        self,
        text: str,
        current_level: int = 1,
        stage_id: str = "",
        checked_nodes: Optional[Dict[str, bool]] = None,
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

        req_level_warning = ""
        if req_level is not None and current_level > 0 and req_level > current_level:
            req_level_warning = f"요구 레벨 Lv.{req_level} (현재 Lv.{current_level} → 창고 보관 추천)"

        phase = self._detect_phase(current_level, stage_id, checked_nodes)

        # 부위 인식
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
                stage_tip="데드아이 아이스샷 핵심 부위: 활 > 화살통 > 장화(이속) > 장갑 > 방어구/장신구",
            )

        # 옵션 라인 추출 (헤더 섹션 제외)
        mod_lines: List[str] = []
        for sec in sections[1:]:
            for ln in sec.splitlines():
                ln_s = ln.strip()
                if not ln_s:
                    continue
                if ln_s.startswith(
                    (
                        "아이템 레벨:",
                        "Item Level:",
                        "요구 사항:",
                        "Requirements:",
                        "소켓:",
                        "Sockets:",
                        "레벨:",
                        "Level:",
                        "요구 레벨:",
                    )
                ):
                    continue
                if self.BASE_STAT_LINE_RE.match(ln_s):
                    continue
                mod_lines.append(ln_s)

        matched: List[MatchedMod] = []
        total_score = 0
        used_rules = set()
        has_crit_mod = False
        has_es_helmet_mod = False

        for mod_rule in slot_cfg.get("good_mods", []):
            pattern = mod_rule.get("pattern", "")
            label = mod_rule.get("label", pattern)
            base_weight = int(mod_rule.get("weight", 15))
            if not pattern:
                continue
            try:
                regex = re.compile(pattern, re.IGNORECASE)
            except re.error:
                regex = re.compile(re.escape(pattern), re.IGNORECASE)

            for ln in mod_lines:
                if regex.search(ln):
                    adj_weight = self._adjust_weight(phase, slot_key, label, pattern, base_weight)
                    if "치명타" in label or "Critical" in pattern:
                        has_crit_mod = True
                    if slot_key == "helmet" and ("에너지 보호막" in label or "Energy Shield" in pattern):
                        has_es_helmet_mod = True

                    rule_key = (label, pattern)
                    if rule_key not in used_rules:
                        used_rules.add(rule_key)
                        total_score += adj_weight
                        matched.append(MatchedMod(label=label, line=ln, weight=adj_weight))
                    else:
                        if "저항" in label or "Resistance" in pattern:
                            bonus = max(10, adj_weight // 2)
                            total_score += bonus
                            matched.append(MatchedMod(label=f"{label} (추가)", line=ln, weight=bonus))
                    break

        # 구간별 특수 추가 옵션 반영
        if phase == "early_lightning" and slot_key in ("bow", "quiver", "gloves", "ring"):
            for ln in mod_lines:
                if self.LIGHTNING_FLAT_RE.search(ln):
                    if not any("번개" in m.label for m in matched):
                        total_score += 28
                        matched.append(MatchedMod(label="번개 고정 피해 (Lv.1~30 핵심)", line=ln, weight=28))
                    break

        if phase == "endgame_crit_es":
            for ln in mod_lines:
                if self.CHAOS_RES_RE.search(ln):
                    if not any("카오스 저항" in m.label for m in matched):
                        total_score += 22
                        matched.append(MatchedMod(label="카오스 저항 (엔드게임 핵심)", line=ln, weight=22))
                    break

        # 등급 산정
        if total_score >= 75:
            grade = "S"
            verdict = "강력 추천! 현재 레벨·패시브 구간에 딱 맞는 핵심 옵션이 잘 붙었습니다."
        elif total_score >= 50:
            grade = "A"
            verdict = "우수한 장비입니다. 현재 부위보다 딜·생존이 오른다면 바로 교체하세요."
        elif total_score >= 25:
            grade = "B"
            verdict = "무난한 거쳐가기용 장비입니다. 핵심 옵션 1~2개가 부족하므로 임시 사용 권장."
        else:
            grade = "C"
            verdict = "비추천. 현재 구간에 필요한 핵심 유효 옵션이 부족합니다. 상점행 또는 제작용."

        if slot_key == "boots" and not any("이동 속도" in m.label for m in matched):
            if grade in ("S", "A"):
                grade = "B"
            verdict = "주의: 장화에 '이동 속도'가 없습니다! 카이팅 생존을 위해 이속 붙은 장화를 우선하세요."

        context_summary = self._build_context_summary(phase, current_level, has_crit_mod, has_es_helmet_mod)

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
        )

    @staticmethod
    def _adjust_weight(phase: str, slot_key: str, label: str, pattern: str, base_weight: int) -> int:
        is_crit = ("치명타" in label) or ("Critical" in pattern)
        is_phys = ("물리" in label) or ("Physical" in pattern)
        is_cold = ("냉기" in label) or ("Cold" in pattern)
        is_as = ("공격 속도" in label) or ("Attack Speed" in pattern)
        is_life = ("생명력" in label) or ("maximum Life" in pattern)
        is_res = ("저항" in label) or ("Resistance" in pattern)
        is_add_arrow = ("추가 화살" in label) or ("추가 발사" in label) or ("additional" in pattern)
        is_es = ("에너지 보호막" in label) or ("Energy Shield" in pattern)
        is_ev = ("회피" in label) or ("Evasion" in pattern)

        w = base_weight
        if phase == "early_lightning":
            if is_phys:
                w += 8
            if is_crit:
                w = max(5, w - 12)
            if slot_key == "helmet" and is_es:
                w = max(5, w - 12)
        elif phase == "mid_iceshot":
            if is_cold or is_phys or is_as or is_life or is_res:
                w += 5
            if is_crit:
                w = max(8, w - 5)
            if slot_key == "helmet" and is_es:
                w = max(8, w - 8)
        elif phase == "endgame_crit_es":
            if is_crit:
                w += 18
            if is_add_arrow:
                w += 15
            if slot_key == "helmet" and is_es:
                w += 20
            if slot_key == "body_armour" and is_ev:
                w += 18
        return w

    @staticmethod
    def _phase_headline(phase: str, current_level: int) -> str:
        if phase == "early_lightning":
            return f"Lv.{current_level} 번개 육성 구간 — 번개/물리 깡딜·공속 최우선"
        if phase == "endgame_crit_es":
            return f"Lv.{current_level} 엔드게임 치명타·ES 하이브리드 — 치명타·추가화살·고ES투구·고회피갑옷·카오스저항 최우선"
        return f"Lv.{current_level} 아이스샷 동결 구간 — 냉기/물리 깡딜·공속·생명력·원소저항 우선"

    def _build_context_summary(
        self,
        phase: str,
        current_level: int,
        has_crit_mod: bool,
        has_es_helmet_mod: bool,
    ) -> str:
        base = self._phase_headline(phase, current_level)
        notes: List[str] = []
        if phase == "early_lightning" and has_crit_mod:
            notes.append("치명타 옵션은 Lv.80 이전 비효율")
        elif phase == "mid_iceshot" and (has_crit_mod or has_es_helmet_mod):
            notes.append("치명타/고ES 투구는 엔드게임(Lv.80+) 전환용 보관 추천")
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
