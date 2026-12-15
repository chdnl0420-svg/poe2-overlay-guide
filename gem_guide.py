"""POE2 스킬젬·정신력젬·보조젬·미가공 젬 클립보드 파싱 및 빌드 맞춤 판정 엔진."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional


def _default_guide_path() -> Path:
    if getattr(sys, "frozen", False):
        base = Path(sys.executable).resolve().parent
    else:
        base = Path(__file__).resolve().parent
    return base / "data" / "skill_gem_guide.json"


def _norm(text: str) -> str:
    return "".join(ch.lower() for ch in (text or "") if ch.isalnum() or "\uac00" <= ch <= "\ud7a3")


def load_skill_gem_guide(guide_path: Optional[Path] = None) -> Dict[str, Any]:
    path = Path(guide_path) if guide_path is not None else _default_guide_path()
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8-sig"))
        except Exception:
            pass
    return {"build_id": "deadeye_iceshot_poe2", "build_name": "POE2 데드아이 아이스샷", "stages": [], "gems": []}


_GEM_CLASS_PATTERNS = (
    "스킬 젬",
    "보조 젬",
    "정신력 젬",
    "미가공 스킬 젬",
    "미가공 보조 젬",
    "미가공 정신력 젬",
    "메타 젬",
    "skill gem",
    "support gem",
    "spirit gem",
    "uncut skill gem",
    "uncut support gem",
    "uncut spirit gem",
    "meta gem",
)


def is_gem_clipboard(text: str) -> bool:
    """카카오 POE2(한글) 및 영문 클립보드 복사 텍스트가 젬(스킬·보조·정신력·미가공)인지 판별합니다."""
    if not text or not isinstance(text, str):
        return False
    low = text.lower()
    if "--------" not in text and "아이템 종류:" not in text and "item class:" not in low:
        return False

    header_lines = [ln.strip() for ln in text.splitlines()[:8] if ln.strip()]
    header_joined = "\n".join(header_lines).lower()

    if "아이템 희귀도: 젬" in header_joined or "rarity: gem" in header_joined:
        return True

    for ln in header_lines:
        ln_low = ln.lower()
        if ln_low.startswith("아이템 종류:") or ln_low.startswith("item class:"):
            if any(pat in ln_low for pat in _GEM_CLASS_PATTERNS):
                return True
        if "미가공" in ln and "젬" in ln:
            return True
        if "uncut" in ln_low and "gem" in ln_low:
            return True

    return False


def _detect_uncut_kind(item_class: str, gem_name: str) -> Optional[str]:
    joined = f"{item_class} {gem_name}".lower()
    if "미가공" not in joined and "uncut" not in joined:
        return None
    if "보조" in joined or "support" in joined:
        return "support"
    if "정신력" in joined or "spirit" in joined:
        return "spirit"
    return "skill"


def _detect_gem_category(item_class: str, gem_name: str) -> str:
    joined = f"{item_class} {gem_name}".lower()
    if "미가공" in joined or "uncut" in joined:
        return "미가공 젬"
    if "보조" in joined or "support" in joined:
        return "보조 젬"
    if "정신력" in joined or "spirit" in joined:
        return "정신력 젬"
    return "스킬 젬"


def _parse_gem_clipboard_fields(text: str) -> Dict[str, Any]:
    lines = [ln.strip() for ln in text.splitlines()]
    item_class = ""
    rarity = ""
    gem_name = ""
    gem_level: Optional[int] = None

    # 첫 번째 섹션(구분선 '--------' 이전)에서 아이템 종류 / 희귀도 / 젬 이름 추출
    header_lines: List[str] = []
    for ln in lines:
        if ln.startswith("--------"):
            break
        if ln:
            header_lines.append(ln)

    for ln in header_lines:
        low = ln.lower()
        if ln.startswith("아이템 종류:"):
            item_class = ln.split(":", 1)[1].strip()
        elif low.startswith("item class:"):
            item_class = ln.split(":", 1)[1].strip()
        elif ln.startswith("아이템 희귀도:"):
            rarity = ln.split(":", 1)[1].strip()
        elif low.startswith("rarity:"):
            rarity = ln.split(":", 1)[1].strip()
        elif not gem_name:
            gem_name = ln

    # 젬 레벨 파싱: '미가공 스킬 젬 (레벨 9)', 'Uncut Skill Gem (Level 9)', '레벨: 9', 'Level: 9'
    m_inline = re.search(r"\((?:레벨|level)\s*[:.]?\s*(\d+)\)", gem_name, re.IGNORECASE)
    if m_inline:
        gem_level = int(m_inline.group(1))
    else:
        for ln in lines:
            m_lv = re.match(r"^(?:젬\s*)?(?:레벨|level)\s*[:]\s*(\d+)", ln, re.IGNORECASE)
            if m_lv:
                gem_level = int(m_lv.group(1))
                break

    # 이름에서 '(레벨 9)' 등 꼬리표 제거
    clean_name = re.sub(r"\s*\((?:레벨|level)\s*[:.]?\s*\d+\)\s*", "", gem_name, flags=re.IGNORECASE).strip()

    # 퀄리티 파싱: '퀄리티: +20%', '퀄리티: +20% (augmented)', 'Quality: +18%'
    quality = 0
    for ln in lines:
        m_q = re.match(r"^(?:퀄리티|품질|quality)\s*:\s*\+?(\d+)\s*%", ln, re.IGNORECASE)
        if m_q:
            quality = int(m_q.group(1))
            break

    # 홈(보조 젬 슬롯) 개수 파싱: '홈: G G G', 'Sockets: G-G-G-G', '보조 홈: 4'
    gem_sockets: Optional[int] = None
    for ln in lines:
        m_sock = re.match(r"^(?:보조\s*)?(?:홈|소켓|sockets?)\s*:\s*(.+)$", ln, re.IGNORECASE)
        if m_sock:
            val = m_sock.group(1).strip()
            m_num = re.match(r"^(\d+)\s*(?:개)?$", val)
            if m_num:
                gem_sockets = int(m_num.group(1))
            else:
                tokens = re.findall(r"[A-Za-z●○]", val)
                if tokens:
                    gem_sockets = len(tokens)
            break

    # 타락 여부 파싱: 독립된 줄에 '타락' / '타락함' / 'Corrupted'가 표기됨
    corrupted = any(ln.lower() in ("타락", "타락함", "corrupted") for ln in lines)

    return {
        "item_class": item_class,
        "rarity": rarity,
        "raw_name": gem_name,
        "gem_name": clean_name or gem_name,
        "gem_level": gem_level,
        "quality": quality,
        "gem_sockets": gem_sockets,
        "corrupted": corrupted,
    }


def parse_gem_clipboard(text: str) -> Optional[Dict[str, Any]]:
    """클립보드 젬 텍스트의 핵심 속성(이름·레벨·퀄리티·홈·타락·미가공 여부)을 파싱해 반환합니다."""
    if not is_gem_clipboard(text):
        return None
    parsed = _parse_gem_clipboard_fields(text)
    uncut_kind = _detect_uncut_kind(parsed["item_class"], parsed["gem_name"])
    gem_category = _detect_gem_category(parsed["item_class"], parsed["gem_name"])
    parsed["uncut_kind"] = uncut_kind
    parsed["is_uncut"] = uncut_kind is not None
    parsed["gem_category"] = gem_category
    return parsed


def _find_stage_for_level(guide: Dict[str, Any], level: int) -> Dict[str, Any]:
    stages = guide.get("stages", [])
    for st in stages:
        if int(st.get("min_level", 1)) <= level <= int(st.get("max_level", 100)):
            return st
    return stages[0] if stages else {}


def _find_gem_entry(guide: Dict[str, Any], gem_name: str) -> Optional[Dict[str, Any]]:
    target = _norm(gem_name)
    if not target:
        return None
    gems = guide.get("gems", [])
    # 1차: 정확 일치 (한글명 / 영문명 / 별칭)
    for g in gems:
        candidates = [g.get("name_ko", ""), g.get("name_en", "")] + list(g.get("aliases", []))
        for c in candidates:
            if _norm(str(c)) == target:
                return g
    # 2차: 부분 포함 일치 (예: '냉기 조율 보조' -> '냉기 조율')
    for g in gems:
        candidates = [g.get("name_ko", ""), g.get("name_en", "")] + list(g.get("aliases", []))
        for c in candidates:
            nc = _norm(str(c))
            if nc and len(nc) >= 2 and (nc in target or target in nc):
                return g
    return None


def evaluate_gem_clipboard(
    text: str,
    level: int = 1,
    guide_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """POE2 스킬/정신력/보조/미가공 젬 클립보드를 현재 캐릭터 레벨 기준으로 평가합니다."""
    if not is_gem_clipboard(text):
        return None

    guide = load_skill_gem_guide(guide_path)
    parsed = _parse_gem_clipboard_fields(text)
    gem_name = parsed["gem_name"]
    item_class = parsed["item_class"]
    gem_level = parsed["gem_level"]
    gem_category = _detect_gem_category(item_class, gem_name)
    cur_lv = max(1, int(level or 1))

    # 1) 미가공 젬 (Uncut Skill / Support / Spirit Gem) 처리
    uncut_kind = _detect_uncut_kind(item_class, gem_name)
    if uncut_kind is not None:
        stage = _find_stage_for_level(guide, cur_lv)
        key_map = {
            "skill": "recommended_uncut_skill",
            "spirit": "recommended_uncut_spirit",
            "support": "recommended_uncut_support",
        }
        kind_ko = {"skill": "스킬", "spirit": "정신력(버프)", "support": "보조"}[uncut_kind]
        rec_names: List[str] = list(stage.get(key_map[uncut_kind], []))[:3]

        top3_items: List[Dict[str, str]] = []
        for rname in rec_names:
            entry = _find_gem_entry(guide, rname)
            if entry:
                top3_items.append(
                    {
                        "name_ko": str(entry.get("name_ko", rname)),
                        "name_en": str(entry.get("name_en", "")),
                        "socket_target": str(entry.get("socket_target", "")),
                        "replaces": str(entry.get("replaces", "")),
                        "reason": str(entry.get("reason", "")),
                    }
                )
            else:
                top3_items.append({"name_ko": rname, "name_en": "", "socket_target": "", "replaces": "", "reason": ""})

        top_names_str = " · ".join(f"{i + 1}. {it['name_ko']}" for i, it in enumerate(top3_items))
        first = top3_items[0] if top3_items else {}
        lv_tag = f" (젬 Lv.{gem_level})" if gem_level is not None else ""
        stage_lbl = str(stage.get("label", f"Lv.{cur_lv} 구간"))

        summary_lines = [
            f"지금({stage_lbl}) 깎기 추천 {kind_ko} TOP 3: {top_names_str}" if top_names_str else f"{stage_lbl} 추천 {kind_ko} 젬을 선택하세요.",
            f"1순위 장착 위치: {first.get('socket_target', '메인 슬롯')}" if first else "",
            f"교체 안내: {first.get('replaces', '빈 슬롯 장착')}" if first else "",
        ]
        summary_lines = [ln for ln in summary_lines if ln]

        return {
            "is_uncut": True,
            "uncut_kind": uncut_kind,
            "gem_name": f"{gem_name}{lv_tag}",
            "raw_gem_name": gem_name,
            "name_en": {
                "skill": "Uncut Skill Gem",
                "support": "Uncut Support Gem",
                "spirit": "Uncut Spirit Gem",
            }.get(uncut_kind, "Uncut Skill Gem"),
            "gem_category": gem_category,
            "gem_level": gem_level,
            "quality": parsed["quality"],
            "gem_sockets": parsed["gem_sockets"],
            "corrupted": parsed["corrupted"],
            "verdict_badge": f"✅ 지금 깎기 추천 ({kind_ko} TOP 3)",
            "verdict_kind": "equip",
            "where_to_socket": first.get("socket_target", f"1순위 [{first.get('name_ko', '')}] 장착"),
            "replace_target": first.get("replaces", "빈 슬롯에 새로 장착"),
            "recommended_top3": top3_items,
            "recommended_supports": [],
            "stage_label": stage_lbl,
            "summary_lines": summary_lines,
        }

    # 2) 일반 스킬 / 정신력 / 보조 젬 평가
    entry = _find_gem_entry(guide, gem_name)
    if entry is None:
        return {
            "is_uncut": False,
            "uncut_kind": None,
            "gem_name": gem_name,
            "raw_gem_name": gem_name,
            "name_en": "",
            "gem_category": gem_category,
            "gem_level": gem_level,
            "quality": parsed["quality"],
            "gem_sockets": parsed["gem_sockets"],
            "corrupted": parsed["corrupted"],
            "verdict_badge": "⏭️ 이 빌드 불필요 (보관·판매)",
            "verdict_kind": "skip",
            "where_to_socket": "장착 불필요 (데드아이 아이스샷 빌드 미사용)",
            "replace_target": "교체 대상 없음",
            "recommended_top3": [],
            "recommended_supports": [],
            "stage_label": str(_find_stage_for_level(guide, cur_lv).get("label", "")),
            "summary_lines": [
                f"[{gem_name}]은(는) 현재 레인저 데드아이 아이스샷 빌드에서 쓰지 않는 젬입니다.",
                "창고 보관하거나 다른 캐릭터용·판매용으로 활용하세요.",
            ],
        }

    min_lv = int(entry.get("min_level", 1))
    max_lv = int(entry.get("max_level", 100))
    display_name = str(entry.get("name_ko", gem_name))
    name_en = str(entry.get("name_en", ""))
    socket_target = str(entry.get("socket_target", "메인 슬롯"))
    replaces = str(entry.get("replaces", "빈 슬롯에 새로 장착"))
    replace_action = str(entry.get("replace_action", "equip"))
    reason = str(entry.get("reason", ""))
    rec_supports = list(entry.get("recommended_supports", []))

    if cur_lv < min_lv:
        verdict_badge = f"⏳ 나중에 사용 (Lv.{min_lv} 보관)"
        verdict_kind = "keep"
        summary_lines = [
            f"현재 Lv.{cur_lv} → Lv.{min_lv} 전환 시 사용합니다. 창고에 꼭 보관하세요!",
            f"예정 위치: {socket_target}  |  교체: {replaces}",
            reason,
        ]
    elif cur_lv > max_lv:
        verdict_badge = "⏭️ 이전 구간 젬 (상위 젬 교체 권장)"
        verdict_kind = "skip"
        summary_lines = [
            f"[{display_name}]은(는) {entry.get('stage_range', '')}용 젬입니다 (현재 Lv.{cur_lv}).",
            f"안내: {replaces}",
            reason,
        ]
    elif replace_action == "replace":
        verdict_badge = "🔄 기존 젬과 교체 추천"
        verdict_kind = "replace"
        summary_lines = [
            f"교체 대상: {replaces}",
            f"장착 위치: {socket_target}",
            reason,
        ]
    else:
        verdict_badge = "✅ 바로 장착 추천"
        verdict_kind = "equip"
        summary_lines = [
            f"장착 위치: {socket_target}",
            f"교체 안내: {replaces}",
            reason,
        ]

    if rec_supports and verdict_kind in ("equip", "replace"):
        summary_lines.append(f"추천 보조젬: {', '.join(rec_supports[:4])}")

    summary_lines = [ln for ln in summary_lines if ln]

    return {
        "is_uncut": False,
        "uncut_kind": None,
        "gem_name": f"{display_name} ({name_en})" if name_en else display_name,
        "raw_gem_name": gem_name,
        "name_en": name_en,
        "gem_category": gem_category,
        "gem_level": gem_level,
        "quality": parsed["quality"],
        "gem_sockets": parsed["gem_sockets"],
        "corrupted": parsed["corrupted"],
        "verdict_badge": verdict_badge,
        "verdict_kind": verdict_kind,
        "where_to_socket": socket_target,
        "replace_target": replaces,
        "recommended_top3": [],
        "recommended_supports": rec_supports,
        "stage_label": str(entry.get("stage_range", "")),
        "summary_lines": summary_lines,
    }
