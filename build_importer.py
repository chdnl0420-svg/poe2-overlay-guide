"""POE2 빌드 가이드 URL 자동 파서 · 5,422노드 BFS 패시브 경로 생성기 · 프리셋 전환기.

표준 라이브러리(urllib, html.parser, re, json, collections, shutil)만 사용해
PyInstaller 단일 실행 파일과 100% 호환됩니다.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from html.parser import HTMLParser
import json
import math
from pathlib import Path
import re
import shutil
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse
from urllib.request import Request, urlopen


DEFAULT_PRESET_ID = "default_deadeye_iceshot"
ACTIVE_BUILD_PROFILE_FILE = "active_build_profile.json"
ACTIVE_BUILD_FILES = (
    "passive_progression.json",
    "passive_tree_layout.json",
    "item_eval_rules.json",
)


@dataclass
class ParsedBuildInfo:
    url: str
    build_name: str
    class_name: str
    ascendancy: str
    damage_profile: List[str] = field(default_factory=list)
    defense_profile: List[str] = field(default_factory=list)
    weapon_type: str = "bow"
    matched_notables: List[Dict[str, Any]] = field(default_factory=list)
    summary_text: str = ""


@dataclass
class BuildImportResult:
    ok: bool
    build_name: str
    class_name: str
    ascendancy: str
    matched_notable_count: int
    total_path_nodes: int
    preset_id: str
    message: str


class _HtmlTextExtractor(HTMLParser):
    """HTML에서 title, h1, meta description, 본문 텍스트를 안전하게 추출합니다."""

    SKIP_TAGS = {"script", "style", "noscript", "svg", "iframe"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._in_title = False
        self._in_h1 = False
        self.title_parts: List[str] = []
        self.h1_parts: List[str] = []
        self.meta_desc: str = ""
        self.og_title: str = ""
        self.body_parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS:
            self._skip_depth += 1
            return
        if t == "title":
            self._in_title = True
        elif t == "h1":
            self._in_h1 = True
        elif t == "meta":
            ad = {k.lower(): (v or "") for k, v in attrs}
            name = ad.get("name", "").lower()
            prop = ad.get("property", "").lower()
            content = ad.get("content", "").strip()
            if content:
                if name == "description" or prop == "og:description":
                    if not self.meta_desc:
                        self.meta_desc = content
                elif prop == "og:title":
                    if not self.og_title:
                        self.og_title = content

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if t == "title":
            self._in_title = False
        elif t == "h1":
            self._in_h1 = False

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        txt = data.strip()
        if not txt:
            return
        if self._in_title:
            self.title_parts.append(txt)
        if self._in_h1:
            self.h1_parts.append(txt)
        self.body_parts.append(txt)


# 클래스/전직 매핑 테이블 (우선순위: 전직명 직접 언급 > 클래스명)
_ASCENDANCY_TO_CLASS: List[Tuple[str, str, str]] = [
    ("deadeye", "Ranger", "Deadeye"),
    ("pathfinder", "Ranger", "Pathfinder"),
    ("invoker", "Monk", "Invoker"),
    ("acolyte of chayula", "Monk", "Acolyte of Chayula"),
    ("acolyte", "Monk", "Acolyte of Chayula"),
    ("stormweaver", "Sorceress", "Stormweaver"),
    ("chronomancer", "Sorceress", "Chronomancer"),
    ("infernalist", "Witch", "Infernalist"),
    ("blood mage", "Witch", "Blood Mage"),
    ("titan", "Warrior", "Titan"),
    ("warbringer", "Warrior", "Warbringer"),
    ("witchhunter", "Mercenary", "Witchhunter"),
    ("gemling", "Mercenary", "Gemling Legionnaire"),
    ("amazon", "Huntress", "Amazon"),
    ("ritualist", "Huntress", "Ritualist"),
]

_CLASS_KEYWORDS: List[Tuple[str, str, str]] = [
    ("ranger", "Ranger", "Deadeye"),
    ("monk", "Monk", "Invoker"),
    ("sorceress", "Sorceress", "Stormweaver"),
    ("witch", "Witch", "Infernalist"),
    ("warrior", "Warrior", "Titan"),
    ("mercenary", "Mercenary", "Witchhunter"),
    ("huntress", "Huntress", "Amazon"),
    ("shadow", "Shadow", "Shadow"),
    ("duelist", "Duelist", "Duelist"),
    ("druid", "Druid", "Druid"),
]

# all_passive_coords.json의 6개 start 노드 이름 매핑
_CLASS_TO_START_NAME: Dict[str, str] = {
    "Ranger": "RANGER",
    "Huntress": "RANGER",
    "Monk": "SIX",
    "Shadow": "SIX",
    "Sorceress": "WITCH",
    "Witch": "WITCH",
    "Druid": "TEMPLAR",
    "Warrior": "MARAUDER",
    "Mercenary": "DUELIST",
    "Duelist": "DUELIST",
}

_CLASS_KO_LABEL: Dict[str, str] = {
    "Ranger": "레인저",
    "Huntress": "헌트리스",
    "Monk": "몽크",
    "Shadow": "섀도우",
    "Sorceress": "소서리스",
    "Witch": "위치",
    "Druid": "드루이드",
    "Warrior": "워리어",
    "Mercenary": "머서너리",
    "Duelist": "듀얼리스트",
}

_DEFAULT_WEAPON_BY_CLASS: Dict[str, str] = {
    "Ranger": "bow",
    "Huntress": "spear",
    "Monk": "quarterstaff",
    "Shadow": "dagger",
    "Sorceress": "wand_staff",
    "Witch": "wand_staff",
    "Druid": "wand_staff",
    "Warrior": "mace",
    "Mercenary": "crossbow",
    "Duelist": "sword",
}

_DAMAGE_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "cold": ("cold", "ice", "freeze", "frost", "chill", "shatter", "얼음", "냉기", "동결"),
    "lightning": ("lightning", "shock", "spark", "arc", "thunder", "storm", "tempest", "번개", "감전", "스파크"),
    "fire": ("fire", "ignite", "burn", "flame", "incinerate", "화염", "점화"),
    "physical": ("physical", "bleed", "impale", "slam", "물리", "출혈"),
    "chaos": ("chaos", "poison", "wither", "contagion", "essence drain", "카오스", "중독"),
    "minion": ("minion", "skeleton", "arsonist", "sniper", "zombie", "소환수", "미니언"),
    "crit": ("crit", "critical", "치명타"),
}

_DEFENSE_PATTERNS: Dict[str, Tuple[str, ...]] = {
    "evasion": ("evasion", "deflect", "dodge", "회피"),
    "es": ("energy shield", "eldritch battery", "mind over matter", "grim feast", "에너지 보호막"),
    "armour": ("armour", "armor", "block", "방어도", "막기"),
    "life": ("maximum life", "life regen", "leech", "생명력"),
}

_PROFILE_NOTABLE_HINTS: Dict[str, Tuple[str, ...]] = {
    "cold": ("cold", "frost", "ice", "chill", "freeze", "winter", "glacier", "blizzard"),
    "lightning": ("lightning", "shock", "storm", "thunder", "arc", "tempest", "spark", "electr"),
    "fire": ("fire", "flame", "burn", "ignite", "ember", "pyro", "volcan"),
    "physical": ("physical", "heavy", "brutal", "bleed", "maim", "impact", "force"),
    "chaos": ("chaos", "poison", "toxic", "wither", "venom", "blight"),
    "minion": ("minion", "lord", "command", "necro", "undead", "pack"),
    "crit": ("crit", "deadly", "precision", "assassin", "heartseeker", "execution", "fatal"),
    "evasion": ("evasion", "reflex", "grace", "wind", "agile", "escape", "falcon"),
    "es": ("energy", "shield", "ward", "aegis", "subterfuge", "insight", "mind", "arcane", "mana"),
    "armour": ("armour", "iron", "steel", "fort", "bulwark", "titan", "juggernaut"),
    "life": ("life", "vital", "heart", "blood", "regen", "hardy"),
}


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return (slug[:42] or "custom_build")


def _clean_build_title(raw_title: str, url: str) -> str:
    t = re.sub(r"\s+", " ", (raw_title or "").strip())
    # 사이트 접미사 제거
    t = re.sub(
        r"\s*[-|–—]\s*(?:Mobalytics|Maxroll\.gg|Maxroll|PoE\s*2\s*Build\s*Guide|Path of Exile 2.*).*$",
        "",
        t,
        flags=re.IGNORECASE,
    ).strip()
    if t:
        return t[:80]
    path_seg = [seg for seg in urlparse(url).path.split("/") if seg]
    if path_seg:
        return path_seg[-1].replace("-", " ").replace("_", " ").title()[:80]
    return "POE2 커스텀 빌드"


def _load_all_passive_graph(data_dir: Path) -> Tuple[Dict[str, Dict[str, Any]], List[Tuple[str, str]]]:
    p = data_dir / "all_passive_coords.json"
    if not p.is_file():
        return {}, []
    raw = json.loads(p.read_text(encoding="utf-8-sig"))
    raw_nodes = raw.get("nodes", [])
    nodes: Dict[str, Dict[str, Any]] = {}
    if isinstance(raw_nodes, list):
        for n in raw_nodes:
            if isinstance(n, dict) and "id" in n:
                nid = str(n["id"])
                nodes[nid] = {
                    "id": nid,
                    "name": str(n.get("name", n.get("name_en", nid))),
                    "kind": str(n.get("kind", "small")),
                    "rx": float(n.get("rx", n.get("x", 0.0))),
                    "ry": float(n.get("ry", n.get("y", 0.0))),
                }
    elif isinstance(raw_nodes, dict):
        for nid, n in raw_nodes.items():
            if isinstance(n, dict):
                nodes[str(nid)] = {
                    "id": str(nid),
                    "name": str(n.get("name", n.get("name_en", nid))),
                    "kind": str(n.get("kind", "small")),
                    "rx": float(n.get("rx", n.get("x", 0.0))),
                    "ry": float(n.get("ry", n.get("y", 0.0))),
                }
    edges: List[Tuple[str, str]] = []
    for e in raw.get("edges", []):
        if isinstance(e, (list, tuple)) and len(e) >= 2:
            edges.append((str(e[0]), str(e[1])))
        elif isinstance(e, dict) and "from" in e and "to" in e:
            edges.append((str(e["from"]), str(e["to"])))
    return nodes, edges


def _find_start_node_id(class_name: str, nodes: Dict[str, Dict[str, Any]]) -> str:
    want = _CLASS_TO_START_NAME.get(class_name, "RANGER").upper()
    for nid, n in nodes.items():
        if n.get("kind") == "start" and n.get("name", "").upper() == want:
            return nid
    for nid, n in nodes.items():
        if n.get("kind") == "start":
            return nid
    return next(iter(nodes.keys()), "50459")


def _default_http_fetch(url: str) -> str:
    req = Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
            "Accept-Language": "en-US,en;q=0.9,ko;q=0.8",
        },
    )
    with urlopen(req, timeout=8) as resp:
        charset = resp.headers.get_content_charset() or "utf-8"
        return resp.read().decode(charset, errors="replace")


def fetch_and_parse_build_url(
    url: str,
    fetcher: Optional[Callable[[str], str]] = None,
    data_dir: Optional[Path] = None,
) -> ParsedBuildInfo:
    """Mobalytics/Maxroll/일반 POE2 빌드 가이드 URL을 가져와 빌드 메타와 실제 노터블을 추출합니다."""
    if not url or not url.strip().startswith(("http://", "https://")):
        raise ValueError("올바른 http:// 또는 https:// 빌드 가이드 URL을 입력해 주세요.")

    html_text = (fetcher or _default_http_fetch)(url.strip())
    parser = _HtmlTextExtractor()
    parser.feed(html_text)

    raw_title = parser.og_title or (" ".join(parser.h1_parts)) or (" ".join(parser.title_parts))
    build_name = _clean_build_title(raw_title, url)
    combined_header = f"{url} {raw_title} {parser.meta_desc}".lower()
    full_text = f"{raw_title}\n{parser.meta_desc}\n" + "\n".join(parser.body_parts)
    full_low = full_text.lower()

    # 1) 클래스 / 전직 판별
    class_name = "Ranger"
    ascendancy = "Deadeye"
    found_cls = False
    for kw, cls, asc in _ASCENDANCY_TO_CLASS:
        if kw in combined_header or kw in full_low:
            class_name, ascendancy = cls, asc
            found_cls = True
            break
    if not found_cls:
        for kw, cls, asc in _CLASS_KEYWORDS:
            if kw in combined_header or kw in full_low:
                class_name, ascendancy = cls, asc
                break

    # 2) 딜/방어/무기 프로필 판별
    damage_scores: List[Tuple[int, str]] = []
    for dmg, kws in _DAMAGE_PATTERNS.items():
        cnt = sum(full_low.count(k) for k in kws)
        if cnt > 0:
            damage_scores.append((cnt, dmg))
    damage_scores.sort(reverse=True)
    damage_profile = [d for _, d in damage_scores[:3]] or ["cold", "physical"]

    def_scores: List[Tuple[int, str]] = []
    for df, kws in _DEFENSE_PATTERNS.items():
        cnt = sum(full_low.count(k) for k in kws)
        if cnt > 0:
            def_scores.append((cnt, df))
    def_scores.sort(reverse=True)
    defense_profile = [d for _, d in def_scores[:2]]
    if "evasion" in defense_profile and "es" in defense_profile:
        defense_profile = ["evasion_es", "evasion", "es"]
    elif not defense_profile:
        defense_profile = ["evasion", "life"]

    weapon_type = _DEFAULT_WEAPON_BY_CLASS.get(class_name, "bow")
    if "quarterstaff" in full_low or "ice strike" in full_low or "tempest flurry" in full_low:
        weapon_type = "quarterstaff"
    elif "crossbow" in full_low or "석궁" in full_low:
        weapon_type = "crossbow"
    elif "bow" in full_low or "ice shot" in full_low or "lightning arrow" in full_low:
        weapon_type = "bow"
    elif any(k in full_low for k in ("wand", "staff", "spark", "archmage", "spell", "지팡이", "마법봉")):
        weapon_type = "wand_staff"
    elif any(k in full_low for k in ("mace", "hammer", "slam", "철퇴")):
        weapon_type = "mace"

    # 3) 실제 5,422개 패시브 트리 노터블/키스톤 대조
    d_dir = data_dir or (Path(__file__).resolve().parent / "data")
    nodes, _ = _load_all_passive_graph(d_dir)
    start_id = _find_start_node_id(class_name, nodes) if nodes else "50459"
    start_node = nodes.get(start_id, {"rx": 0.0, "ry": 0.0})
    sx, sy = float(start_node["rx"]), float(start_node["ry"])

    matched_notables: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()

    if nodes:
        candidates = [
            n
            for n in nodes.values()
            if n.get("kind") in ("notable", "keystone") and len(n.get("name", "")) >= 5
        ]
        # 긴 이름부터 매칭해 부분 문자열 오탐 방지
        candidates.sort(key=lambda n: len(n["name"]), reverse=True)
        for nd in candidates:
            nm = nd["name"]
            if nm.lower() in full_low:
                if re.search(rf"\b{re.escape(nm)}\b", full_text, re.IGNORECASE):
                    if nd["id"] not in seen_ids:
                        seen_ids.add(nd["id"])
                        dist = math.hypot(nd["rx"] - sx, nd["ry"] - sy)
                        matched_notables.append({**nd, "dist": round(dist, 1), "matched_from_text": True})

        # 매칭된 노터블이 12개 미만이면 클래스 시작점 근처에서 속성·방어 키워드 일치 노터블 자동 보강
        if len(matched_notables) < 12:
            hints: List[str] = []
            for key in damage_profile + defense_profile:
                hints.extend(_PROFILE_NOTABLE_HINTS.get(key, ()))
            scored_near: List[Tuple[int, float, Dict[str, Any]]] = []
            for nd in candidates:
                if nd["id"] in seen_ids:
                    continue
                dist = math.hypot(nd["rx"] - sx, nd["ry"] - sy)
                if dist > 2600:
                    continue
                nm_low = nd["name"].lower()
                hit = sum(1 for h in hints if h in nm_low)
                if hit > 0:
                    scored_near.append((hit, dist, nd))
            scored_near.sort(key=lambda item: (-item[0], item[1]))
            for _, dist, nd in scored_near:
                if len(matched_notables) >= 16:
                    break
                seen_ids.add(nd["id"])
                matched_notables.append({**nd, "dist": round(dist, 1), "matched_from_text": False})

        # 여전히 부족하면 시작점 최근접 노터블로 최소 10개 채움
        if len(matched_notables) < 10:
            near_any = sorted(
                (n for n in candidates if n["id"] not in seen_ids),
                key=lambda n: math.hypot(n["rx"] - sx, n["ry"] - sy),
            )
            for nd in near_any[: max(0, 10 - len(matched_notables))]:
                seen_ids.add(nd["id"])
                dist = math.hypot(nd["rx"] - sx, nd["ry"] - sy)
                matched_notables.append({**nd, "dist": round(dist, 1), "matched_from_text": False})

    matched_notables.sort(key=lambda n: n.get("dist", 9999.0))

    return ParsedBuildInfo(
        url=url.strip(),
        build_name=build_name,
        class_name=class_name,
        ascendancy=ascendancy,
        damage_profile=damage_profile,
        defense_profile=defense_profile,
        weapon_type=weapon_type,
        matched_notables=matched_notables[:24],
        summary_text=(parser.meta_desc or build_name)[:180],
    )


def _bfs_shortest_path(
    sources: Set[str],
    target: str,
    adj: Dict[str, List[str]],
) -> List[str]:
    """이미 확보된 트리 집합(sources)에서 목표 노터블(target)까지의 최단 경로를 BFS로 찾습니다."""
    if target in sources:
        return [target]
    q = deque(sources)
    parent: Dict[str, Optional[str]] = {s: None for s in sources}
    while q:
        cur = q.popleft()
        for nxt in adj.get(cur, ()):
            if nxt in parent:
                continue
            parent[nxt] = cur
            if nxt == target:
                path: List[str] = []
                node: Optional[str] = target
                while node is not None:
                    path.append(node)
                    node = parent[node]
                path.reverse()
                return path
            q.append(nxt)
    return []


def _build_item_eval_rules(parsed: ParsedBuildInfo) -> Dict[str, Any]:
    """추출된 빌드(무기·속성·방어 프로필)에 맞춰 item_eval_rules.json을 동적 생성합니다."""
    dmg = set(parsed.damage_profile)
    defn = set(parsed.defense_profile)

    # 주무기 슬롯 규칙
    weapon_mods: List[Dict[str, Any]] = []
    if parsed.weapon_type == "wand_staff":
        weapon_slot_key = "weapon"
        weapon_label = "마법봉 / 지팡이 (주무기)"
        weapon_kws = ["마법봉", "지팡이", "Wand", "Wands", "Staff", "Staves", "Focus", "집중구"]
        weapon_mods.extend(
            [
                {"pattern": r"모든\s*(?:번개|냉기|화염|주문)\s*스킬\s*레벨|Level\s+of\s+all\s+(?:Lightning|Cold|Fire|Spell)\s+Skills", "label": "주문/속성 스킬 레벨 +", "weight": 35},
                {"pattern": r"주문\s*피해.*증가|increased\s+Spell\s+Damage", "label": "주문 피해 % 증가", "weight": 28},
                {"pattern": r"시전\s*속도|Cast\s+Speed", "label": "시전 속도 증가", "weight": 25},
                {"pattern": r"최대\s*마나|마나\s*최대치|to\s+maximum\s+Mana", "label": "최대 마나", "weight": 22},
            ]
        )
        weapon_tip = "주문 빌드는 스킬 레벨 + > 주문/속성 피해 % > 시전 속도 > 최대 마나 순으로 챙기세요."
    elif parsed.weapon_type == "quarterstaff":
        weapon_slot_key = "weapon"
        weapon_label = "육척봉 (Quarterstaff)"
        weapon_kws = ["육척봉", "Quarterstaff", "Quarterstaves"]
        weapon_mods.extend(
            [
                {"pattern": r"물리\s*피해\s*\d+%\s*증가|increased\s+Physical\s+Damage", "label": "물리 피해 % 증가", "weight": 30},
                {"pattern": r"(?:물리|냉기|번개)\s*피해.*추가|Adds\s+\d+\s+to\s+\d+\s+(?:Physical|Cold|Lightning)\s+Damage", "label": "고정 물리/원소 피해 추가", "weight": 30},
                {"pattern": r"공격\s*속도|Attack\s+Speed", "label": "공격 속도 증가", "weight": 25},
                {"pattern": r"근접\s*스킬\s*레벨|Level\s+of\s+all\s+Melee\s+Skills", "label": "근접 스킬 레벨 +", "weight": 25},
            ]
        )
        weapon_tip = "육척봉은 높은 물리/원소 깡딜 + 공격 속도 + 치명타 확률이 핵심입니다."
    else:
        weapon_slot_key = "bow" if parsed.weapon_type == "bow" else "weapon"
        weapon_label = "활 (Bow)" if parsed.weapon_type == "bow" else f"주무기 ({parsed.weapon_type})"
        weapon_kws = ["활", "Bow", "Bows"] if parsed.weapon_type == "bow" else ["석궁", "Crossbow", "철퇴", "Mace", "창", "Spear", "검", "Sword", "활", "Bow"]
        weapon_mods.extend(
            [
                {"pattern": r"물리\s*피해\s*\d+%\s*증가|increased\s+Physical\s+Damage", "label": "물리 피해 % 증가", "weight": 28},
                {"pattern": r"물리\s*피해.*추가|Adds\s+\d+\s+to\s+\d+\s+Physical\s+Damage", "label": "물리 고정 피해", "weight": 26},
                {"pattern": r"공격\s*속도|Attack\s+Speed", "label": "공격 속도", "weight": 22},
                {"pattern": r"투사체\s*스킬.*레벨|Level\s+of\s+all\s+Projectile\s+Skills", "label": "투사체 스킬 레벨 +", "weight": 24},
            ]
        )
        weapon_tip = "캠페인 중 5~10레벨마다 기본 피해가 높은 무기로 교체하는 것이 가장 중요합니다."

    if "lightning" in dmg:
        weapon_mods.append({"pattern": r"번개\s*피해|Lightning\s+Damage", "label": "번개 피해 (핵심 속성)", "weight": 28})
    if "cold" in dmg:
        weapon_mods.append({"pattern": r"냉기\s*피해|Cold\s+Damage", "label": "냉기 피해 (핵심 속성)", "weight": 28})
    if "fire" in dmg:
        weapon_mods.append({"pattern": r"화염\s*피해|Fire\s+Damage", "label": "화염 피해 (핵심 속성)", "weight": 28})
    if "chaos" in dmg:
        weapon_mods.append({"pattern": r"카오스\s*피해|Chaos\s+Damage", "label": "카오스 피해 (핵심 속성)", "weight": 28})
    if "crit" in dmg or parsed.class_name in ("Monk", "Ranger", "Sorceress"):
        weapon_mods.append({"pattern": r"치명타|Critical", "label": "치명타 확률/피해", "weight": 22})

    es_w = 32 if ("es" in defn or "evasion_es" in defn) else 15
    ev_w = 28 if ("evasion" in defn or "evasion_es" in defn) else 14
    arm_w = 30 if "armour" in defn else 12

    armour_common = [
        {"pattern": r"생명력\s*최대치|최대\s*생명력|to\s+maximum\s+Life", "label": "최대 생명력", "weight": 30},
        {"pattern": r"화염\s*저항|냉기\s*저항|번개\s*저항|모든\s*원소\s*저항|Resistance", "label": "원소 저항", "weight": 26},
        {"pattern": r"에너지\s*보호막|Energy\s+Shield", "label": "에너지 보호막", "weight": es_w},
        {"pattern": r"회피|Evasion", "label": "회피", "weight": ev_w},
        {"pattern": r"방어도|Armour|Armor", "label": "방어도", "weight": arm_w},
    ]

    return {
        "build_name": f"{parsed.build_name} ({_CLASS_KO_LABEL.get(parsed.class_name, parsed.class_name)} {parsed.ascendancy})",
        "slots": {
            weapon_slot_key: {
                "label_ko": weapon_label,
                "class_keywords": weapon_kws,
                "good_mods": weapon_mods,
                "stage_tip": weapon_tip,
            },
            "helmet": {
                "label_ko": "투구 (Helmet)",
                "class_keywords": ["투구", "Helmet", "Helmets"],
                "good_mods": armour_common + [{"pattern": r"치명타|Critical", "label": "치명타 확률", "weight": 18}],
                "stage_tip": f"방어 핵심({', '.join(parsed.defense_profile)}) + 생명력 + 원소 저항 우선.",
            },
            "body_armour": {
                "label_ko": "갑옷 (Body Armour)",
                "class_keywords": ["갑옷", "Body Armour", "Body Armours"],
                "good_mods": armour_common + [{"pattern": r"정신력|Spirit", "label": "정신력(Spirit)", "weight": 24}],
                "stage_tip": "높은 주 방어 스탯 + 생명력 + 저항 + 정신력(Spirit)이 붙으면 최고입니다.",
            },
            "gloves": {
                "label_ko": "장갑 (Gloves)",
                "class_keywords": ["장갑", "Gloves"],
                "good_mods": [
                    {"pattern": r"공격\s*속도|시전\s*속도|Attack\s+Speed|Cast\s+Speed", "label": "공격/시전 속도", "weight": 28},
                    {"pattern": r"피해.*추가|Adds\s+\d+\s+to\s+\d+.*Damage", "label": "고정 피해 추가", "weight": 26},
                    {"pattern": r"생명력\s*최대치|최대\s*생명력|to\s+maximum\s+Life", "label": "최대 생명력", "weight": 24},
                    {"pattern": r"저항|Resistance", "label": "원소 저항", "weight": 22},
                ],
                "stage_tip": "장갑은 공격/시전 속도 + 고정 피해 + 생명력/저항 조합이 좋습니다.",
            },
            "boots": {
                "label_ko": "장화 (Boots)",
                "class_keywords": ["장화", "Boots"],
                "good_mods": [
                    {"pattern": r"이동\s*속도|Movement\s+Speed", "label": "이동 속도 (필수)", "weight": 45},
                    {"pattern": r"생명력\s*최대치|최대\s*생명력|to\s+maximum\s+Life", "label": "최대 생명력", "weight": 28},
                    {"pattern": r"저항|Resistance", "label": "원소 저항", "weight": 24},
                    {"pattern": r"에너지\s*보호막|회피|Energy\s+Shield|Evasion", "label": "회피/ES", "weight": max(es_w, ev_w) // 2},
                ],
                "stage_tip": "장화는 이동 속도(20~35%)가 최우선입니다.",
            },
            "ring": {
                "label_ko": "반지 (Ring)",
                "class_keywords": ["반지", "Ring", "Rings"],
                "good_mods": [
                    {"pattern": r"피해.*추가|Adds\s+\d+\s+to\s+\d+.*Damage", "label": "고정 피해 추가", "weight": 26},
                    {"pattern": r"생명력\s*최대치|최대\s*생명력|to\s+maximum\s+Life", "label": "최대 생명력", "weight": 25},
                    {"pattern": r"저항|Resistance", "label": "원소 저항", "weight": 25},
                    {"pattern": r"마나|Mana", "label": "마나/마나 재생", "weight": 20},
                    {"pattern": r"힘|지능|민첩|능력치|Strength|Intelligence|Dexterity|Attributes", "label": "부족 능력치", "weight": 18},
                ],
                "stage_tip": "반지는 부족한 저항·마나·능력치를 메우면서 딜을 보강합니다.",
            },
            "amulet": {
                "label_ko": "목걸이 (Amulet)",
                "class_keywords": ["목걸이", "Amulet", "Amulets"],
                "good_mods": [
                    {"pattern": r"스킬\s*레벨|Level\s+of\s+all.*Skills", "label": "스킬 레벨 +", "weight": 38},
                    {"pattern": r"정신력|Spirit", "label": "정신력(Spirit)", "weight": 32},
                    {"pattern": r"생명력\s*최대치|최대\s*생명력|to\s+maximum\s+Life", "label": "최대 생명력", "weight": 24},
                    {"pattern": r"저항|Resistance", "label": "원소 저항", "weight": 22},
                    {"pattern": r"치명타|Critical", "label": "치명타", "weight": 20},
                ],
                "stage_tip": "목걸이는 스킬 레벨 + 와 정신력(Spirit) 확보의 핵심 부위입니다.",
            },
            "belt": {
                "label_ko": "허리띠 (Belt)",
                "class_keywords": ["허리띠", "Belt", "Belts"],
                "good_mods": [
                    {"pattern": r"생명력\s*최대치|최대\s*생명력|to\s+maximum\s+Life", "label": "최대 생명력", "weight": 34},
                    {"pattern": r"저항|Resistance", "label": "원소 저항", "weight": 28},
                    {"pattern": r"힘|Strength", "label": "힘(Strength)", "weight": 18},
                    {"pattern": r"호부\s*슬롯|Charm\s+Slot", "label": "추가 호부 슬롯", "weight": 24},
                ],
                "stage_tip": "허리띠는 생명력 + 원소 저항 + 호부 슬롯을 챙기세요.",
            },
        },
    }


def generate_build_data(parsed: ParsedBuildInfo, data_dir: Path) -> Dict[str, Any]:
    """실제 5,422개 패시브 트리 BFS로 3종 JSON(layout, progression, eval_rules)을 자동 생성합니다."""
    nodes, edges = _load_all_passive_graph(data_dir)
    if not nodes:
        raise FileNotFoundError(f"패시브 트리 원본 좌표 파일이 없습니다: {data_dir / 'all_passive_coords.json'}")

    start_id = _find_start_node_id(parsed.class_name, nodes)
    start_node = nodes[start_id]
    sx, sy = float(start_node["rx"]), float(start_node["ry"])

    # 메인 트리 인접 리스트 (전직 노드 제외)
    adj: Dict[str, List[str]] = {}
    for a, b in edges:
        if a in nodes and b in nodes:
            if nodes[a].get("kind") == "ascendancy" or nodes[b].get("kind") == "ascendancy":
                continue
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)

    # BFS 최단 경로로 매칭된 노터블 순차 연결
    visited_tree: Set[str] = {start_id}
    ordered_path: List[str] = [start_id]
    connected_notables: List[Dict[str, Any]] = []

    for nd in parsed.matched_notables:
        tid = str(nd["id"])
        if tid not in adj and tid != start_id:
            continue
        seg = _bfs_shortest_path(visited_tree, tid, adj)
        if not seg:
            continue
        for step_id in seg:
            if step_id not in visited_tree:
                visited_tree.add(step_id)
                ordered_path.append(step_id)
        connected_notables.append(nd)

    # 6단계 분할
    stage_specs = [
        ("stage1_act1_2", "① 액트 1~2 초반 육성 (Lv.1~30)", 1, 30, 0.22),
        ("stage2_act3_core", "② 액트 3 핵심 스킬 전환 (Lv.31~45)", 31, 45, 0.42),
        ("stage3_act4_6_campaign", "③ 액트 4~6 캠페인 완성 (Lv.46~65)", 46, 65, 0.62),
        ("stage4_early_mapping", "④ 초반 아틀라스 맵핑 (Lv.66~79)", 66, 79, 0.78),
        ("stage5_endgame_swap", "⑤ 엔드게임 치명타/방어 전환 (Lv.80~89)", 80, 89, 0.90),
        ("stage6_highend", "⑥ 하이엔드 최종 완성 (Lv.90+)", 90, 100, 1.00),
    ]

    total_p = max(1, len(ordered_path))
    total_n = max(1, len(connected_notables))
    stage_overlays: Dict[str, Any] = {}
    progression_stages: List[Dict[str, Any]] = []

    prev_n_end = 0
    for idx, (sid, st_title, lv_min, lv_max, ratio) in enumerate(stage_specs):
        p_end = max(1, min(total_p, int(round(total_p * ratio))))
        n_end = max(prev_n_end, min(total_n, int(round(total_n * ratio))))
        cur_notables = connected_notables[prev_n_end:n_end]
        if not cur_notables and connected_notables:
            cur_notables = [connected_notables[min(n_end - 1, len(connected_notables) - 1)]]

        active_path = ordered_path[:p_end]
        next_ids = [str(n["id"]) for n in cur_notables[:5]]
        respec_remove_ids: List[str] = []
        respec_add_ids: List[str] = []
        respec_remove_desc: List[Dict[str, str]] = []
        respec_add_desc: List[Dict[str, str]] = []

        # 5단계(Lv.80)에서 초반 경유 노드 일부 → 후반 핵심 노터블 리스펙 가이드 자동 생성
        if idx == 4 and len(connected_notables) >= 6:
            early_cand = connected_notables[0]
            late_cand = cur_notables[0]
            respec_remove_ids = [str(early_cand["id"])]
            respec_add_ids = [str(late_cand["id"])]
            respec_remove_desc = [
                {"name_ko": early_cand["name"], "name_en": early_cand["name"], "reason": "초반 육성용 노드를 후반 고효율 노드로 전환"}
            ]
            respec_add_desc = [
                {"name_ko": late_cand["name"], "name_en": late_cand["name"], "reason": f"{parsed.ascendancy} 엔드게임 핵심 딜/생존 증폭"}
            ]

        stage_overlays[sid] = {
            "title": st_title,
            "active_path": active_path,
            "next_nodes": next_ids,
            "respec_remove": respec_remove_ids,
            "respec_add": respec_add_ids,
        }

        take_next_list = [
            {
                "name_ko": n["name"],
                "name_en": n["name"],
                "reason": (
                    "가이드 원문 핵심 추천 노터블"
                    if n.get("matched_from_text")
                    else f"{'/'.join(parsed.damage_profile[:2])}·{'/'.join(parsed.defense_profile[:1])} 시너지 보강"
                ),
            }
            for n in cur_notables[:5]
        ]
        progression_stages.append(
            {
                "id": sid,
                "title": st_title,
                "level_min": lv_min,
                "level_max": lv_max,
                "summary": f"{parsed.build_name} ({parsed.ascendancy}) — {', '.join(parsed.damage_profile[:2])} / {', '.join(parsed.defense_profile[:1])} 중심 {st_title}",
                "take_next": take_next_list,
                "respec_remove": respec_remove_desc,
                "respec_add": respec_add_desc,
                "ascendancy_tip": f"{_CLASS_KO_LABEL.get(parsed.class_name, parsed.class_name)} 전직: {parsed.ascendancy} 핵심 전직 노드 순차 확보",
                "anoint_tip": f"추천 성유: {connected_notables[-1]['name']}" if connected_notables else "빌드 핵심 노터블 성유 추천",
            }
        )
        prev_n_end = n_end

    # layout용 노드/엣지 (선택된 경로 + 시작점 기준 상대 좌표 보정)
    path_set = set(ordered_path)
    layout_nodes: List[Dict[str, Any]] = []
    for nid in ordered_path:
        nd = nodes[nid]
        layout_nodes.append(
            {
                "id": nid,
                "name_ko": f"{_CLASS_KO_LABEL.get(parsed.class_name, parsed.class_name)} 시작점" if nid == start_id else nd["name"],
                "name_en": nd["name"],
                "x": round(nd["rx"] - sx, 2),
                "y": round(nd["ry"] - sy, 2),
                "rx": round(nd["rx"] - sx, 2),
                "ry": round(nd["ry"] - sy, 2),
                "kind": nd["kind"],
            }
        )
    layout_edges = [[a, b] for a, b in edges if a in path_set and b in path_set]

    passive_tree_layout = {
        "origin_label_ko": f"{_CLASS_KO_LABEL.get(parsed.class_name, parsed.class_name)} 시작점",
        "origin_node_id": start_id,
        "source": parsed.url,
        "default_scale": 0.27,
        "nodes": layout_nodes,
        "edges": layout_edges,
        "stage_overlays": stage_overlays,
    }

    passive_progression = {
        "build_name": f"{parsed.build_name} ({parsed.ascendancy})",
        "source_url": parsed.url,
        "stages": progression_stages,
    }

    item_eval_rules = _build_item_eval_rules(parsed)

    return {
        "passive_tree_layout.json": passive_tree_layout,
        "passive_progression.json": passive_progression,
        "item_eval_rules.json": item_eval_rules,
        "total_path_nodes": len(ordered_path),
        "connected_notable_count": len(connected_notables),
    }


def ensure_default_preset_backup(data_dir: Path) -> Path:
    """최초 실행 시 기본 데드아이 아이스샷 빌드를 data/presets/default_deadeye_iceshot/에 백업합니다."""
    preset_dir = data_dir / "presets" / DEFAULT_PRESET_ID
    meta_path = preset_dir / "meta.json"
    if meta_path.is_file():
        return preset_dir

    preset_dir.mkdir(parents=True, exist_ok=True)
    for fname in ACTIVE_BUILD_FILES:
        src = data_dir / fname
        if src.is_file():
            shutil.copy2(src, preset_dir / fname)

    meta = {
        "preset_id": DEFAULT_PRESET_ID,
        "build_name": "POE2 1.0 레인저 데드아이 아이스샷 (기본)",
        "class_name": "Ranger",
        "ascendancy": "Deadeye",
        "source_url": "builtin:default_deadeye_iceshot",
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return preset_dir


def list_build_presets(data_dir: Path) -> List[Dict[str, Any]]:
    """저장된 모든 빌드 프리셋 목록을 반환합니다."""
    ensure_default_preset_backup(data_dir)
    presets_root = data_dir / "presets"
    result: List[Dict[str, Any]] = []
    if not presets_root.is_dir():
        return result
    for sub in sorted(presets_root.iterdir()):
        if not sub.is_dir():
            continue
        meta_file = sub / "meta.json"
        if meta_file.is_file():
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8-sig"))
                meta.setdefault("preset_id", sub.name)
                result.append(meta)
                continue
            except Exception:
                pass
        result.append({"preset_id": sub.name, "build_name": sub.name, "class_name": "", "ascendancy": ""})
    return result


def switch_build_preset(preset_id: str, data_dir: Path) -> BuildImportResult:
    """저장된 프리셋을 data/ 활성 빌드로 즉시 전환합니다."""
    ensure_default_preset_backup(data_dir)
    preset_dir = data_dir / "presets" / preset_id
    if not preset_dir.is_dir():
        return BuildImportResult(
            ok=False,
            build_name="",
            class_name="",
            ascendancy="",
            matched_notable_count=0,
            total_path_nodes=0,
            preset_id=preset_id,
            message=f"프리셋을 찾을 수 없습니다: {preset_id}",
        )

    for fname in ACTIVE_BUILD_FILES:
        src = preset_dir / fname
        if src.is_file():
            shutil.copy2(src, data_dir / fname)

    active_profile_dest = data_dir / ACTIVE_BUILD_PROFILE_FILE
    if preset_id == DEFAULT_PRESET_ID:
        if active_profile_dest.is_file():
            try:
                active_profile_dest.unlink()
            except OSError:
                pass
    else:
        src_prof = preset_dir / ACTIVE_BUILD_PROFILE_FILE
        if src_prof.is_file():
            shutil.copy2(src_prof, active_profile_dest)

    meta: Dict[str, Any] = {}
    meta_file = preset_dir / "meta.json"
    if meta_file.is_file():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8-sig"))
        except Exception:
            meta = {}

    return BuildImportResult(
        ok=True,
        build_name=str(meta.get("build_name", preset_id)),
        class_name=str(meta.get("class_name", "")),
        ascendancy=str(meta.get("ascendancy", "")),
        matched_notable_count=int(meta.get("matched_notable_count", 0)),
        total_path_nodes=int(meta.get("total_path_nodes", 0)),
        preset_id=preset_id,
        message=f"'{meta.get('build_name', preset_id)}' 프리셋으로 전환 완료!",
    )


def apply_imported_build(
    url: str,
    data_dir: Path,
    fetcher: Optional[Callable[[str], str]] = None,
) -> BuildImportResult:
    """URL에서 빌드를 파싱·생성해 프리셋 저장 후 즉시 data/ 활성 빌드로 적용합니다."""
    try:
        ensure_default_preset_backup(data_dir)
        parsed = fetch_and_parse_build_url(url, fetcher=fetcher, data_dir=data_dir)
        gen = generate_build_data(parsed, data_dir=data_dir)

        preset_id = _slugify(f"{parsed.ascendancy}_{parsed.build_name}")
        preset_dir = data_dir / "presets" / preset_id
        preset_dir.mkdir(parents=True, exist_ok=True)

        for fname in ACTIVE_BUILD_FILES:
            payload = json.dumps(gen[fname], ensure_ascii=False, indent=2)
            (preset_dir / fname).write_text(payload, encoding="utf-8")
            (data_dir / fname).write_text(payload, encoding="utf-8")

        meta = {
            "preset_id": preset_id,
            "build_name": parsed.build_name,
            "class_name": parsed.class_name,
            "ascendancy": parsed.ascendancy,
            "damage_profile": parsed.damage_profile,
            "defense_profile": parsed.defense_profile,
            "matched_notable_count": gen["connected_notable_count"],
            "total_path_nodes": gen["total_path_nodes"],
            "source_url": parsed.url,
        }
        (preset_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

        profile = _build_active_profile(parsed, gen, preset_id)
        prof_json = json.dumps(profile, ensure_ascii=False, indent=2)
        (preset_dir / ACTIVE_BUILD_PROFILE_FILE).write_text(prof_json, encoding="utf-8")
        (data_dir / ACTIVE_BUILD_PROFILE_FILE).write_text(prof_json, encoding="utf-8")

        return BuildImportResult(
            ok=True,
            build_name=parsed.build_name,
            class_name=parsed.class_name,
            ascendancy=parsed.ascendancy,
            matched_notable_count=gen["connected_notable_count"],
            total_path_nodes=gen["total_path_nodes"],
            preset_id=preset_id,
            message=(
                f"'{parsed.build_name}' ({parsed.class_name} / {parsed.ascendancy}) 적용 완료! "
                f"(노터블 {gen['connected_notable_count']}개 · 경로 {gen['total_path_nodes']}노드)"
            ),
        )
    except Exception as exc:
        return BuildImportResult(
            ok=False,
            build_name="",
            class_name="",
            ascendancy="",
            matched_notable_count=0,
            total_path_nodes=0,
            preset_id="",
            message=f"빌드 가져오기 실패: {exc}",
        )


_KNOWN_SKILL_CATALOG: Tuple[Tuple[str, Tuple[str, ...], str, List[str], str], ...] = (
    ("얼음 화살", ("ice shot", "얼음 화살"), "메인", ["빠른 공격 I", "냉기 조율", "결빙", "원소 병기 I"], "#5FD3FF"),
    ("번개 화살", ("lightning arrow", "번개 화살"), "메인", ["빠른 공격 I", "다중 사격 I", "번개 조율", "원소 병기 I"], "#5FD3FF"),
    ("피뢰침", ("lightning rod", "피뢰침"), "보스", ["과증폭", "원소 집중", "범위 집중"], "#FFE28A"),
    ("얼어붙는 포화", ("freezing salvo", "얼어붙는 포화"), "보스", ["모래시계", "냉기 조율", "원소 병기 I"], "#FFE28A"),
    ("저격", ("snipe", "저격"), "보스", ["모래시계", "원소 병기 I", "초치명타"], "#FFE28A"),
    ("불꽃 (Spark)", ("spark", "불꽃"), "메인", ["관통 I", "번개 조율", "효율 I", "원소 집중"], "#5FD3FF"),
    ("폭풍의 보주 (Orb of Storms)", ("orb of storms", "폭풍의 보주"), "보스", ["과증폭", "범위 집중", "번개 조율"], "#FFE28A"),
    ("번개 전도체 (Lightning Conduit)", ("lightning conduit", "번개 전도체"), "보스", ["원소 집중", "과증폭", "효율 I"], "#FFE28A"),
    ("서리 폭탄 (Frost Bomb)", ("frost bomb", "서리 폭탄"), "보스", ["범위 집중", "냉기 조율", "효율 I"], "#7DD3FC"),
    ("화염구 (Fireball)", ("fireball", "화염구"), "메인", ["다중 사격 I", "원소 집중", "과증폭"], "#FB923C"),
    ("가스 화살", ("gas arrow", "가스 화살"), "메인", ["다중 사격 I", "빠른 공격 I", "범위 집중"], "#34D399"),
    ("화살비", ("rain of arrows", "화살비"), "메인", ["빠른 공격 I", "범위 집중", "원소 병기 I"], "#5FD3FF"),
    ("폭발 화살", ("explosive shot", "detonating arrow", "폭발 화살"), "메인", ["다중 사격 I", "원소 병기 I", "빠른 공격 I"], "#FB923C"),
)

_KNOWN_SPIRIT_CATALOG: Tuple[Tuple[str, Tuple[str, ...], str, str], ...] = (
    ("얼음의 전령", ("herald of ice", "얼음의 전령"), "동결 적 연쇄 폭발 · 맵핑 핵심 전령", "#5FD3FF"),
    ("천둥의 전령", ("herald of thunder", "천둥의 전령"), "감전 적 처치 시 번개 낙하 · 맵핑 보조", "#FFE28A"),
    ("바람의 무희", ("wind dancer", "바람의 무희"), "회피 대폭 증가 · 근접 피격 반격", "#6EE7B7"),
    ("혼의 춤", ("ghost dance", "혼의 춤"), "회피 비례 에너지 보호막 즉시 회복", "#C4B5FD"),
    ("전투 격분", ("combat frenzy", "전투 격분"), "상태 이상 부여 시 격분 충전 자동 수급", "#FDE68A"),
    ("대마법사 (Archmage)", ("archmage", "대마법사"), "최대 마나 비례 번개 주문 피해 추가", "#5FD3FF"),
    ("얼음의 장벽 / 마나 잔존물", ("mana remnants", "마나 잔존물"), "감전/처치 시 마나 잔존물 생성 및 회복", "#7DD3FC"),
)

_KNOWN_UNIQUE_CATALOG: Tuple[Tuple[str, int, str, Tuple[str, ...], str], ...] = (
    ("bow", 1, "과부우박", ("widowhail", "과부우박"), "화살통 옵션 최대 250% 증폭"),
    ("helmet", 1, "금테", ("goldrim", "금테"), "모든 원소 저항 대폭 확보"),
    ("helmet", 27, "전율강철", ("thrillsteel", "전율강철"), "상시 맹공(공속·이속 +15%)"),
    ("body", 1, "여우 그림자", ("foxshade", "여우 그림자"), "최대 생명력 시 이동 속도 +10%"),
    ("body", 11, "유령의 몸서리", ("ghostwrithe", "유령의 몸서리"), "생명력 50%→에너지 보호막 전환"),
    ("boots", 1, "방랑벽", ("wanderlust", "방랑벽"), "이동 속도 +20% · 감속 면역"),
    ("ring1", 1, "검은 심장", ("blackheart", "검은 심장"), "초반 플랫 피해 · 위협 효과"),
    ("gloves", 16, "록토니얼의 손길", ("lochtonial", "록토니얼"), "공격 속도 +15% · 처치 시 회복"),
)


def _build_active_profile(parsed: ParsedBuildInfo, gen: Dict[str, Any], preset_id: str) -> Dict[str, Any]:
    """임포트된 URL 빌드에서 스킬/정신력 젬/유니크/슬롯 핵심 스탯/패시브 프로필을 생성합니다."""
    blob = f"{parsed.build_name} {parsed.class_name} {parsed.ascendancy} {parsed.summary_text}".lower()

    skills: List[Dict[str, Any]] = []
    for name, aliases, role, supports, color in _KNOWN_SKILL_CATALOG:
        if any(a in blob for a in aliases):
            skills.append({"skill": name, "role": role, "supports": list(supports), "color": color})
    if not skills:
        dmg = ", ".join(parsed.damage_profile[:2]) if parsed.damage_profile else "핵심 피해"
        skills.append(
            {
                "skill": parsed.build_name,
                "role": "메인",
                "supports": ["빠른 공격 I", "원소 병기 I", "원소 집중", "효율 I"],
                "color": "#5FD3FF",
            }
        )
        skills.append(
            {
                "skill": f"{parsed.ascendancy} 보조/보스 스킬 ({dmg})",
                "role": "보스",
                "supports": ["과증폭", "범위 집중", "모래시계"],
                "color": "#FFE28A",
            }
        )

    spirit_gems: List[Dict[str, Any]] = []
    for name, aliases, desc, color in _KNOWN_SPIRIT_CATALOG:
        if any(a in blob for a in aliases):
            spirit_gems.append({"rank": len(spirit_gems) + 1, "name": name, "desc": desc, "color": color})
    if not spirit_gems:
        spirit_gems.append(
            {"rank": 1, "name": "바람의 무희", "desc": f"{parsed.ascendancy} 생존/유틸 추천 정신력 젬", "color": "#6EE7B7"}
        )

    recommended_uniques: Dict[str, List[List[Any]]] = {}
    for slot_key, min_lv, ko_name, aliases, note in _KNOWN_UNIQUE_CATALOG:
        if any(a in blob for a in aliases):
            recommended_uniques.setdefault(slot_key, []).append([min_lv, ko_name, note])

    slot_core_stats: Dict[str, str] = {}
    rules_slots = (gen.get("item_eval_rules.json") or {}).get("slots", {})
    slot_map = {
        "bow": "bow",
        "quiver": "quiver",
        "helmet": "helmet",
        "body_armour": "body",
        "gloves": "gloves",
        "boots": "boots",
        "amulet": "amulet",
        "ring": "ring1",
        "belt": "belt",
    }
    for rule_k, pd_k in slot_map.items():
        cfg = rules_slots.get(rule_k)
        if isinstance(cfg, dict):
            mods = [str(m.get("label", "")) for m in (cfg.get("good_mods") or [])[:4] if m.get("label")]
            if mods:
                slot_core_stats[pd_k] = " + ".join(mods)

    layout = gen.get("passive_tree_layout.json") or {}
    return {
        "is_default": False,
        "preset_id": preset_id,
        "build_name": parsed.build_name,
        "class_name": parsed.class_name,
        "ascendancy": parsed.ascendancy,
        "weapon_type": parsed.weapon_type,
        "damage_profile": list(parsed.damage_profile),
        "defense_profile": list(parsed.defense_profile),
        "source_url": parsed.url,
        "skills": skills[:5],
        "spirit_gems": spirit_gems[:3],
        "recommended_uniques": recommended_uniques,
        "slot_core_stats": slot_core_stats,
        "origin_node_id": str(layout.get("origin_node_id", "50459")),
        "path_node_ids": [str(n.get("id")) for n in (layout.get("nodes") or []) if n.get("id")],
    }


def load_active_build_profile(data_dir: Path) -> Optional[Dict[str, Any]]:
    """현재 활성 커스텀 빌드 프로필(data/active_build_profile.json)을 로드합니다. 기본 빌드면 None 반환."""
    p = Path(data_dir) / ACTIVE_BUILD_PROFILE_FILE
    if not p.is_file():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8-sig"))
        if isinstance(raw, dict) and not raw.get("is_default", False):
            return raw
    except Exception:
        pass
    return None
