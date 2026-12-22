"""POE2 구역 연결 그래프 · BFS 최단 경로 · 무관 구역 경고 · 영구 보상 · 목표 유형 라우터.

- 순수 Python 표준 라이브러리만 사용하며 UI/네트워크에 의존하지 않습니다.
- data/acts_zones.json 의 양방향 connected_zones 그래프로 현재 구역 -> 퀘스트 목표 구역까지의
  BFS 최단 경로를 계산해:
  1) 정상 경유지(A -> B -> C): 경고 없이 '경유지 통과 중 -> 다음 출구' 안내
  2) 무관 구역/막다른 샛길(예: 그렐우드 목표인데 붉은 계곡 진입): 즉시 경고 배너 + 되돌아갈 출구 안내
  3) 목표 구역(on_target): 퀘스트 텍스트에서 목표 유형(맵 입구 / 몬스터·보스 / 오브젝트)과 대상을 추출
  4) 영구 보상(냉기 저항, 패시브 포인트, 정신력, 최대 생명력 등) 자동 첨부
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple


_DEFAULT_GOAL_TYPE_KO: Dict[str, str] = {
    "entrance": "맵 입구",
    "boss": "몬스터·보스",
    "object": "오브젝트",
    "npc": "마을 복귀",
}

_BOSS_KEYWORDS: Tuple[str, ...] = (
    "처치",
    "쓰러뜨",
    "격파",
    "사냥",
    "보스",
    "베이라",
    "포식자",
    "라클란",
    "까마귀 종",
    "크로우벨",
    "안개 속의 왕",
    "처형자",
    "양초의 대가",
    "캔들마스",
    "지오노르",
    "발발라",
    "카발라",
    "자만라",
    "도리아니",
    "드래븐",
    "아시니아",
)

# 메인 스토리 진행상 반드시 처치해야 하는 필수 보스 키워드
MAIN_STORY_BOSS_KEYWORDS: Tuple[str, ...] = (
    "부풀어 오른 방앗간 주인",
    "방앗간 주인",
    "라클란",
    "드래븐",
    "아시니아",
    "처형자",
    "지오노르",
    "라스브레이커",
    "발발라",
    "루드자",
    "자만라",
    "야만라",
    "블랙조",
    "바이퍼 나푸아치",
    "나푸아치",
    "도리아니",
    "시련의 대가",
)

_OBJECT_KEYWORDS: Tuple[str, ...] = (
    "제단",
    "유물",
    "열쇠",
    "상자",
    "석판",
    "류트",
    "도구",
    "약병",
    "룬",
    "회수",
    "수집",
    "해방",
    "활성화",
    "정화",
)

_ENTRANCE_KEYWORDS: Tuple[str, ...] = (
    "입구",
    "이동",
    "진입",
    "들어가",
    "통과",
    "가는 길",
    "출구",
)

_TOWN_KEYWORDS: Tuple[str, ...] = (
    "우나에게",
    "핀에게",
    "렌리에게",
    "신에게",
    "바릭에게",
    "가져가기",
    "전달",
    "돌아가기",
    "대화하기",
    "대화",
    "보고",
    "반납",
    "마을로",
)


@dataclass
class ZoneRouteAdvice:
    status: str  # "on_target" | "transit" | "wrong_zone" | "neutral" | "town"
    current_zone: str
    target_zones: List[str] = field(default_factory=list)
    shortest_path: List[str] = field(default_factory=list)
    next_exit_zone: str = ""
    goal_type: str = "탐색"  # "맵 입구" | "몬스터·보스" | "오브젝트" | "경유지 출구" | "마을 복귀" | "탐색"
    goal_target: str = ""
    permanent_reward: str = ""
    layout_hint: str = ""
    banner_title: str = ""
    banner_detail: str = ""
    is_wrong_zone: bool = False


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _build_name_index(zones: Sequence[Dict[str, Any]]) -> Tuple[Dict[str, str], Dict[str, Dict[str, Any]], List[Tuple[str, str]]]:
    """구역명(한글·영문·별칭) -> 공식 name_ko 매핑과 최장 일치 탐색용 리스트를 생성합니다."""
    norm_to_canonical: Dict[str, str] = {}
    by_canonical: Dict[str, Dict[str, Any]] = {}
    search_pairs: List[Tuple[str, str]] = []

    for z in zones:
        if not isinstance(z, dict):
            continue
        canonical = str(z.get("name_ko") or "").strip()
        if not canonical:
            continue
        by_canonical[canonical] = z
        names = [canonical, str(z.get("name_en") or "").strip()] + [
            str(a).strip() for a in (z.get("aliases_ko") or []) if str(a).strip()
        ]
        for nm in names:
            k = _norm(nm)
            if k:
                norm_to_canonical[k] = canonical
                search_pairs.append((k, canonical))

    # 긴 구역명 우선 매칭 (예: '클리어펠 야영지'가 '클리어펠'보다 먼저 매칭되도록)
    search_pairs.sort(key=lambda pair: len(pair[0]), reverse=True)
    return norm_to_canonical, by_canonical, search_pairs


def resolve_zone_name(name: str, zones: Sequence[Dict[str, Any]]) -> str:
    """입력 구역명(별칭/영문 포함)을 acts_zones.json의 공식 name_ko로 정규화합니다."""
    if not name:
        return ""
    norm_to_canonical, _, search_pairs = _build_name_index(zones)
    key = _norm(name)
    if key in norm_to_canonical:
        return norm_to_canonical[key]
    for k, canonical in search_pairs:
        if k and (k in key or key in k):
            return canonical
    return name.strip()


def build_zone_graph(zones: Sequence[Dict[str, Any]]) -> Dict[str, List[str]]:
    """zones 목록에서 양방향(무방향) 구역 연결 인접 리스트를 구성합니다."""
    norm_to_canonical, by_canonical, _ = _build_name_index(zones)
    adj: Dict[str, Set[str]] = {c: set() for c in by_canonical}

    for canonical, z in by_canonical.items():
        for nb in z.get("connected_zones") or []:
            nb_norm = _norm(str(nb))
            nb_canon = norm_to_canonical.get(nb_norm)
            if nb_canon and nb_canon != canonical:
                adj.setdefault(canonical, set()).add(nb_canon)
                adj.setdefault(nb_canon, set()).add(canonical)

    return {k: sorted(v) for k, v in adj.items()}


def find_shortest_path(
    start_zone: str,
    goal_zone: str,
    zones: Sequence[Dict[str, Any]],
) -> List[str]:
    """start_zone에서 goal_zone까지의 BFS 최단 경로(공식 name_ko 리스트)를 반환합니다."""
    start = resolve_zone_name(start_zone, zones)
    goal = resolve_zone_name(goal_zone, zones)
    if not start or not goal:
        return []
    if start == goal:
        return [start]

    graph = build_zone_graph(zones)
    if start not in graph or goal not in graph:
        return []

    visited: Set[str] = {start}
    queue: deque[List[str]] = deque([[start]])
    while queue:
        path = queue.popleft()
        node = path[-1]
        for nb in graph.get(node, []):
            if nb == goal:
                return path + [nb]
            if nb not in visited:
                visited.add(nb)
                queue.append(path + [nb])
    return []


def _quest_text_lines(active_quests: Sequence[Any]) -> List[str]:
    lines: List[str] = []
    for q in active_quests or []:
        if isinstance(q, dict):
            title = str(q.get("title") or "").strip()
            obj = str(q.get("objective") or "").strip()
            joined = f"{title}: {obj}".strip(": ")
            if joined:
                lines.append(obj or joined)
        elif isinstance(q, str) and q.strip():
            lines.append(q.strip())
    return lines


def _extract_zones_in_order(text: str, search_pairs: List[Tuple[str, str]]) -> List[str]:
    """텍스트에 등장하는 구역명을 등장 순서대로(중복·부분겹침 제거) 추출합니다."""
    norm_text = _norm(text)
    if not norm_text:
        return []

    matches: List[Tuple[int, int, str]] = []
    occupied: List[Tuple[int, int]] = []

    for key, canonical in search_pairs:
        if len(key) < 2:
            continue
        start = 0
        while True:
            idx = norm_text.find(key, start)
            if idx < 0:
                break
            end = idx + len(key)
            # 이미 더 긴 구역명(예: '클리어펠 야영지')이 점유한 구간이면 건너뜀
            if not any(not (end <= s or idx >= e) for s, e in occupied):
                occupied.append((idx, end))
                matches.append((idx, end, canonical))
            start = end

    matches.sort(key=lambda item: item[0])
    ordered: List[str] = []
    for _, _, canonical in matches:
        if canonical not in ordered:
            ordered.append(canonical)
    return ordered


def is_optional_no_reward_boss(
    goal_target: str,
    permanent_reward: str = "",
    objective_text: str = "",
) -> bool:
    """메인 스토리 필수 보스도 아니고 영구 보상도 없으며 활성 퀘스트 문구에도 명시되지 않은 '보상 없는 선택 보스' 여부."""
    target = (goal_target or "").strip()
    if not target:
        return False
    low_target = target.lower()
    if any(kw.lower() in low_target for kw in MAIN_STORY_BOSS_KEYWORDS):
        return False
    if (permanent_reward or "").strip():
        return False
    obj_low = (objective_text or "").strip().lower()
    if obj_low:
        if low_target in obj_low:
            return False
        # 2글자 이상 핵심 단어 매칭 시 활성 퀘스트에 명시된 보스로 인정
        for tok in re.findall(r"[가-힣a-z0-9]{2,}", low_target):
            if tok in obj_low:
                return False
    return True


def _fallback_next_exit_or_explore(
    cur_meta: Optional[Dict[str, Any]],
    by_canonical: Optional[Dict[str, Dict[str, Any]]] = None,
    prev_canon: str = "",
) -> Tuple[str, str]:
    """보상 없는 선택 보스를 제외했을 때 다음 연결 메인 구역 출구 또는 탐색으로 대체합니다."""
    if not cur_meta:
        return "탐색", ""
    connected = [str(z).strip() for z in (cur_meta.get("connected_zones") or []) if str(z).strip()]
    if not connected:
        return "탐색", ""
    non_prev = [z for z in connected if z != prev_canon] or connected
    if by_canonical:
        non_town = [z for z in non_prev if not bool(by_canonical.get(z, {}).get("is_town", False))]
        if non_town:
            return "맵 입구", f"{non_town[0]} 입구"
    return "맵 입구", f"{non_prev[0]} 입구"


def _extract_goal_type_and_target(
    objective: str,
    mentioned_zones: List[str],
    cur_meta: Optional[Dict[str, Any]] = None,
) -> Tuple[str, str]:
    """퀘스트 목표 문장에서 목표 유형(마을 복귀/맵 입구/몬스터·보스/오브젝트/탐색)과 구체적 대상 이름을 추출합니다.

    - objective 문장이 비어 있지 않을 때는 절대 cur_meta['default_goal_target']으로 덮어쓰지 않습니다.
    - '우나에게 류트 가져가기' 같은 NPC 보고·전달 패턴을 오브젝트보다 먼저 판별해 '마을 복귀'로 분류합니다.
    """
    text = (objective or "").strip()
    if not text:
        if cur_meta:
            g_type = _DEFAULT_GOAL_TYPE_KO.get(str(cur_meta.get("default_goal_type") or ""), "탐색")
            g_target = str(cur_meta.get("default_goal_target") or "")
            perm_reward = str(cur_meta.get("permanent_reward") or "").strip()
            if g_type == "몬스터·보스" and is_optional_no_reward_boss(g_target, perm_reward, ""):
                return _fallback_next_exit_or_explore(cur_meta)
            return g_type, g_target
        return "탐색", ""
    low = text.lower()

    # 1) 마을 NPC 보고·전달 패턴 최우선 판별 ('우나에게 류트 가져가기'가 '류트' 오브젝트로 오판되지 않도록!)
    if any(kw in low for kw in _TOWN_KEYWORDS):
        return "마을 복귀", text

    # 2) 맵 입구 패턴: 'X에 있는 Y 입구 찾기' / 'Y 입구 찾기' / 'Y로 이동'
    if any(kw in low for kw in _ENTRANCE_KEYWORDS):
        m_ent = re.search(r"(?:있는\s+|에서\s+)?([가-힣A-Za-z0-9\s]+?입구)", text)
        if m_ent:
            target = m_ent.group(1).strip()
            # 앞에 '그렐우드에 있는 ' 같은 위치 수식어가 남았으면 제거
            target = re.sub(r"^.+?(?:에\s*있는|에서)\s+", "", target).strip()
            return "맵 입구", target
        if len(mentioned_zones) >= 2:
            return "맵 입구", f"{mentioned_zones[-1]} 입구"
        if mentioned_zones:
            return "맵 입구", f"{mentioned_zones[0]} 입구"
        return "맵 입구", text

    # 3) 몬스터·보스 패턴: 'X에서 Y 처치' / 'Y 쓰러뜨리기'
    if any(kw in low for kw in _BOSS_KEYWORDS):
        cleaned = re.sub(r"^.+?(?:에서|에\s*있는)\s+", "", text).strip()
        m_boss = re.search(r"^(.+?)\s*(?:처치|쓰러뜨|격파|사냥)", cleaned)
        if m_boss:
            target = m_boss.group(1).strip("을를이가 ")
            if target:
                return "몬스터·보스", target
        return "몬스터·보스", cleaned or text

    # 4) 오브젝트 패턴: 'X에서 Y 회수/찾기/수집' / '의식 제단을 찾아 정화하기' 등
    if any(kw in low for kw in _OBJECT_KEYWORDS):
        cleaned = re.sub(r"^.+?(?:에서|에\s*있는)\s+", "", text).strip()
        m_obj = re.search(r"^(.+?)\s*(?:찾아\s*)?(?:회수|수집|획득|찾기|정화|활성화|해방)", cleaned)
        if m_obj:
            target = m_obj.group(1).strip("을를이가 ")
            if target:
                return "오브젝트", target
        return "오브젝트", cleaned or text

    return "탐색", text


def _pick_primary_quest_zone(objective: str, mentioned_zones: List[str]) -> List[str]:
    """'X에 있는 Y 입구 찾기'처럼 두 구역이 같이 나오면 수행 위치(X)를 최우선 목표 구역으로 선정합니다."""
    if not mentioned_zones:
        return []
    if len(mentioned_zones) == 1:
        return mentioned_zones

    # 'A에 있는 B 입구 찾기' / 'A에서 B 찾기' -> 플레이어가 먼저 가야 할 목표 구역은 A!
    if re.search(r"(?:에\s*있는|에서).+?입구", objective):
        return [mentioned_zones[0]]
    return mentioned_zones


def analyze_zone_route(
    current_zone: str,
    active_quests: Sequence[Any],
    zones: Sequence[Dict[str, Any]],
    prev_zone: str = "",
) -> ZoneRouteAdvice:
    """현재 구역, 이전 구역, 활성 퀘스트를 종합해 경로·무관 구역 경고·목표 유형·영구 보상을 판정합니다."""
    display_current = (current_zone or "").strip() or "현재 구역"
    _, by_canonical, search_pairs = _build_name_index(zones)
    graph = build_zone_graph(zones)

    cur_canon = resolve_zone_name(display_current, zones)
    prev_canon = resolve_zone_name(prev_zone, zones) if prev_zone else ""
    cur_meta = by_canonical.get(cur_canon, {})
    perm_reward = str(cur_meta.get("permanent_reward") or "").strip()
    layout_hint = str(cur_meta.get("layout_hint") or cur_meta.get("nav_hint") or "").strip()
    is_town = bool(cur_meta.get("is_town", False))

    # 1) 활성 퀘스트에서 목표 구역 및 목표 문장 수집
    quest_lines = _quest_text_lines(active_quests)
    target_zones: List[str] = []
    zone_to_objective: Dict[str, Tuple[str, List[str]]] = {}
    for line in quest_lines:
        mentioned = _extract_zones_in_order(line, search_pairs)
        primaries = _pick_primary_quest_zone(line, mentioned)
        for tz in primaries:
            if tz not in target_zones:
                target_zones.append(tz)
                zone_to_objective[tz] = (line, mentioned)

    # 2) 마을 구역은 절대 무관 구역 경고를 띄우지 않음
    if is_town:
        best_path: List[str] = []
        for tz in target_zones:
            p = find_shortest_path(cur_canon, tz, zones)
            if p and (not best_path or len(p) < len(best_path)):
                best_path = p
        next_exit = best_path[1] if len(best_path) >= 2 else ""
        detail = (
            f"정비 후 [{next_exit}] 방향으로 출발하세요."
            if next_exit
            else (layout_hint or "장비·스킬 정비 후 다음 퀘스트 구역으로 이동하세요.")
        )
        return ZoneRouteAdvice(
            status="town",
            current_zone=display_current,
            target_zones=target_zones,
            shortest_path=best_path,
            next_exit_zone=next_exit,
            goal_type="마을 복귀",
            goal_target=f"{next_exit} 출구" if next_exit else str(cur_meta.get("default_goal_target") or "마을 정비"),
            permanent_reward=perm_reward,
            layout_hint=layout_hint,
            banner_title=f"🏠 마을 정비 중: [{display_current}]",
            banner_detail=detail,
            is_wrong_zone=False,
        )

    # 2-b) 1순위: 현재 맵 내부 목표(보스 처치·오브젝트)가 있으면 다른 맵 이동 퀘스트보다 무조건 최우선!
    #      (단, 다른 구역명이 명시된 보스/오브젝트 퀘스트는 해당 구역으로 이동해야 하므로 제외)
    for line in quest_lines:
        mentioned = _extract_zones_in_order(line, search_pairs)
        if mentioned and (not cur_canon or cur_canon not in mentioned):
            continue
        g_type, g_target = _extract_goal_type_and_target(line, mentioned, cur_meta=None)
        if g_type in ("몬스터·보스", "오브젝트"):
            detail_parts = [f"목표({g_type}): {g_target}" if g_target else f"목표: {g_type}"]
            if perm_reward:
                detail_parts.append(f"🎁 영구 보상: {perm_reward}")
            if layout_hint:
                detail_parts.append(layout_hint)
            return ZoneRouteAdvice(
                status="on_target",
                current_zone=display_current,
                target_zones=target_zones or ([cur_canon] if cur_canon else []),
                shortest_path=[cur_canon] if cur_canon else [],
                next_exit_zone="",
                goal_type=g_type,
                goal_target=g_target,
                permanent_reward=perm_reward,
                layout_hint=layout_hint,
                banner_title=f"🎯 퀘스트 목표 지역: [{display_current}]",
                banner_detail="  |  ".join(detail_parts),
                is_wrong_zone=False,
            )

    # 3) 활성 퀘스트에 특정 목표 구역이 없으면:
    #    - quest_lines가 존재하면 실제 현재 퀘스트 문장을 최우선 파싱 (절대 정적 default_goal_target으로 덮어쓰지 않음!)
    #    - quest_lines가 완전히 비어 있을 때만 정적 default_goal_target 폴백
    if not target_zones:
        if quest_lines:
            parsed_goals = [_extract_goal_type_and_target(ql, [], cur_meta=None) for ql in quest_lines]
            field_goals = [g for g in parsed_goals if g[0] != "마을 복귀"]
            g_type, g_target = field_goals[0] if field_goals else parsed_goals[0]
        else:
            g_type = _DEFAULT_GOAL_TYPE_KO.get(str(cur_meta.get("default_goal_type") or ""), "탐색")
            g_target = str(cur_meta.get("default_goal_target") or "")
            if g_type == "몬스터·보스" and is_optional_no_reward_boss(g_target, perm_reward, ""):
                g_type, g_target = _fallback_next_exit_or_explore(cur_meta, by_canonical, prev_canon)
        detail_parts = [p for p in (layout_hint, f"🎁 영구 보상: {perm_reward}" if perm_reward else "") if p]
        return ZoneRouteAdvice(
            status="neutral",
            current_zone=display_current,
            target_zones=[],
            shortest_path=[cur_canon] if cur_canon else [],
            next_exit_zone="",
            goal_type=g_type,
            goal_target=g_target,
            permanent_reward=perm_reward,
            layout_hint=layout_hint,
            banner_title=f"🗺️ 현재 구역: [{display_current}]",
            banner_detail="  |  ".join(detail_parts),
            is_wrong_zone=False,
        )

    # 4) 현재 구역이 퀘스트 목표 구역인 경우 -> on_target
    if cur_canon in target_zones:
        obj_line, mentioned = zone_to_objective.get(cur_canon, ("", [cur_canon]))
        g_type, g_target = _extract_goal_type_and_target(obj_line, mentioned, cur_meta=cur_meta)
        if g_type == "몬스터·보스" and is_optional_no_reward_boss(g_target, perm_reward, obj_line):
            g_type, g_target = _fallback_next_exit_or_explore(cur_meta, by_canonical, prev_canon)
        detail_parts = [f"목표({g_type}): {g_target}" if g_target else f"목표: {g_type}"]
        if perm_reward:
            detail_parts.append(f"🎁 영구 보상: {perm_reward}")
        if layout_hint:
            detail_parts.append(layout_hint)
        return ZoneRouteAdvice(
            status="on_target",
            current_zone=display_current,
            target_zones=target_zones,
            shortest_path=[cur_canon],
            next_exit_zone="",
            goal_type=g_type,
            goal_target=g_target,
            permanent_reward=perm_reward,
            layout_hint=layout_hint,
            banner_title=f"🎯 퀘스트 목표 지역: [{display_current}]",
            banner_detail="  |  ".join(detail_parts),
            is_wrong_zone=False,
        )

    # 5) 목표 구역이 아닌 경우: 필드 구역에 있다면 필드 진행 목표 구역(is_town=False)을 마을 보고 구역보다 우선
    field_targets = [tz for tz in target_zones if not bool(by_canonical.get(tz, {}).get("is_town", False))]
    candidate_targets = field_targets if field_targets else target_zones
    best_path = []
    best_target = ""
    for tz in candidate_targets:
        p = find_shortest_path(cur_canon, tz, zones)
        if p and (not best_path or len(p) < len(best_path)):
            best_path = p
            best_target = tz

    if not best_path or len(best_path) < 2:
        # 그래프에 연결 경로가 없는 미등록 구역 -> 오탐 경고 없이 neutral 처리
        return ZoneRouteAdvice(
            status="neutral",
            current_zone=display_current,
            target_zones=target_zones,
            shortest_path=[],
            next_exit_zone="",
            goal_type="탐색",
            goal_target=target_zones[0],
            permanent_reward=perm_reward,
            layout_hint=layout_hint,
            banner_title=f"🗺️ 현재 구역: [{display_current}]",
            banner_detail=f"퀘스트 목표: {', '.join(target_zones)}",
            is_wrong_zone=False,
        )

    next_exit = best_path[1]
    cur_dist = len(best_path) - 1

    # 6) 정상 경유지(A -> B -> C) vs 무관 구역/막다른 샛길 판별
    is_wrong = False
    if prev_canon and prev_canon != cur_canon:
        prev_path = find_shortest_path(prev_canon, best_target, zones)
        if prev_path:
            prev_dist = len(prev_path) - 1
            # 이전 구역에서 목표까지의 최단 경로 위에 있거나 거리가 줄어들었으면 정상 경유지(transit)
            if cur_canon in prev_path or cur_dist < prev_dist:
                is_wrong = False
            else:
                is_wrong = True
    else:
        # prev_zone이 없는 경우: 연결 출구가 1개뿐인 단말/샛길 구역(예: 붉은 골짜기, 진흙 토굴)이면 무관 구역 판정
        neighbors = graph.get(cur_canon, [])
        if len(neighbors) <= 1:
            is_wrong = True

    if is_wrong:
        detail_parts = [
            f"목표 [{best_target}] 방향이 아닙니다. [{next_exit} 입구]로 되돌아가세요 (경로: {' → '.join(best_path)})"
        ]
        if perm_reward:
            detail_parts.append(f"🎁 이 구역 영구 보상: {perm_reward}")
        return ZoneRouteAdvice(
            status="wrong_zone",
            current_zone=display_current,
            target_zones=target_zones,
            shortest_path=best_path,
            next_exit_zone=next_exit,
            goal_type="맵 입구",
            goal_target=f"{next_exit} 입구 (되돌아가기)",
            permanent_reward=perm_reward,
            layout_hint=layout_hint,
            banner_title=f"⚠️ 퀘스트 무관 지역 진입: [{display_current}]",
            banner_detail="  |  ".join(detail_parts),
            is_wrong_zone=True,
        )

    detail_parts = [f"최단 경로: {' → '.join(best_path)}"]
    if perm_reward:
        detail_parts.append(f"🎁 이 구역 영구 보상: {perm_reward}")
    if layout_hint:
        detail_parts.append(layout_hint)
    return ZoneRouteAdvice(
        status="transit",
        current_zone=display_current,
        target_zones=target_zones,
        shortest_path=best_path,
        next_exit_zone=next_exit,
        goal_type="경유지 출구",
        goal_target=f"{next_exit} 입구",
        permanent_reward=perm_reward,
        layout_hint=layout_hint,
        banner_title=f"📍 경유지 통과 중: [{display_current}] → 다음 출구 [{next_exit}]",
        banner_detail="  |  ".join(detail_parts),
        is_wrong_zone=False,
    )


def _normalize_single_line(text: Any) -> str:
    """줄바꿈(\r, \n) 및 연속 공백을 단일 공백으로 정규화해 깔끔한 1줄 문자열로 만듭니다."""
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _extract_quest_title_and_objective(item: Any) -> Tuple[str, str, str]:
    """문자열 또는 dict/객체 퀘스트 항목에서 (title, objective, combined_line)을 추출합니다."""
    if isinstance(item, str):
        s = _normalize_single_line(item)
        return ("", s, s)
    if isinstance(item, dict):
        t = _normalize_single_line(item.get("title") or "")
        o = _normalize_single_line(item.get("objective") or "")
        comb = f"{t} {o}".strip() if (t and o) else (o or t)
        return (t, o, comb)
    t = _normalize_single_line(getattr(item, "title", "") or "")
    o = _normalize_single_line(getattr(item, "objective", "") or "")
    comb = f"{t} {o}".strip() if (t and o) else (o or t)
    return (t, o, comb)


def rank_quests_for_current_zone(
    current_zone: str,
    active_quests: Sequence[Any],
    zones: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """활성 퀘스트를 현재 구역 기준 가능성 높은 순(이 맵 목표 100 > 바로 연결 출구 75 > 경유 이동 50 > 마을 복귀 20)으로 정렬합니다."""
    display_current = (current_zone or "").strip() or "현재 구역"
    _, by_canonical, search_pairs = _build_name_index(zones)
    cur_canon = resolve_zone_name(display_current, zones)

    ranked: List[Tuple[int, int, Dict[str, Any]]] = []
    for idx, raw_q in enumerate(active_quests or ()):
        title, objective, line = _extract_quest_title_and_objective(raw_q)
        if not line:
            continue
        key = f"{title}::{objective}".strip(":") or line
        mentioned = _extract_zones_in_order(line, search_pairs)
        primaries = _pick_primary_quest_zone(line, mentioned)
        g_type, g_target = _extract_goal_type_and_target(line, mentioned, cur_meta=None)

        score = 50
        badge = "📍 [경유 이동]"
        next_exit_zone = ""

        # 1) 마을 복귀 / NPC 보고 판정 (단, '오검 마을'처럼 is_town=False인 필드 구역이 명시된 경우 제외!)
        has_field_primary = any(
            not bool(by_canonical.get(tz, {}).get("is_town", False)) for tz in primaries
        )
        all_town_primaries = bool(primaries) and not has_field_primary
        if all_town_primaries or (g_type == "마을 복귀" and not has_field_primary):
            score = 20
            badge = "🏠 [마을 복귀]"
            if primaries and cur_canon:
                p = find_shortest_path(cur_canon, primaries[0], zones)
                if len(p) >= 2:
                    next_exit_zone = p[1]
            g_type = "마을 복귀"
            if not g_target:
                g_target = objective or title or line
        # 2) 현재 맵 내부 목표 (보스·몬스터 처치 / 의식 제단·오브젝트 찾기·정화)
        elif (not mentioned or (cur_canon and cur_canon in mentioned)) and g_type in ("몬스터·보스", "오브젝트"):
            score = 100
            badge = "★ [이 맵 목표]"
            next_exit_zone = ""
        # 3) 다른 구역 이동 퀘스트 (BFS 거리 0 / 1 / 2+)
        elif primaries:
            field_primaries = [
                tz for tz in primaries if not bool(by_canonical.get(tz, {}).get("is_town", False))
            ] or primaries
            best_path: List[str] = []
            best_tz = field_primaries[0]
            if cur_canon:
                for tz in field_primaries:
                    p = find_shortest_path(cur_canon, tz, zones)
                    if p and (not best_path or len(p) < len(best_path)):
                        best_path = p
                        best_tz = tz
            hops = (len(best_path) - 1) if best_path else 99
            if hops == 0:
                score = 100
                badge = "★ [이 맵 목표]"
                next_exit_zone = ""
            elif hops == 1:
                score = 75
                badge = "→ [바로 연결 출구]"
                next_exit_zone = best_path[1]
                g_type = "맵 입구"
                g_target = f"{next_exit_zone} 입구"
            else:
                score = 50
                badge = "📍 [경유 이동]"
                next_exit_zone = best_path[1] if len(best_path) >= 2 else best_tz
                g_type = "경유지 출구"
                g_target = f"{next_exit_zone} 입구"
        else:
            score = 100 if g_type in ("몬스터·보스", "오브젝트") else 60
            badge = "★ [이 맵 목표]"

        body = f"{title}: {objective}" if (title and objective and title != objective) else (objective or title or line)
        display_text = _normalize_single_line(f"{badge} {body}")
        entry: Dict[str, Any] = {
            "key": key,
            "title": title,
            "objective": objective,
            "badge": badge,
            "score": score,
            "goal_type": g_type,
            "goal_target": g_target,
            "next_exit_zone": next_exit_zone,
            "display_text": display_text,
            "_raw": raw_q,
        }
        ranked.append((-score, idx, entry))

    ranked.sort(key=lambda t: (t[0], t[1]))
    return [item[2] for item in ranked]
