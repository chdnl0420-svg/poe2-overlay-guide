"""POE2 화면 텍스트(WinRT OCR) · 클라이언트 로그 기반 현재 맵/퀘스트 목적지 매칭 및 맵 전환 초기화 모듈.

- `KakaoClient.txt` / `Client.txt` 구역 진입 로그 + 우측 상단 퀘스트/구역 OCR(1.8초 비동기 캐시)로 현재 맵과 목표를 추적합니다.
- 맵이 바뀌는 순간(`prev_zone != current_zone`) 즉시 `zone_changed=True` 신호를 발생시켜 방문 기록/차단 방향/트랙/목적지를 일괄 전환합니다.
- 화면 내 어두운 라벨(`거점`, `검문소`, `통곡의 길`, `데샤르의 첨탑` 등)을 읽어 목적지 일치 시 `GOAL`로, 불일치/거점이면 차단 대상으로 분류합니다.
"""
from __future__ import annotations

import base64
from difflib import SequenceMatcher
from functools import lru_cache
import json
import math
import os
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

POE2_LOG_CANDIDATES: Tuple[str, ...] = (
    r"C:\Kakaogames\Path of Exile2\logs\KakaoClient.txt",
    r"C:\DaumGames\Path of Exile 2\logs\KakaoClient.txt",
    r"C:\Program Files (x86)\Grinding Gear Games\Path of Exile 2\logs\Client.txt",
    r"C:\Program Files (x86)\Steam\steamapps\common\Path of Exile 2\logs\Client.txt",
)

ALWAYS_AVOID_KEYWORDS: Tuple[str, ...] = (
    "거점",
    "거주",
    "거쥐",
    "거징",
    "거짐",
    "waypoint",
    "검문소",
    "체크포인트",
    "체크포인",
    "checkpoint",
)

_ZONE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\[LOADING SCREEN\]\s*\((.+?)\)\s*Duration\s*=", re.IGNORECASE),
    re.compile(r"\]\s*:\s*(.+?)(?:에 진입했습니다|에 들어왔습니다)\.?\s*$"),
    re.compile(r"\]\s*(?::\s*)?You have entered\s+(.+?)\.?\s*$", re.IGNORECASE),
    re.compile(r"\[SCENE\]\s*Set Source\s*\[(.+?)\]", re.IGNORECASE),
)

_NON_ZONE_SCENE_RE = re.compile(r"^(?:\(null\)|\d+장|act\s*\d+|world|login|character|title)$", re.IGNORECASE)
_SESSION_END = re.compile(
    r"(?:Set Source \[|\()(?:login|title|select|character(?:\s*select(?:ion)?)?|캐릭터 선택|로그인)[\])]", re.I)

_SEED_PATTERN = re.compile(r'Generating\s+level\s+\d+\s+area\s+"([^"]+)"\s+with\s+seed\s+(\d+)', re.IGNORECASE)

_MOVE_OBJECTIVE_RE = re.compile(
    r"([가-힣A-Za-z0-9\s]{2,20}?)(?:으로|로|에)\s*(?:이동|진입|가기|들어가기|들어가서|입장|이동하기)"
)

_KNOWN_QUEST_TITLES_NORM: Tuple[str, ...] = (
    "부족의복수",
    "바알의유산",
    "수수께끼의그늘",
    "고대인의유산",
    "관례의대가",
    "타락의흔적",
    "사막의피",
    "영원한제국",
)

_ACTION_VERB_PATTERNS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("deliver", ("반납하기", "반납", "전달하기", "전달", "건네기", "돌려주기", "보고하기", "보고", "대화하기", "대화", "말걸기")),
    ("kill", ("처치하기", "처치", "쓰러뜨리기", "쓰러뜨리", "물리치기", "물리치")),
    ("collect", ("줍기", "집기", "획득하기", "챙기기", "회수하기", "회수", "수집하기", "수집", "모으기", "얻기")),
    ("find", ("들어가기", "들어가서", "진입하기", "진입", "이동하기", "이동", "찾아가기", "찾기", "가기", "건너기")),
    ("interact", ("조사하기", "조사", "상호작용하기", "상호작용", "살펴보기", "해방하기", "해방", "활성화", "사용하기", "열기")),
)


def normalize_ko_text(text: str) -> str:
    """공백·문장부호를 제거해 OCR 미세 오차에 강인한 소문자 비교 문자열을 만듭니다."""
    cleaned = re.sub(r"[^가-힣A-Za-z0-9]", "", str(text or ""))
    return cleaned.lower()


def find_poe2_log_path() -> Optional[Path]:
    """실존하는 POE2 클라이언트 로그 파일 경로를 탐색합니다."""
    try:
        appdata = os.environ.get("APPDATA", "")
        if appdata:
            st_file = Path(appdata) / "Poe2Guide" / "user_state.json"
            if st_file.exists():
                data = json.loads(st_file.read_text(encoding="utf-8"))
                lp = str(data.get("log_path") or "").strip()
                if lp and Path(lp).exists():
                    return Path(lp)
    except Exception:
        pass
    for cand in POE2_LOG_CANDIDATES:
        p = Path(cand)
        if p.exists():
            return p
    return None


def parse_zone_entry_line(line: str) -> Optional[str]:
    """클라이언트 로그 한 줄에서 플레이어가 진입한 구역 이름을 추출합니다 (파티원 입장·Act 화면 제외)."""
    s = str(line or "").strip()
    if not s:
        return None
    if "님이 " in s or "has joined the area" in s.lower():
        return None
    for pat in _ZONE_PATTERNS:
        m = pat.search(s)
        if m:
            zone = m.group(1).strip().rstrip(".")
            if zone and not _NON_ZONE_SCENE_RE.match(zone):
                return zone
    return None


def read_latest_instance_state(
    log_path: Optional[Path],
    tail_bytes: int = 65536,
    *,
    since_byte: int = 0,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """클라이언트 로그 끝부분에서 (최신 구역 이름, 지역 코드, 인스턴스 시드)를 역순 추출합니다."""
    if log_path is None:
        return None, None, None
    zone_found: Optional[str] = None
    area_found: Optional[str] = None
    seed_found: Optional[str] = None
    try:
        p = Path(log_path)
        if not p.exists():
            return None, None, None
        with p.open("rb") as fp:
            pos = fp.seek(0, os.SEEK_END)
            carry = b""
            while pos:
                size = min(pos, max(1, tail_bytes))
                pos -= size
                fp.seek(pos)
                lines = (fp.read(size) + carry).split(b"\n")
                carry = lines.pop(0) if pos else b""
                for raw in reversed(lines):
                    if b"]" not in raw:
                        continue
                    text = raw.decode("utf-8", errors="replace")
                    if ("[SCENE]" in text or "[LOADING SCREEN]" in text) and _SESSION_END.search(text):
                        return zone_found, area_found, seed_found
                    if zone_found is None:
                        z = parse_zone_entry_line(text)
                        if z:
                            zone_found = z
                    if seed_found is None:
                        m = _SEED_PATTERN.search(text)
                        if m:
                            area_found = m.group(1).strip()
                            seed_found = m.group(2).strip()
                    if zone_found is not None and seed_found is not None:
                        return zone_found, area_found, seed_found
                if pos + len(carry) <= since_byte:
                    break
    except Exception:
        return zone_found, area_found, seed_found
    return zone_found, area_found, seed_found


def read_latest_zone_from_log(log_path: Optional[Path], tail_bytes: int = 65536, *, since_byte: int = 0) -> Optional[str]:
    """로그 파일 끝부분(tail_bytes)을 역순 탐색해 가장 최근 진입한 구역 이름을 반환합니다."""
    zone, _, _ = read_latest_instance_state(log_path, tail_bytes=tail_bytes, since_byte=since_byte)
    return zone


@lru_cache(maxsize=1)
def _load_zone_catalog() -> Dict[str, Dict[str, Any]]:
    """`data/acts_zones.json`의 구역·기본 목표 메타데이터를 정규화 이름으로 색인합니다."""
    catalog: Dict[str, Dict[str, Any]] = {}
    acts_path = Path(__file__).resolve().parent.parent / "data" / "acts_zones.json"
    if not acts_path.is_file():
        return catalog
    try:
        data = json.loads(acts_path.read_text(encoding="utf-8-sig"))
        for entry in data.get("zones") or []:
            if not isinstance(entry, dict):
                continue
            name_ko = str(entry.get("name_ko") or "").strip()
            if name_ko:
                catalog[normalize_ko_text(name_ko)] = entry
            for alias in entry.get("aliases_ko") or []:
                alias_s = str(alias or "").strip()
                if alias_s:
                    catalog.setdefault(normalize_ko_text(alias_s), entry)
    except Exception:
        pass
    return catalog


def _classify_action_kind(raw: str) -> Tuple[str, str]:
    norm = normalize_ko_text(raw)
    if not norm:
        return "unknown", ""
    best: Optional[Tuple[int, int, str, str]] = None
    for rank, (kind, stems) in enumerate(_ACTION_VERB_PATTERNS):
        for stem in stems:
            idx = norm.rfind(stem)
            if idx >= 0:
                end_pos = idx + len(stem)
                cand = (end_pos, -rank, kind, norm[:idx] or norm)
                if best is None or cand[:2] > best[:2]:
                    best = cand
    if best is not None:
        return best[2], best[3]
    return "unknown", norm


def _is_quest_title_only_line(text: str) -> bool:
    raw = str(text or "").strip()
    tn = normalize_ko_text(raw)
    if not tn:
        return True
    action_kind, _ = _classify_action_kind(raw)
    if action_kind != "unknown":
        return False
    if re.fullmatch(r"\(?\d{1,4}\s*[/,']\s*\d{1,4}\)?", raw):
        return True
    ko = re.sub(r"[^가-힣]", "", raw)
    if ko.endswith("유산") and len(ko) <= 6:
        return True
    for title in _KNOWN_QUEST_TITLES_NORM:
        if title in tn or tn in title:
            return True
        if len(ko) >= 3 and len(ko) <= len(title) + 2 and SequenceMatcher(None, ko, title).ratio() >= 0.55:
            return True
    return len(tn) <= 6


@lru_cache(maxsize=1)
def _load_canonical_targets() -> Tuple[str, ...]:
    seen: Dict[str, None] = {}
    for entry in _load_zone_catalog().values():
        candidates: List[str] = [
            str(entry.get("name_ko") or ""),
            str(entry.get("default_goal_target") or ""),
            str(entry.get("next_zone_ko") or ""),
            *[str(a or "") for a in (entry.get("aliases_ko") or [])],
            *[str(c or "") for c in (entry.get("connected_zones") or [])],
        ]
        for raw_c in candidates:
            for part in re.split(r"[/·,()]", raw_c):
                cleaned = re.sub(r"\s*입구$", "", part.strip())
                nk = normalize_ko_text(cleaned)
                if len(nk) >= 3 and "정비" not in nk and "보고" not in nk and "보스" not in nk:
                    seen.setdefault(nk, None)
    return tuple(sorted(seen.keys(), key=len, reverse=True))


def _canonicalize_stage_target(target_ko: str, full_ko: str, current_zone: str = "") -> str:
    src = target_ko or full_ko
    if not src:
        return ""
    zone_ko = re.sub(r"[^가-힣]", "", str(current_zone or ""))
    zone_entries = _load_zone_catalog().get(normalize_ko_text(current_zone)) or {}
    zone_aliases = {zone_ko} if zone_ko else set()
    if zone_entries:
        nk = re.sub(r"[^가-힣]", "", str(zone_entries.get("name_ko") or ""))
        if nk:
            zone_aliases.add(nk)
        for al in zone_entries.get("aliases_ko") or []:
            ak = re.sub(r"[^가-힣]", "", str(al or ""))
            if ak:
                zone_aliases.add(ak)

    targets = [t for t in _load_canonical_targets() if t not in zone_aliases]
    best_end = -1
    best_exact = ""
    for t in targets:
        pos = src.rfind(t)
        if pos >= 0:
            end_pos = pos + len(t)
            if end_pos > best_end or (end_pos == best_end and len(t) > len(best_exact)):
                best_end = end_pos
                best_exact = t
    if best_exact:
        return best_exact

    best_t = ""
    best_score = 0.0
    for t in targets:
        tlen = len(t)
        if tlen < 3 or len(src) < max(3, tlen - 1):
            continue
        for wlen in {max(3, tlen - 1), tlen, tlen + 1}:
            if len(src) < wlen:
                continue
            start_min = max(0, len(src) - max(wlen + 2, tlen + 3))
            for i in range(start_min, len(src) - wlen + 1):
                sub = src[i:i + wlen]
                tail_bonus = 0.04 if (i + wlen) >= len(src) - 1 else 0.0
                r = SequenceMatcher(None, sub, t).ratio() + tail_bonus
                if r > best_score:
                    best_score = r
                    best_t = t
    if best_score >= 0.68 and best_t:
        return best_t
    return src


def _extract_quest_observation(raw_text: str, current_zone: str = "") -> Dict[str, Any]:
    """원문 OCR 1건의 노이즈 비율·행동 동사·대상 명사를 분석해 유효 단계 후보 여부를 판정합니다."""
    raw = str(raw_text or "").strip()
    norm = normalize_ko_text(raw)
    ko = re.sub(r"[^가-힣]", "", raw)
    non_space = re.sub(r"\s+", "", raw)
    clean_chars = re.sub(r"[^가-힣A-Za-z0-9·•:,()/'\-]", "", non_space)
    bad_chars = len(non_space) - len(clean_chars)
    digit_chars = len(re.findall(r"[0-9A-Za-z]", non_space))
    inline_ascii_glitches = len(re.findall(r"(?:[가-힣][0-9A-Za-z]|[0-9A-Za-z][가-힣])", non_space))
    noise_ratio = (bad_chars + digit_chars * 0.6 + inline_ascii_glitches * 1.4) / float(max(1, len(non_space)))

    action_kind, target_norm = _classify_action_kind(raw)
    title_only = _is_quest_title_only_line(raw)
    zone_norm = normalize_ko_text(current_zone)
    zone_echo = bool(
        zone_norm
        and norm
        and (norm == zone_norm or (len(ko) >= 3 and SequenceMatcher(None, ko, re.sub(r"[^가-힣]", "", current_zone)).ratio() >= 0.78))
    )
    farming_line = ("골드" in ko and ("마련" in ko or "/" in raw or bool(re.search(r"\d", raw))))

    target_ko = re.sub(r"[^가-힣]", "", target_norm)
    canonical_target = _canonicalize_stage_target(target_ko, ko, current_zone)
    catalog = _load_zone_catalog()
    catalog_target = any(
        len(tkey) >= 3 and tkey in norm
        for z in catalog.values()
        for tkey in (normalize_ko_text(z.get("name_ko") or ""), normalize_ko_text(z.get("default_goal_target") or ""))
        if tkey
    )
    has_action_and_target = action_kind != "unknown" and len(target_ko) >= 2
    valid = bool(
        raw
        and not title_only
        and not zone_echo
        and not farming_line
        and len(ko) >= 4
        and inline_ascii_glitches == 0
        and noise_ratio <= 0.22
        and (has_action_and_target or catalog_target)
    )
    interaction = field_interaction_target(raw, current_zone)
    effective_target = interaction or canonical_target or target_ko or target_norm
    stage_key = f"{action_kind}:{effective_target}" if (action_kind != "unknown" and effective_target) else norm
    return {
        "raw": raw,
        "norm": norm,
        "ko": ko,
        "noise_ratio": noise_ratio,
        "action_kind": action_kind,
        "target_norm": effective_target,
        "raw_target_norm": target_norm,
        "target_tail": target_ko[-5:] if len(target_ko) >= 4 else target_ko,
        "stage_key": stage_key,
        "display_goal": raw,
        "interaction": interaction,
        "is_valid": valid,
    }


def _stages_equivalent(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    """서로 다른 행동 동사('처치' vs '반납' 등)를 문자열 유사도로 합치지 않도록 단계 동일성을 판정합니다."""
    left, right = _destination(a.get("raw")), _destination(b.get("raw"))
    if left or right:
        return left == right
    ak, bk = a.get("action_kind", "unknown"), b.get("action_kind", "unknown")
    if ak != "unknown" and bk != "unknown" and ak != bk:
        return False
    if a.get("interaction") != b.get("interaction"):
        return False
    if a.get("stage_key") and a.get("stage_key") == b.get("stage_key"):
        return True
    at, bt = a.get("target_norm", ""), b.get("target_norm", "")
    if not at or not bt:
        return False
    if at == bt:
        return True
    if ak == bk and len(at) >= 4 and len(bt) >= 4:
        if SequenceMatcher(None, at, bt).ratio() >= 0.78:
            return True
        ta = a.get("target_tail") or at[-5:]
        tb = b.get("target_tail") or bt[-5:]
        if len(ta) >= 4 and len(tb) >= 4 and SequenceMatcher(None, ta, tb).ratio() >= 0.78:
            return True
    return False


# Keep walkable links separate from the catalog's quest and waypoint shortcuts.
_PATHS = (
    ("지구라트 야영지", "밀림 유적", "들끓는 불모지", "아자크 습지대"),
    ("독액 지하실", "밀림 유적"),
    ("지구라트 야영지", "물에 잠긴 도시", "오물의 정점"),
    ("물에 잠긴 도시", "녹아내린 금고"),
    ("들끓는 불모지", "마틀란 수로"),
    ("들끓는 불모지", "키메랄 습지대"),
)
_LINKS = {}
for _path in _PATHS:
    for _a, _b in zip(_path, _path[1:]):
        _LINKS.setdefault(_a, []).append(_b)
        _LINKS.setdefault(_b, []).append(_a)
_LATE = ("혼돈의 사원", "지콰니의 기계실", "지콰니의 지성소", "마틀란 수로",
         "물에 잠긴 도시", "녹아내린 금고", "혼돈의 시련", "오물의 정점")
_NAMES = {normalize_ko_text(n): n for n in (*_LINKS, *_LATE)}
_NAMES.update(정글유적="밀림 유적", 침수된도시="물에 잠긴 도시", 키메라습지대="키메랄 습지대")


def _place(text):
    return _NAMES.get(normalize_ko_text(text), "")


def _destination(text):
    normalized = normalize_ko_text(text)
    for title in _KNOWN_QUEST_TITLES_NORM:
        if normalized.startswith(title):
            normalized = normalized[len(title):]
            break
    match = re.fullmatch(r"(.+?)(?:(?:으로|로|에)(?:이동|진입|입장|들어가기|가기)(?:하기)?|찾기)",
                         normalized)
    return _place(match[1]) if match else ""


def _hop(start, end):
    queue = [(start, "")]
    seen = {start}
    for node, first in queue:
        if node == end:
            return first
        for neighbor in _LINKS.get(node, ()):
            if neighbor not in seen:
                seen.add(neighbor)
                queue.append((neighbor, first or neighbor))
    return ""


def _story_route(zone, objective, history):
    start = _place(zone)
    target = _destination(objective)
    if target:
        return _hop(start, target)
    seen = {_place(z) for z in history}
    if objective and not re.search("이동|진입|입장", objective):
        if start != "밀림 유적" or _classify_action_kind(objective)[0] in ("deliver", "collect", "interact", "kill"):
            return ""
    if start == "지구라트 야영지":
        return "" if objective or seen - {"", start} else "밀림 유적"
    if start in ("밀림 유적", "들끓는 불모지", "독액 지하실"):
        if ("아자크 습지대" not in seen and not seen.intersection(_LATE)
                and seen.intersection(("들끓는 불모지", "독액 지하실"))):
            return _hop(start, "아자크 습지대")
        if start == "밀림 유적" and seen.intersection(set(_NAMES.values()) - {"지구라트 야영지", start}):
            return "들끓는 불모지"
    return ""


def canonical_exit(text, profile):
    import difflib

    query = normalize_ko_text(text or "")
    current = normalize_ko_text((profile or {}).get("currentZone") or "")
    if not query or not current:
        return ""

    if _place(current) in _LINKS and _place(query) in _LINKS:
        return _place(query) if _place(query) in _LINKS[_place(current)] else ""
    catalog = _load_zone_catalog()
    zone = catalog.get(current)
    if not zone:
        return ""

    candidates = {}
    for connected in zone.get("connected_zones") or []:
        key = normalize_ko_text(connected or "")
        if not key:
            continue

        entry = catalog.get(key) or {}
        name = entry.get("name_ko") or connected
        aliases = candidates.setdefault(name, set())
        for alias in (name, connected, *(entry.get("aliases_ko") or [])):
            normalized = normalize_ko_text(alias or "")
            if normalized:
                aliases.add(normalized)

    exact = [name for name, aliases in candidates.items() if query in aliases]
    if exact:
        return exact[0] if len(exact) == 1 else ""

    if len(query) < 4:
        return ""

    contained = [
        name
        for name, aliases in candidates.items()
        if any(len(alias) >= 4 and alias in query for alias in aliases)
    ]
    if contained:
        return contained[0] if len(contained) == 1 else ""

    scores = []
    for name, aliases in candidates.items():
        score = max(
            (
                difflib.SequenceMatcher(None, query, alias).ratio()
                for alias in aliases
                if len(alias) >= 4
            ),
            default=0.0,
        )
        scores.append((score, name))

    scores.sort(reverse=True)
    if not scores or scores[0][0] < 0.74:
        return ""
    if len(scores) > 1 and scores[0][0] - scores[1][0] < 0.15:
        return ""

    return scores[0][1]


def same_exit(old, fresh, profile):
    import math

    if old is None or fresh is None:
        return False

    if math.hypot(old[0] - fresh[0], old[1] - fresh[1]) > 4:
        return False

    old_name = normalize_ko_text(old[2] or "")
    fresh_name = normalize_ko_text(fresh[2] or "")
    if not old_name or not fresh_name:
        return False

    if old_name == fresh_name:
        return True

    old_exit = canonical_exit(old[2], profile)
    return bool(old_exit and old_exit == canonical_exit(fresh[2], profile))


def object_mission(entry, objective, action_kind):
    if not isinstance(entry, dict):
        return None
    goal_type = str(entry.get("default_goal_type") or "").strip().lower()
    if goal_type != "object":
        return None
    target = str(entry.get("default_goal_target") or "").strip()
    if not target:
        return None
    if str(action_kind or "").strip().lower() == "deliver":
        return None
    raw_zones = entry.get("connected_zones") or []
    if isinstance(raw_zones, str):
        zones = [raw_zones.strip()] if raw_zones.strip() else []
    else:
        zones = [
            str(zone).strip()
            for zone in raw_zones
            if zone is not None and str(zone).strip()
        ]
    return (target, zones)


def field_interaction_target(obj, zone):
    text = normalize_ko_text(obj)
    current = normalize_ko_text(zone)
    if not current or re.search(r"마을|귀환|돌아가|복귀|보상|선택", text):
        return ""
    if "에서" in text:
        location, _, text = text.partition("에서")
        if location != current:
            return ""
    match = re.fullmatch(
        r"([가-힣a-z0-9]{2,}?)"
        r"(?:(?:에게|와|과|에게서)?(?:대화(?:하기)?|말걸기|보고(?:하기)?)"
        r"|(?:와|과|을|를)?(?:상호작용(?:하기)?|조사(?:하기)?|살펴보기|열기|줍기|집기|챙기기|획득하기|회수(?:하기)?))",
        text)
    if not match:
        return ""
    name = match[1]
    if (name == current or is_waypoint_label(name)
            or re.search(r"포탈|포털|차원문|관문|보관함|상인|상점|거래|판매|구매|portal|stash|vendor|hud|에서|에게|찾아|이동해", name)):
        return ""
    return name


def field_talk_target(obj, zone):
    if re.search(r"(?:대화|말걸기|보고)(?:하기)?$", normalize_ko_text(obj)):
        return field_interaction_target(obj, zone)
    return ""


def build_goal_profile(
    current_zone: str,
    quest_objective: str = "",
    visited_zones: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """현재 맵 이름과 퀘스트 목표에 따라 목적지 키워드·회피 키워드를 자동 구성합니다."""
    zone = str(current_zone or "").strip()
    obj = str(quest_objective or "").strip()
    visited_zones = tuple(visited_zones or ())
    zone_norm = normalize_ko_text(zone)

    goal_keywords: List[str] = []
    avoid_keywords: List[str] = list(ALWAYS_AVOID_KEYWORDS)
    goal_summary = ""

    if zone_norm=="모래에휩쓸린습지":
        goal_keywords=["지구라트 야영지","지구라트"]
        goal_summary="지구라트 찾기"
    elif zone_norm=="지구라트야영지":
        avoid_keywords.append("모래에 휩쓸린 습지")
        goal_summary = obj or zone
    elif "밀림유적" in zone_norm or "정글유적" in zone_norm:
        goal_keywords=["독액 지하실","성가신 들개"]
        avoid_keywords.append("지구라트 야영지")
        goal_summary="독액 지하실"
    elif "독액지하실" in zone_norm:
        goal_keywords=["독액","밀림 유적","정글 유적"]
        goal_summary="독액 지하실 보상"
    elif "아자크습지대" in zone_norm:
        goal_keywords=["이그나그둑","습지 마녀"]
        goal_summary="이그나그둑 (영구 정신력)"
    elif _place(zone) == "물에 잠긴 도시":
        goal_summary = "물에 잠긴 도시"
    elif "통곡의길" in zone_norm:
        goal_keywords = ["데샤르의 첨탑"]
        avoid_keywords.append("데샤르")
        goal_summary = "데샤르의 첨탑"
    elif "데샤르의첨탑" in zone_norm:
        goal_keywords = ["자만라", "흉물 자만라"]
        avoid_keywords.extend(["통곡의 길", "데샤르"])
        goal_summary = "흉물 자만라"
    elif "데샤르" in zone_norm:
        goal_keywords = ["데샤르의 첨탑", "가루칸"]
        avoid_keywords.extend(["통곡의 길"])
        goal_summary = "데샤르의 첨탑"

    if not goal_summary and zone_norm:
        entry = _load_zone_catalog().get(zone_norm)
        if entry:
            nxt = str(entry.get("next_zone_ko") or "").strip()
            dft = str(entry.get("default_goal_target") or "").strip()
            if nxt and nxt not in goal_keywords:
                goal_keywords.append(nxt)
            if dft and dft not in goal_keywords:
                goal_keywords.append(dft)
            goal_summary = dft or nxt

    interaction = field_interaction_target(obj, zone)
    if obj and not interaction:
        obs = _extract_quest_observation(obj, zone)
        if obs["is_valid"]:
            m = _MOVE_OBJECTIVE_RE.search(obj)
            if m:
                target_place = m.group(1).strip()
                t_norm = normalize_ko_text(target_place)
                if t_norm and t_norm not in zone_norm:
                    if target_place not in goal_keywords:
                        goal_keywords.insert(0, target_place)
                    if not goal_summary:
                        goal_summary = target_place
            tokens = [
                tok for tok in re.split(r"[\s·•:]+", obj)
                if len(normalize_ko_text(tok)) >= 2
                and normalize_ko_text(tok) not in ("이동하기", "쓰러뜨리기", "처치하기", "찾기", "열기", "대화하기", "가기", "회수하기", "반납하기", "들어가기")
            ]
            for tok in tokens[:4] if not goal_keywords else ():
                if normalize_ko_text(tok) not in zone_norm and tok not in goal_keywords:
                    goal_keywords.append(tok)
            if not goal_summary and tokens:
                goal_summary = " ".join(tokens[:2])

    entry = _load_zone_catalog().get(zone_norm)
    mission = object_mission(entry, obj, _classify_action_kind(obj)[0])
    if mission:
        target, connected = mission
        goal_keywords=[target]
        goal_summary=target
        avoid_keywords.extend(connected)
    talk = field_talk_target(obj, zone)
    if interaction:
        # Keep object names out of the portal keyword list.
        goal_keywords = [k for k in goal_keywords if normalize_ko_text(k) != interaction]
        if talk:
            goal_keywords.insert(0, talk)
        goal_summary = obj
    hop = "" if interaction else _story_route(zone, obj, visited_zones)
    if hop:
        goal_summary = hop
        goal_keywords = [hop] + [k for k, v in _NAMES.items() if v == hop and k != normalize_ko_text(hop)]
        avoid_keywords = list(ALWAYS_AVOID_KEYWORDS)
        avoid_keywords.extend(n for n in _LINKS[_place(zone)] if n != hop)
    elif _destination(obj) and _place(zone) in _LINKS:
        goal_keywords = []
        goal_summary = obj
    if visited_zones:
        for vz in visited_zones:
            vzs = str(vz or "").strip()
            vn = normalize_ko_text(vzs)
            if vn and vn != zone_norm and vzs not in avoid_keywords:
                if not any(normalize_ko_text(g) == vn for g in goal_keywords) and not (hop and _place(vzs) == hop):
                    avoid_keywords.append(vzs)

    if not goal_summary:
        goal_summary = goal_keywords[0] if goal_keywords else (zone or "미탐험 탐색")

    return {
        "currentZone": zone,
        "routeHop": hop,
        "fieldTalk": talk,
        "questInteraction": interaction,
        "questObjective": obj,
        "goalKeywords": goal_keywords,
        "avoidKeywords": avoid_keywords,
        "goalSummary": goal_summary,
    }


def _fuzzy_match_keyword(text_norm: str, kw_norm: str) -> bool:
    if not text_norm or not kw_norm:
        return False
    if kw_norm in text_norm or (len(text_norm) >= 2 and text_norm in kw_norm):
        return True
    if len(kw_norm) >= 3 and len(text_norm) >= 3:
        bigrams_kw = {kw_norm[i:i + 2] for i in range(len(kw_norm) - 1)}
        bigrams_tx = {text_norm[i:i + 2] for i in range(len(text_norm) - 1)}
        overlap = len(bigrams_kw & bigrams_tx)
        if overlap >= max(2, len(bigrams_kw) // 2):
            return True
    return False


def is_waypoint_label(text: str) -> bool:
    normalized = normalize_ko_text(text)
    return any(_fuzzy_match_keyword(normalized, word) for word in ALWAYS_AVOID_KEYWORDS)


def is_interaction_label(text: str) -> bool:
    tn = normalize_ko_text(text)
    if tn == "녹아내린금고":
        return False
    return is_waypoint_label(text) or any(word in tn for word in (
        "상자", "성소", "제단", "보급품", "보관함", "금고", "길드보관함", "우물", "탐험일지", "자르카", "두건쓴자", "chest", "shrine", "stash",
    ))


def classify_label_target(text: str, goal_profile: Dict[str, Any]) -> str:
    """화면 라벨 텍스트를 'avoid'(거점/검문소/타맵), 'goal'(목적지 일치), 'neutral' 중 하나로 분류합니다."""
    tn = normalize_ko_text(text)
    if not tn or len(tn) < 2:
        return "neutral"

    if tn == (goal_profile.get("questInteraction") or goal_profile.get("fieldTalk")) and not is_waypoint_label(tn):
        return "goal"
    if is_interaction_label(tn) or re.search(r"포탈|포털|차원문|상인|상점|vendor|portal", tn):
        return "avoid"

    current_zone_norm = normalize_ko_text(str(goal_profile.get("currentZone") or ""))

    if tn == current_zone_norm:
        return "neutral"
    if tn == "데샤르의첨탑" and current_zone_norm in ("통곡의길", "데샤르"):
        return "goal"

    for akw in goal_profile.get("avoidKeywords") or []:
        an = normalize_ko_text(akw)
        if not an:
            continue
        # Distinct complete place names may share a suffix such as 습지대.
        if _place(tn) == goal_profile.get("routeHop") and _place(an):
            if _place(tn) == _place(an):
                return "avoid"
            continue
        if an in current_zone_norm and an != current_zone_norm:
            if tn == an or (an in tn and current_zone_norm not in tn):
                return "avoid"
            continue
        if _fuzzy_match_keyword(tn, an):
            return "avoid"

    if any(verb in tn for verb in ("찾기", "이동하기", "처치하기", "쓰러뜨리기", "대화하기", "열기")):
        return "neutral"

    for gkw in goal_profile.get("goalKeywords") or []:
        gn = normalize_ko_text(gkw)
        if gn == goal_profile.get("fieldTalk"):
            continue
        if not gn:
            continue
        if tn == gn:
            return "goal"
        if _place(tn) and _place(gn) and _place(tn) != _place(gn):
            continue
        if len(gn) >= 4 and len(tn) >= 4 and abs(len(tn) - len(gn)) <= 2 and _fuzzy_match_keyword(tn, gn):
            return "goal"
    return "neutral"


@lru_cache(maxsize=1)
def _label_features() -> Dict[str, np.ndarray]:
    with np.load(Path(__file__).with_name("poe2_label_features.npz"), allow_pickle=False) as features:
        return dict(features)


def stash_pair(gray):
    if gray.shape != (576,960):
        return None
    features = _label_features()
    scores=cv2.matchTemplate(gray[30:416,75:878],features["guild"],cv2.TM_CCOEFF_NORMED)
    for _ in range(2):
        _,score,_,(x,y)=cv2.minMaxLoc(scores)
        if score<.70:
            return None
        gx,gy=x+75+24,y+30+6
        below=gray[gy+14:gy+55,gx-53:gx+54]
        _,score,_,(u,v)=cv2.minMaxLoc(cv2.matchTemplate(below,features["stash"],cv2.TM_CCOEFF_NORMED))
        if score>=.69 and abs(u+15-53)<=25:
            return (gx,gy),(gx-53+u+15,gy+14+v+6)
        scores[max(0,y-8):y+9,max(0,x-24):x+25]=0
    return None


def _match_local_labels(img: np.ndarray) -> Tuple[str, List[Dict[str, Any]]]:
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    field = gray[int(h*0.10):int(h*0.965), int(w*0.11):int(w*0.90)]
    title = gray[int(h*0.06):int(h*0.105), int(w*0.90):]
    zone = ""
    labels = []
    names = {"tower": "데샤르의 첨탑", "road": "통곡의 길", "checkpoint": "체크포인트", "waypoint": "거점"}
    pair = stash_pair(gray)
    if pair:
        for (cx,cy), name, width in zip(pair, ("길드 보관함","보관함"), (48,30)):
            labels.append(dict(x=cx-width//2, y=cy-6, w=width, h=12, text=name, score=1.0))
    for key, feature in _label_features().items():
        if key in ("guild","stash","allocate","hood","zarka","zarkamap","primarytab","sparetab","currencytab","skilltab","maptab","deliriumtab","essencetab","materialtab","tablettab","flasktab","towngate","marshreturn","dialogexit"):
            continue
        name, _, kind = key.partition("_")
        zone_header = kind == "zone"
        roi = title if zone_header else field
        scale = h / 576.0
        if scale != 1:
            feature = cv2.resize(feature, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if min(feature.shape) < 4 or any(a < b for a, b in zip(roi.shape, feature.shape)):
            continue
        _, score, _, (x, y) = cv2.minMaxLoc(cv2.matchTemplate(roi, feature, cv2.TM_CCOEFF_NORMED))
        if score < (0.66 if zone_header else 0.61 if name == "waypoint" else 0.64):
            continue
        if zone_header:
            zone = names[name]
        else:
            labels.append({"x": x + int(w*0.11), "y": y + int(h*0.10), "w": feature.shape[1],
                           "h": feature.shape[0], "text": names[name], "score": score})
    labels.sort(key=lambda item: -item["score"])
    return zone, labels


def match_portal_label(gray: np.ndarray, x: int, y: int) -> str:
    h, w = gray.shape[:2]
    scale = h / 576.0
    area = gray[max(0, y-round(20*scale)):y, max(0, x-round(31*scale)):x+round(31*scale)]
    best, label = 0.60, ""
    for name, text in (("tower_icon", "데샤르의 첨탑"), ("road_icon", "통곡의 길")):
        feature = _label_features()[name]
        if scale != 1:
            feature = cv2.resize(feature, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if any(a < b for a, b in zip(area.shape, feature.shape)):
            continue
        _, score, _, _ = cv2.minMaxLoc(cv2.matchTemplate(area, feature, cv2.TM_CCOEFF_NORMED))
        if score > best:
            best, label = score, text
    return label


def world_sign_boxes(frame, name):
    # Translucent plates can merge with terrain in a dark connected-component mask.
    # Group the bright glyphs instead, requiring dark padding on all four sides.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scale = h / 576
    pad = max(2, round(3 * scale))
    ink = cv2.inRange(gray, 102, 255)
    groups = cv2.dilate(ink, np.ones((1, 2*pad+1), np.uint8))
    boxes = []
    for x, y, width, height, _ in cv2.connectedComponentsWithStats(groups)[2][1:]:
        x, y, width, height = map(int, (x, y, width, height))
        if not (6*scale <= height <= 12*scale and
                len(name)*6*scale <= width-2*pad <= len(name)*12*scale and
                .04*w < x < w*.96-width and .08*h < y < .78*h-height):
            continue
        glyph = gray[y:y+height, x:x+width]
        edge = max(1, round(2*scale))
        if all(np.mean(strip) < 68 for strip in (
                glyph[:, :pad], glyph[:, -pad:], gray[y-edge:y, x:x+width],
                gray[y+height:y+height+edge, x:x+width])):
            boxes.append((x+width//2, y+height//2, glyph.copy()))
    return boxes


def _sign_ink(gray):
    return np.clip((gray.astype(np.float32)-55)/100, 0, 1)


def _sign_position(gray, x, y, glyph):
    gh, gw = glyph.shape
    left, top = x-gw//2, y-gh//2
    area = gray[top-2:top+gh+2, left-2:left+gw+2]
    ref = _sign_ink(glyph)
    if area.shape != (gh+4, gw+4) or ref.std() < .1:
        return None
    scores = cv2.matchTemplate(_sign_ink(area), ref, cv2.TM_CCOEFF_NORMED)
    _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
    if score >= .90:
        return x+dx-2, y+dy-2


def native_sign_matches(frame, worker, x, y, glyph, recognize, name):
    h, w = frame.shape[:2]
    scale = h/576
    gh = round(52*scale)
    gw = max(round(80*scale), glyph.shape[1]+round(20*scale))
    left, top = x-gw//2, y-gh//2
    if min(left, top, w-left-gw, h-top-gh) < 0:
        return False
    try:
        reply = worker("screenshot", dict(portalRoi=[left, top, gw, gh, w, h]), timeout=1.1)
        if not reply or not reply.get("ok") or reply.get("emergencyStopped"):
            return False
        native = cv2.imread(reply["path"], cv2.IMREAD_COLOR)
        if native is None or native.shape[0] <= gh:
            return False
        nh, nw = native.shape[:2]
        small = cv2.resize(native, (gw, gh), interpolation=cv2.INTER_AREA)
        pos = _sign_position(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), x-left, y-top, glyph)
        if pos is None:
            return False
        name = normalize_ko_text(name)
        if not name or is_interaction_label(name):
            return False

        def centered_labels(image, zoom, origin_x=0, origin_y=0):
            nearby = []
            for row in recognize(image, upscale=zoom) or []:
                cx = (origin_x + row["x"] + row["w"]/2)*gw/nw
                cy = (origin_y + row["y"] + row["h"]/2)*gh/nh
                if abs(cx-pos[0]) <= max(2, 4*scale) and abs(cy-pos[1]) <= max(2, 3*scale):
                    nearby.append(normalize_ko_text(row.get("text")))
            return nearby

        reads = [centered_labels(native, zoom) for zoom in (1.5, 2)]
        if all(labels == [name] for labels in reads):
            return True
        if any(label != name and classify_label_target(label, {}) == "avoid"
               for labels in reads for label in labels):
            return False

        # The reference already includes horizontal margins. Keep vertical context too.
        height, width = glyph.shape
        height = max(height, round(11*scale))
        x0, y0 = pos[0]-width//2, pos[1]-height//2
        left_px, right_px = round(x0*nw/gw), round((x0+width)*nw/gw)
        top_px, bottom_px = round(y0*nh/gh), round((y0+height)*nh/gh)
        part = native[top_px:bottom_px, left_px:right_px]
        gray = np.clip((part.min(axis=2).astype(float)-96)*3, 0, 255).astype(np.uint8)
        pad = 12
        crop = cv2.cvtColor(np.pad(gray, pad), cv2.COLOR_GRAY2BGR)
        return all(centered_labels(crop, zoom, left_px-pad, top_px-pad) == [name]
                   for zoom in (1.5, 2.5))
    except (OSError, KeyError, cv2.error, RuntimeError, ValueError, TypeError):
        return False


def read_world_signs(frame, name, recognize, worker=None, engine=None):
    name = normalize_ko_text(name)
    if not name or is_interaction_label(name):
        return []
    h, w = frame.shape[:2]
    boxes = [(x, y, g) for x, y, g in world_sign_boxes(frame, name)
             if .28*w < x < .72*w and .18*h < y < .71*h]
    if len(boxes) > 8:
        return []
    matches = []
    for x, y, glyph in boxes:
        if worker is not None:
            reader = engine.recognize_bgr if engine is not None else recognize
            if native_sign_matches(frame, worker, x, y, glyph, reader, name):
                matches.append((x, y, name, glyph))
            continue
        for contrast in (2.2, 3.5):
            # Enlarge isolated text on white for the local Korean OCR engine.
            mono = np.clip(255 - (glyph.astype(np.float32)-45)*contrast, 0, 255).astype(np.uint8)
            crop = cv2.copyMakeBorder(mono, 5, 5, 4, 4, cv2.BORDER_CONSTANT, value=255)
            crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            lines = recognize(cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)) or []
            if len(lines) == 1 and normalize_ko_text(lines[0].get("text")) == name:
                matches.append((x, y, name, glyph))
                break
    return matches


def verified_world_signs(frame, signs):
    if frame is None or len(signs) != 1:
        return []
    x, y, name, reference = signs[0]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    pos = _sign_position(gray, x, y, reference)
    if pos is None:
        return []
    # Match a fixed patch even if compression changes component edges by a pixel.
    hits = [(u, v) for u, v, glyph in world_sign_boxes(frame, name)
            if all(abs(a-b) <= 1 for a, b in zip(glyph.shape, reference.shape))
            and _sign_position(gray, u, v, reference) is not None]
    if len(hits) != 1 or any(abs(a-b) > 1 for a, b in zip(hits[0], pos)):
        return []
    return [(*pos, name)]


def extract_dark_label_boxes_bgr(img_bgr: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """화면 중앙 플레이 영역에서 어두운 명판(거점/체크포인트/출입구/보급품 이름표) 바운딩 박스를 추출합니다."""
    if img_bgr is None or img_bgr.ndim != 3:
        return []
    h, w = img_bgr.shape[:2]
    if h < 120 or w < 160:
        return []

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    dark = (gray <= 45).astype(np.uint8) * 255
    dark[:int(h * 0.015), :] = 0
    dark[int(h * 0.80):, :] = 0
    dark[:, :int(w * 0.015)] = 0
    dark[:, int(w * 0.97):] = 0

    closed = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((3, 7), np.uint8))
    cnts, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    boxes: List[Tuple[int, int, int, int]] = []
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < max(22, int(w * 0.024)) or bw > int(w * 0.24):
            continue
        if bh < max(10, int(h * 0.016)) or bh > int(h * 0.065):
            continue
        if (bw / float(max(1, bh))) < 1.5:
            continue
        roi = gray[y:y + bh, x:x + bw]
        if roi.size == 0 or float(np.max(roi)) < 95.0:
            continue
        boxes.append((int(x), int(y), int(bw), int(bh)))
    return boxes


class PersistentWinRtOcr:
    """상주 PowerShell WinRT Korean OCR 프로세스 (호출당 ~50~100ms, 메인 루프 비차단용)."""

    def __init__(self, lang: str = "ko") -> None:
        self.lang = lang
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._closed = False

    def _ensure_proc(self) -> Optional[subprocess.Popen[str]]:
        if self._closed:
            return None
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        ps_script = rf"""
$ProgressPreference = 'SilentlyContinue'
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType = WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime] | Out-Null
[Windows.Globalization.Language, Windows.Globalization, ContentType = WindowsRuntime] | Out-Null
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {{ $_.Name -eq "AsTask" -and $_.IsGenericMethodDefinition -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -like "IAsyncOperation*" }})[0]
function Await($WinRtTask, $ResultType) {{
  $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
  $netTask = $asTask.Invoke($null, @($WinRtTask))
  $netTask.Wait(-1) | Out-Null
  $netTask.Result
}}
$lang = [Windows.Globalization.Language]::new("{self.lang}")
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($lang)
if ($null -eq $engine) {{ $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages() }}
Write-Output "READY"
while (($lineIn = [Console]::In.ReadLine()) -ne $null) {{
  $imgPath = $lineIn.Trim()
  if (-not $imgPath) {{ Write-Output "[]"; continue }}
  try {{
    $file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($imgPath)) ([Windows.Storage.StorageFile])
    $stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
    $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
    $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
    $res = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
    $items = @()
    foreach ($ln in $res.Lines) {{
      $x0 = ($ln.Words | ForEach-Object {{ $_.BoundingRect.X }} | Measure-Object -Minimum).Minimum
      $y0 = ($ln.Words | ForEach-Object {{ $_.BoundingRect.Y }} | Measure-Object -Minimum).Minimum
      $x1 = ($ln.Words | ForEach-Object {{ $_.BoundingRect.X + $_.BoundingRect.Width }} | Measure-Object -Maximum).Maximum
      $y1 = ($ln.Words | ForEach-Object {{ $_.BoundingRect.Y + $_.BoundingRect.Height }} | Measure-Object -Maximum).Maximum
      $items += @{{ text = $ln.Text; x = [int]$x0; y = [int]$y0; w = [int]($x1 - $x0); h = [int]($y1 - $y0) }}
    }}
    $stream.Dispose()
    $json = ConvertTo-Json -InputObject @($items) -Compress
    Write-Output $json
  }} catch {{
    Write-Output "[]"
  }}
}}
"""
        try:
            enc = base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-EncodedCommand", enc],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                creationflags=creationflags,
            )
            assert proc.stdin is not None and proc.stdout is not None
            self._proc = proc
            if self._closed:
                proc.kill()
                return None
            for _ in range(12):
                ready = proc.stdout.readline()
                if not ready:
                    break
                if ready.strip() == "READY" and not self._closed:
                    return self._proc
            proc.kill()
        except Exception:
            pass
        return None

    def recognize_bgr(self, bgr: np.ndarray, upscale: float = 2.5) -> List[Dict[str, Any]]:
        """BGR 크롭 이미지를 (필요 시 확대) Windows WinRT OCR로 읽어 [{'text','x','y','w','h'}]를 반환합니다."""
        if bgr is None or bgr.size == 0 or self._closed:
            return []
        send_img = bgr
        scale = float(max(1.0, upscale))
        if scale > 1.01:
            send_img = cv2.resize(bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        tmp_path = os.path.join(tempfile.gettempdir(), f"poe2_ocr_{os.getpid()}_{id(self)}.png")
        try:
            if not cv2.imwrite(tmp_path, send_img):
                return []
        except Exception:
            return []

        with self._lock:
            proc = self._ensure_proc()
            if proc is None or proc.stdin is None or proc.stdout is None:
                Path(tmp_path).unlink(missing_ok=True)
                return []
            try:
                proc.stdin.write(tmp_path + "\n")
                proc.stdin.flush()
                raw_line = proc.stdout.readline().strip()
                if not raw_line:
                    return []
                parsed = json.loads(raw_line)
                if isinstance(parsed, dict):
                    parsed = [parsed]
                if not isinstance(parsed, list):
                    return []
                out: List[Dict[str, Any]] = []
                for it in parsed:
                    if not isinstance(it, dict):
                        continue
                    txt = str(it.get("text") or "").strip()
                    if not txt:
                        continue
                    out.append({
                        "text": txt,
                        "x": int(round(float(it.get("x", 0)) / scale)),
                        "y": int(round(float(it.get("y", 0)) / scale)),
                        "w": max(1, int(round(float(it.get("w", 1)) / scale))),
                        "h": max(1, int(round(float(it.get("h", 1)) / scale))),
                    })
                return out
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
                self._proc = None
                return []
            finally:
                Path(tmp_path).unlink(missing_ok=True)

    def close(self) -> None:
        self._closed = True
        proc, self._proc = self._proc, None
        if proc is not None:
            proc.kill()
            proc.wait(timeout=0.20)


def parse_quest_and_zone_from_ocr_lines(lines: List[Dict[str, Any]], crop_h: int) -> Tuple[str, str]:
    """우측 상단 OCR 결과에서 (구역 이름, 퀘스트 목표)를 추출합니다."""
    zone_txt = ""
    quest_lines: List[str] = []
    for ln in sorted(lines, key=lambda x: int(x.get("y", 0))):
        t = str(ln.get("text") or "").strip()
        if not t:
            continue
        tn = normalize_ko_text(t)
        if "몬스터레벨" in tn or "서버" in tn or "리그" in tn or "무선" in tn:
            continue
        y = int(ln.get("y", 0))
        if y <= int(crop_h * 0.25) and not zone_txt and len(tn) >= 2:
            if not re.search(r"(?:^|\s)\d{1,3}$", t):
                zone_txt = t
        elif y >= int(crop_h * 0.42):
            quest_lines.append(t)
    actionable = [q for q in quest_lines if not _is_quest_title_only_line(q)]
    if actionable:
        primary = [q for q in actionable if "위험에처한" not in normalize_ko_text(q) and "보급품" not in normalize_ko_text(q)]
        chosen = primary[:1] if primary else actionable[:1]
        return zone_txt, " ".join(chosen).strip()
    return zone_txt, " ".join(quest_lines[:2]).strip()


def _scene_history(path, offset=0):
    """Read only client scene events, never chat or inferred quest completions."""
    visits = []
    reset = False
    try:
        with Path(path).open("rb") as stream:
            stream.seek(0, 2)
            start = max(offset, stream.tell() - 16 * 1024 * 1024)
            stream.seek(start)
            if start > offset:
                stream.readline()
            for raw in stream:
                if b"[SCENE]" not in raw and b"[LOADING SCREEN]" not in raw:
                    continue
                line = raw.decode("utf8", "replace").strip()
                if not re.match(r"^(?:[^\[]*\[(?:INFO|DEBUG) Client \d+\]\s*)?\[(?:SCENE|LOADING SCREEN)\]", line):
                    continue
                if _SESSION_END.search(line):
                    visits.clear()
                    reset = True
                    continue
                name = _place(parse_zone_entry_line(line))
                if name and (not visits or visits[-1] != name):
                    visits.append(name)
    except OSError:
        pass
    return visits, reset


def _native_destination(frame, worker, engine, recognize):
    h, w = frame.shape[:2]
    rw, rh = int(.30*w), int(.20*h)
    roi = [w-rw, int(.16*h), rw, rh, w, h]
    try:
        reply = worker("screenshot", dict(portalRoi=roi), timeout=1.1)
        if not reply or not reply.get("ok") or reply.get("emergencyStopped"):
            return ""
        image = cv2.imread(reply["path"], cv2.IMREAD_COLOR)
        if image is None:
            return ""
        nh, nw = image.shape[:2]
        if nh <= rh or not .85 < (nw*rh)/(nh*rw) < 1.15:
            return ""
        lines = engine.recognize_bgr(image, upscale=max(1., min(3., 520/nh))) if engine else recognize(image)
        for line in sorted(lines or [], key=lambda item: item.get("y", 0)):
            raw = line.get("text", "")
            if _destination(raw):
                return raw
            if _classify_action_kind(raw)[0] != "unknown":
                break
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, cv2.error):
        pass
    return ""


class QuestGoalTracker:
    """클라이언트 로그 + 비동기 화면 OCR 기반 현재 구역/목적지 추적 및 맵 전환 상태 관리자."""

    def __init__(
        self,
        log_path: Optional[Path] = None,
        ocr_fn: Optional[Callable[[np.ndarray], List[Dict[str, Any]]]] = None,
        ocr_interval_sec: float = 1.8,
        enable_async_ocr: bool = True,
    ) -> None:
        self.log_path = Path(log_path) if log_path is not None else find_poe2_log_path()
        self.ocr_interval_sec = max(0.4, float(ocr_interval_sec))
        self.enable_async_ocr = bool(enable_async_ocr)
        self._ocr_engine: Optional[PersistentWinRtOcr] = None
        if ocr_fn is not None:
            self._ocr_fn = ocr_fn
        else:
            self._ocr_engine = PersistentWinRtOcr("ko")
            self._ocr_fn = lambda bgr: self._ocr_engine.recognize_bgr(bgr, upscale=2.5) if self._ocr_engine else []

        self._lock = threading.RLock()
        self._worker: Optional[threading.Thread] = None
        self._log_stamp = None
        self._log_zone: Optional[str] = None
        self._epoch = 0
        self._changed = False
        self._instance_changed = False
        self.portal_worker = None
        self.portal_observations = []
        self._reference: Optional[np.ndarray] = None
        self._last_ocr_ts = -math.inf
        self._world_signs = []
        self._sign_scope = None
        self._sign_time = -math.inf

        self.current_zone: str = ""
        self.instance_area: str = ""
        self.instance_seed: str = ""
        self.instance_key: str = ""
        self.quest_objective: str = ""
        self.raw_quest_ocr: str = ""
        self.visited_zones: List[str] = []
        self.goal_profile: Dict[str, Any] = build_goal_profile("", "", [])
        self.avoid_boxes: List[Dict[str, Any]] = []
        self.goal_points: List[Tuple[int, int, str]] = []
        self.matched_goal_text: str = ""

        self.stage_id: str = ""
        self.stage_seq: int = 0
        self.stage_change_count: int = 0
        self.action_kind: str = "unknown"
        self.confirmed_goal: str = ""
        self._confirmed_obs: Optional[Dict[str, Any]] = None
        self._pending_stage: Optional[Dict[str, Any]] = None
        self._obs_seq: int = 0
        self._independent_obs_count: int = 0
        self._last_obs_id: Optional[str] = None
        self._farming_active: bool = False
        self._farming_label: str = "골드 마련 · 미탐험 통로"
        self._story_snapshot: Optional[Dict[str, Any]] = None

    def set_farming_mode(self, active: bool, label: str = "골드 마련 · 미탐험 통로") -> None:
        with self._lock:
            want = bool(active)
            if want and not self._farming_active:
                self._story_snapshot = {
                    "stage_id": self.stage_id,
                    "quest_objective": self.quest_objective,
                    "goal_profile": dict(self.goal_profile),
                    "confirmed_goal": self.confirmed_goal,
                    "action_kind": self.action_kind,
                    "confirmed_obs": dict(self._confirmed_obs) if self._confirmed_obs else None,
                }
                self._farming_active = True
                self._farming_label = str(label or "골드 마련 · 미탐험 통로")
                self._pending_stage = None
            elif not want and self._farming_active:
                self._farming_active = False
                snap = self._story_snapshot
                self._story_snapshot = None
                self._pending_stage = None
                if snap:
                    self.stage_id = snap["stage_id"]
                    self.quest_objective = snap["quest_objective"]
                    self.goal_profile = dict(snap["goal_profile"])
                    self.confirmed_goal = snap["confirmed_goal"]
                    self.action_kind = snap["action_kind"]
                    self._confirmed_obs = snap["confirmed_obs"]

    def close(self) -> None:
        self.invalidate_frame()
        if self._ocr_engine is not None:
            self._ocr_engine.close()
        if self._worker is not None:
            self._worker.join(timeout=0.15)

    def invalidate_frame(self) -> None:
        with self._lock:
            self._world_signs = []
            self._epoch += 1
            self._last_ocr_ts = -math.inf
            self._reference = None
            self.portal_observations = []
            self.avoid_boxes = []
            self.goal_points = []
            self.matched_goal_text = ""

    def _default_stage_id(self, zone: str) -> str:
        zn = normalize_ko_text(zone)
        return f"{zn}:default" if zn else ""

    def _apply_zone_update(self, new_zone: Optional[str], new_quest: Optional[str], obs_seq: Optional[int] = None,
                           *, history_loaded=False) -> None:
        z = str(new_zone or "").strip()
        if z and normalize_ko_text(z) != normalize_ko_text(self.current_zone):
            target = _destination(self.quest_objective)
            # A waypoint can skip several walking hops or take us through town.
            carry = (self.quest_objective if not self._farming_active
                     and target and _hop(_place(z), target) else "")
            if not history_loaded and self.current_zone and self.visited_zones[-1:] != [self.current_zone]:
                self.visited_zones.append(self.current_zone)
            self.current_zone = z
            self.quest_objective = carry
            self._pending_stage = None
            self._confirmed_obs = None
            self.action_kind = "find"
            self.stage_id = self._default_stage_id(z)
            self.stage_seq += 1
            self.stage_change_count += 1
            self.goal_profile = build_goal_profile(self.current_zone, carry, self.visited_zones)
            self.confirmed_goal = str(self.goal_profile.get("goalSummary") or z)
            self.invalidate_frame()
            self._changed = True

        q_raw = str(new_quest or "").strip()
        if q_raw:
            self.raw_quest_ocr = q_raw
            if self._farming_active:
                return
            obs = _extract_quest_observation(q_raw, self.current_zone)
            destination = _destination(q_raw)
            if destination and destination == _place(self.current_zone):
                return
            active = _destination(self.quest_objective)
            if (active and destination and destination != active
                    and self.goal_profile.get("routeHop")
                    and any(_place(v) == destination for v in self.visited_zones)):
                return
            if (_place(self.current_zone) in _LINKS and not _destination(q_raw)
                    and (re.search("이동|진입|입장", q_raw)
                         or (_destination(self.quest_objective) and obs["action_kind"] == "unknown"))):
                return
            if not obs["is_valid"]:
                return
            if self._confirmed_obs is not None and _stages_equivalent(self._confirmed_obs, obs):
                self._pending_stage = None
                return
            cur_obs_seq = self._obs_seq if obs_seq is None else int(obs_seq)
            if self._pending_stage is not None and _stages_equivalent(self._pending_stage, obs):
                if cur_obs_seq != self._pending_stage["last_obs_seq"]:
                    self._pending_stage["count"] += 1
                    self._pending_stage["last_obs_seq"] = cur_obs_seq
                    self._pending_stage["raw"] = obs["raw"]
            else:
                self._pending_stage = dict(obs, count=1, last_obs_seq=cur_obs_seq)

            if self._pending_stage["count"] >= 2:
                chosen = self._pending_stage
                self._pending_stage = None
                self._confirmed_obs = chosen
                zone_prefix = normalize_ko_text(self.current_zone) or "unknown"
                new_stage_id = f"{zone_prefix}:{chosen['stage_key']}"
                if new_stage_id != self.stage_id:
                    self.stage_id = new_stage_id
                    self.stage_seq += 1
                    self.stage_change_count += 1
                self.action_kind = chosen["action_kind"]
                self.quest_objective = chosen["raw"]
                self.goal_profile = build_goal_profile(self.current_zone, self.quest_objective, self.visited_zones)
                if self.action_kind == "deliver":
                    self.confirmed_goal = chosen["raw"]
                    self.goal_profile["goalSummary"] = self.confirmed_goal
                else:
                    self.confirmed_goal = str(self.goal_profile.get("goalSummary") or chosen["raw"])
        elif not self.stage_id and self.current_zone:
            self.stage_id = self._default_stage_id(self.current_zone)
            self.goal_profile = build_goal_profile(self.current_zone, self.quest_objective, self.visited_zones)
            self.confirmed_goal = str(self.goal_profile.get("goalSummary") or self.current_zone)

    def _process_frame_ocr(self, img_bgr: np.ndarray, epoch: int, obs_seq: Optional[int] = None) -> None:
        h, w = img_bgr.shape[:2]
        if h < 120 or w < 160:
            return
        try:
            from .portal_detail import read_portal_detail
        except ImportError:
            read_portal_detail = None
        with self._lock:
            scope = (self.current_zone, self.instance_key, self.stage_id)
            name = normalize_ko_text(self.goal_profile.get("goalSummary"))
            route = self.goal_profile.get("routeHop") if not self._farming_active else ""
        started = time.monotonic()
        signs = []
        if name and (route or re.search("야영지|아르두라|아르듀라|encampment|caravan", scope[0], re.I)):
            signs = read_world_signs(img_bgr, name, self._ocr_fn, self.portal_worker, self._ocr_engine)
        with self._lock:
            if self._epoch != epoch:
                return
            self._world_signs, self._sign_scope, self._sign_time = signs, scope, started
        detail = []
        worker = self.portal_worker
        if worker is not None and self._ocr_engine and read_portal_detail is not None:
            detail = read_portal_detail(img_bgr, self._ocr_engine, worker, index=obs_seq or 0)
        local_zone, labels = _match_local_labels(img_bgr) if self._ocr_engine else ("", [])
        q_crop = img_bgr[int(h*0.03):int(h*0.36), int(w*0.72):]
        zone, quest = parse_quest_and_zone_from_ocr_lines(self._ocr_fn(q_crop), q_crop.shape[0])
        if (worker and not self._farming_active and _place(scope[0]) in _LINKS
                and not field_interaction_target(quest, scope[0])):
            native = _native_destination(img_bgr, worker, self._ocr_engine, self._ocr_fn)
            if native or _destination(quest):
                quest = native
        mx0, my0 = int(w*0.02), int(h*0.02)
        mid_crop = img_bgr[my0:int(h*0.80), mx0:int(w*0.96)]
        for line in self._ocr_fn(mid_crop) or []:
            lx, ly = mx0+int(line.get("x", 0)), my0+int(line.get("y", 0))
            if lx > int(w * 0.72) and ly < int(h * 0.38):
                continue
            labels.append(dict(line, x=lx, y=ly))
        if self._ocr_engine:
            for x, y, bw, bh in [b for b in extract_dark_label_boxes_bgr(img_bgr) if not (b[0] > int(w * 0.72) and b[1] < int(h * 0.38))][:8]:
                if any(abs(l["x"] - x) < 16 and abs(l["y"] - y) < 10 for l in labels):
                    continue
                crop = img_bgr[max(0, y-6):y+bh+6, max(0, x-6):x+bw+6]
                for ln in self._ocr_engine.recognize_bgr(crop, upscale=4.0):
                    labels.append(dict(ln, x=x, y=y, w=bw, h=bh))
        with self._lock:
            if self._epoch != epoch:
                return
            zone = local_zone or (zone if len(normalize_ko_text(zone)) >= 3 else "")
            self._apply_zone_update(self._log_zone or zone, quest, obs_seq=obs_seq)
            self.avoid_boxes = []
            self.goal_points = []
            accepted = []
            self.portal_observations = []
            for line in detail + labels:
                text = str(line.get("text") or "").strip()
                if "portalX" in line:
                    text = canonical_exit(text,self.goal_profile)
                    if not text:
                        continue
                if "portalX" in line and normalize_ko_text(text) == self.goal_profile.get("questInteraction"):
                    continue
                kind = classify_label_target(text, self.goal_profile)
                if kind == "neutral":
                    continue
                x, y = int(line["x"]), int(line["y"])
                bw, bh = int(line.get("w", 24)), int(line.get("h", 12))
                cx, cy = x+bw//2, y+bh//2
                if any(abs(cx-px) < max(12, pw//2) and abs(cy-py) < 10 for px, py, pw in accepted):
                    continue
                accepted.append((cx, cy, bw))
                if kind == "goal" and "portalX" in line:
                    self.portal_observations.append((line["portalX"],line["portalY"],cx,cy,text))
                if kind == "avoid":
                    self.avoid_boxes.append({"x": x, "y": y, "w": bw, "h": bh, "cx": cx, "cy": cy, "label": text})
                else:
                    self.goal_points.append((cx, cy, text))
            self._reference = img_bgr
            self.matched_goal_text = self.goal_points[0][2] if self.goal_points else ""

    def _same_label(self, frame: Optional[np.ndarray], cx: int, cy: int) -> bool:
        if frame is None or self._reference is None or frame.shape != self._reference.shape:
            return False
        patch = np.s_[max(0, cy-5):cy+6, max(0, cx-14):cx+15]
        return cv2.mean(cv2.absdiff(self._reference[patch], frame[patch]))[1] < 26

    def step(
        self,
        img_bgr: Optional[np.ndarray],
        now: Optional[float] = None,
        sync_ocr: bool = False,
        obs_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        cur = time.time() if now is None else float(now)
        if self.log_path is not None:
            try:
                stat = self.log_path.stat()
                stamp = stat.st_size, stat.st_mtime_ns, stat.st_ino
            except OSError:
                stamp = None
            if stamp != self._log_stamp:
                prev = self._log_stamp
                appended = stamp and prev and stamp[2] == prev[2] and stamp[0] > prev[0]
                log_zone, area_code, seed = read_latest_instance_state(self.log_path, since_byte=prev[0] if appended else 0)
                history, reset = _scene_history(self.log_path, prev[0] if appended else 0) if stamp else ([], False)
                self._log_stamp = stamp
                with self._lock:
                    previous_seed = self.instance_seed
                    if reset or (prev and not appended and stamp):
                        self.instance_seed = self.instance_area = self.instance_key = ""
                        self.current_zone = self._log_zone = ""
                        self.quest_objective = self.stage_id = self.confirmed_goal = ""
                        self._pending_stage = self._confirmed_obs = self._story_snapshot = None
                        self.goal_profile = build_goal_profile("")
                        self.visited_zones.clear()
                        self.invalidate_frame()
                    prior = []
                    if history:
                        prior = history[:-1] if history[-1] == _place(log_zone) else history
                        if not appended or reset:
                            self.visited_zones = prior
                        elif prior:
                            for name in [self.current_zone, *prior]:
                                if name and self.visited_zones[-1:] != [name]:
                                    self.visited_zones.append(name)
                    if seed and seed != self.instance_seed:
                        had_seed = bool(previous_seed and previous_seed != seed)
                        self.instance_seed = seed
                        if area_code:
                            self.instance_area = area_code
                        self.instance_key = f"{self.instance_area}:{self.instance_seed}"
                        if had_seed:
                            self._instance_changed = True
                            self._pending_stage = None
                            self.invalidate_frame()
                    elif area_code and not self.instance_area:
                        self.instance_area = area_code
                        if self.instance_seed:
                            self.instance_key = f"{self.instance_area}:{self.instance_seed}"
                    if log_zone or not appended:
                        self._log_zone = log_zone
                    if log_zone:
                        self._apply_zone_update(log_zone, None, history_loaded=bool(prior))
        with self._lock:
            same_obs = obs_id is not None and obs_id == self._last_obs_id
            if img_bgr is not None and not same_obs and cur - self._last_ocr_ts >= self.ocr_interval_sec:
                self._obs_seq += 1
                self._independent_obs_count += 1
                if obs_id is not None:
                    self._last_obs_id = obs_id
                seq_for_run = self._obs_seq
                if sync_ocr:
                    self._process_frame_ocr(img_bgr, self._epoch, obs_seq=seq_for_run)
                    self._last_ocr_ts = cur
                elif self.enable_async_ocr and (self._worker is None or not self._worker.is_alive()):
                    self._last_ocr_ts = cur
                    self._worker = threading.Thread(
                        target=self._process_frame_ocr,
                        args=(img_bgr, self._epoch, seq_for_run),
                        daemon=True,
                    )
                    self._worker.start()
            changed, self._changed = self._changed, False
            inst_changed, self._instance_changed = self._instance_changed, False
            goals = [p for p in self.goal_points if self._same_label(img_bgr, p[0], p[1])]
            avoid = [dict(b) for b in self.avoid_boxes if self._same_label(img_bgr, b["cx"], b["cy"])]
            try:
                from .portal_detail import verified_portal_points
                portal_points = verified_portal_points(img_bgr, self.portal_observations)
            except ImportError:
                portal_points = []
            signs = (verified_world_signs(img_bgr, self._world_signs)
                     if self._sign_scope == (self.current_zone, self.instance_key, self.stage_id)
                     and time.monotonic()-self._sign_time < 2.0 else [])
            hop = self.goal_profile.get("routeHop")
            if (signs and hop and not self._farming_active and _place(self.current_zone) != "지구라트 야영지"
                    and _place(signs[0][2]) == hop and classify_label_target(hop, self.goal_profile) == "goal"):
                goals.insert(0, (*signs[0][:2], hop))
            matched = goals[0][2] if goals else ""
            if self._farming_active:
                story_id = self._story_snapshot["stage_id"] if self._story_snapshot else self.stage_id
                goal_text = self._farming_label
                stage_id_out = f"farming:{normalize_ko_text(self._farming_label)}"
                profile_out = dict(self.goal_profile, goalSummary=goal_text)
            else:
                story_id = self.stage_id
                stage_id_out = self.stage_id
                profile_out = dict(self.goal_profile)
                destination = _destination(self.quest_objective) if hop else ""
                goal_text = str(destination or profile_out.get("goalSummary") or self.confirmed_goal or "")
            return {
                "zoneChanged": changed,
                "instanceChanged": inst_changed,
                "instanceSeed": self.instance_seed,
                "instanceKey": self.instance_key,
                "currentZone": self.current_zone,
                "questObjective": self.quest_objective,
                "rawQuestOcr": self.raw_quest_ocr,
                "goalProfile": profile_out,
                "worldSignObserved": bool(self._world_signs),
                "worldSigns": signs,
                "avoidBoxes": avoid,
                "goalPoints": goals,
                "portalPoints": portal_points,
                "matchedGoalText": matched,
                "goalText": goal_text,
                "stageId": stage_id_out,
                "storyStageId": story_id,
                "stageSeq": self.stage_seq,
                "stageChangeCount": self.stage_change_count,
                "actionKind": self.action_kind,
                "obsSeq": self._obs_seq,
                "independentObsCount": self._independent_obs_count,
                "farmingMode": self._farming_active,
            }
