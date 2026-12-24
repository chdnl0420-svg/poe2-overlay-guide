from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
import ctypes
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import stat
import tempfile
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from log_watcher import PoeLogParser
import zone_router


SCHEMA_VERSION = 1
TOWN_GOAL_FILENAME = "town_goal.json"
MAX_FRESHNESS_SECONDS = 45.0
MAX_LOG_TAIL_BYTES = 262_144
MAX_GOAL_FILE_BYTES = 4096
_MAX_FIELD_LEN = 128
_DRIVE_REMOTE = 4
_GOAL_KEYS = frozenset({"version", "zone", "target", "quest_target", "observed_at"})
_CHAT_PREFIXES = ("#", "$", "@", "%", "&")

_CLIENT_HEADER_RE = re.compile(
    r"\[(?:INFO|DEBUG|WARN|ERROR|CRIT)\s+(?:KakaoClient|Client)\s+\d+\]\s*(.*)$",
    re.IGNORECASE,
)
_SESSION_END_RE = re.compile(
    r"(?:\[SCENE\]\s+Set Source\s+\[|\[LOADING SCREEN\]\s+\()"
    r"(?:login|title|select|character(?:\s*select(?:ion)?)?|캐릭터 선택|로그인)"
    r"[\])]",
    re.IGNORECASE,
)
_NON_ZONE_SCENE_RE = re.compile(
    r"^(?:\([^)]*\)|null|none|unknown|loading|login|title|select|\d+장|act\s*\d+|world|credits)$",
    re.IGNORECASE,
)
_KO_RIGHT_SUFFIX_RE = re.compile(
    r"^(?:\(으\)로|으로|로|에서|에게|에|의|을|를|은|는|이|가|까지|부터|도|만|와|과|쪽|방향|입구|출구|내부|안|근처|부근|외곽)"
)
_ENTRANCE_BETWEEN_RE = re.compile(r"^\s*(?:에\s*있는|에서)\s*$")
_ACTION_OR_TRANSITION_RE = re.compile(
    r"(?:이동|진입|입장|들어가|통과|가기|찾아가|찾기|건너|돌아가|복귀|귀환|가는\s*길|입구|출구|"
    r"처치|쓰러뜨|물리치|격파|사냥|회수|수집|획득|챙기|얻기|줍기|집기|"
    r"반납|전달|보고|대화|말걸|가져가|조사|상호작용|살펴보|해방|활성화|정화|열기|"
    r"\b(?:move|travel|enter|go\s+to|head\s+to|return|find|reach|pass|cross|"
    r"kill|defeat|slay|collect|retrieve|talk|speak|report|deliver|investigate|activate|cleanse)\b)",
    re.IGNORECASE,
)
_EXPLICIT_TRAVEL_RE = re.compile(
    r"(?:(?:\(으\)로|으로|로|에)\s*(?:이동|진입|입장|들어가|가기|통과|돌아가|복귀|귀환)|"
    r"입구\s*찾기|출구|가는\s*길|"
    r"\b(?:move|travel|go|head|enter|return)\s+(?:to|into)\b)",
    re.IGNORECASE,
)
_BLOCKED_OBJECTIVE_RE = re.compile(
    r"(?:(?:이동|진입|입장)\s*불가|잠김|잠겨|사용할\s*수\s*없)",
    re.IGNORECASE,
)
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_LOG_PARSER = PoeLogParser(
    {
        "zone_ko": r"\]\s*:\s*(.+?)(?:에|으로)\s*(?:진입했습니다|입장했습니다|들어왔습니다)\.?\s*$",
        "zone_en": r"\]\s*:\s*You have entered\s+(.+?)\.?\s*$",
    }
)


def _norm_space(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def _norm_key(text: str) -> str:
    return _norm_space(text).lower()


def _valid_unix_ts(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    ts = float(value)
    if not math.isfinite(ts) or ts <= 0.0:
        return None
    return ts


def _resolve_now(now: Optional[float]) -> Optional[float]:
    if now is None:
        return _valid_unix_ts(time.time())
    return _valid_unix_ts(now)


def _is_fresh(observed_at: float, now: float) -> bool:
    age = now - observed_at
    return 0.0 <= age <= MAX_FRESHNESS_SECONDS


def _is_remote_drive(drive_root: str) -> bool:
    if os.name != "nt" or not drive_root:
        return False
    try:
        return int(ctypes.windll.kernel32.GetDriveTypeW(drive_root)) == _DRIVE_REMOTE
    except Exception:
        return False


def _has_network_prefix(raw: str) -> bool:
    if len(raw) >= 2 and raw[0] in ("\\", "/") and raw[1] in ("\\", "/"):
        return True
    if "://" in raw:
        return True
    drive = PureWindowsPath(raw).drive
    if drive.startswith(("\\\\", "//")):
        return True
    return False


def _coerce_local_path(raw_path: Any) -> Optional[Path]:
    if raw_path is None or isinstance(raw_path, (bytes, bytearray)):
        return None
    try:
        raw = os.fspath(raw_path)
    except TypeError:
        return None
    if not isinstance(raw, str) or not raw.strip() or "\x00" in raw:
        return None
    if _has_network_prefix(raw):
        return None
    try:
        abs_raw = os.path.abspath(raw)
    except (OSError, ValueError):
        return None
    if _has_network_prefix(abs_raw):
        return None
    if os.name == "nt":
        drive = PureWindowsPath(abs_raw).drive
        if drive and _is_remote_drive(drive + "\\"):
            return None
    return Path(raw)


def _is_reparse_or_link(st: os.stat_result) -> bool:
    return stat.S_ISLNK(st.st_mode) or bool(getattr(st, "st_file_attributes", 0) & 0x400)


def _resolved_is_local(path: Path) -> bool:
    try:
        resolved = path.resolve(strict=True)
    except OSError:
        return False
    raw = str(resolved)
    if _has_network_prefix(raw):
        return False
    if os.name == "nt":
        drive = PureWindowsPath(raw).drive
        if drive and _is_remote_drive(drive + "\\"):
            return False
    return True


def _safe_regular_file(path: Path) -> Optional[os.stat_result]:
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if _is_reparse_or_link(st) or not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
        return None
    if not _resolved_is_local(path):
        return None
    return st


def _safe_root_dir(root: Any, *, create: bool) -> Optional[Path]:
    base = _coerce_local_path(root)
    if base is None:
        return None
    try:
        st = os.lstat(base)
    except FileNotFoundError:
        if not create:
            return base
        for ancestor in base.parents:
            try:
                ast = os.lstat(ancestor)
            except FileNotFoundError:
                continue
            except OSError:
                return None
            if _is_reparse_or_link(ast) or not stat.S_ISDIR(ast.st_mode):
                return None
            if not _resolved_is_local(ancestor):
                return None
            break
        try:
            base.mkdir(parents=True, exist_ok=True)
            st = os.lstat(base)
        except OSError:
            return None
    except OSError:
        return None
    if _is_reparse_or_link(st) or not stat.S_ISDIR(st.st_mode):
        return None
    if not _resolved_is_local(base):
        return None
    return base


def _unlink_regular_file(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return True
    except OSError:
        return False
    if _is_reparse_or_link(st) or not stat.S_ISREG(st.st_mode):
        return False
    try:
        path.unlink(missing_ok=True)
    except OSError:
        return False
    return not path.exists()


def _valid_place_field(value: Any) -> Optional[str]:
    if type(value) is not str:
        return None
    cleaned = value.strip()
    if not cleaned or cleaned != value or len(cleaned) > _MAX_FIELD_LEN:
        return None
    if _CONTROL_CHAR_RE.search(cleaned):
        return None
    if cleaned.startswith(_CHAT_PREFIXES):
        return None
    return cleaned


def _validate_goal_payload(goal: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(goal, Mapping):
        return None
    if set(goal.keys()) != _GOAL_KEYS:
        return None
    version = goal.get("version")
    if type(version) is not int or version != SCHEMA_VERSION:
        return None
    zone = _valid_place_field(goal.get("zone"))
    target = _valid_place_field(goal.get("target"))
    quest_target = _valid_place_field(goal.get("quest_target"))
    observed_at = _valid_unix_ts(goal.get("observed_at"))
    if not zone or not target or not quest_target or observed_at is None:
        return None
    if zone == target or zone == quest_target:
        return None
    return {
        "version": SCHEMA_VERSION,
        "zone": zone,
        "target": target,
        "quest_target": quest_target,
        "observed_at": observed_at,
    }


def _build_strict_zone_index(
    zones: Any,
) -> Optional[
    Tuple[
        Dict[str, Set[str]],
        List[Tuple[str, Optional[str]]],
        Dict[str, List[str]],
    ]
]:
    if not isinstance(zones, (list, tuple)) or not zones:
        return None
    name_to_canonicals: Dict[str, Set[str]] = {}
    canonical_set: Set[str] = set()
    for entry in zones:
        if not isinstance(entry, Mapping):
            continue
        raw_name = entry.get("name_ko")
        if type(raw_name) is not str:
            continue
        canonical = raw_name.strip()
        if not canonical:
            continue
        canonical_set.add(canonical)
        names: List[str] = [canonical]
        raw_en = entry.get("name_en")
        if type(raw_en) is str and raw_en.strip():
            names.append(raw_en.strip())
        aliases = entry.get("aliases_ko")
        if isinstance(aliases, (list, tuple)):
            for alias in aliases:
                if type(alias) is str and alias.strip():
                    names.append(alias.strip())
        for nm in names:
            k = _norm_key(nm)
            if k:
                name_to_canonicals.setdefault(k, set()).add(canonical)
    if not canonical_set:
        return None
    search_items: List[Tuple[str, Optional[str]]] = []
    for k, canons in name_to_canonicals.items():
        if len(k) < 2:
            continue
        if len(canons) == 1:
            search_items.append((k, next(iter(canons))))
        else:
            search_items.append((k, None))
    search_items.sort(key=lambda item: len(item[0]), reverse=True)
    graph = zone_router.build_zone_graph(list(zones))
    return name_to_canonicals, search_items, graph


def _resolve_strict_zone(
    name: Any,
    name_to_canonicals: Dict[str, Set[str]],
) -> Optional[str]:
    if type(name) is not str:
        return None
    key = _norm_key(name)
    if not key:
        return None
    matches = name_to_canonicals.get(key)
    if not matches or len(matches) != 1:
        return None
    return next(iter(matches))


def _is_hangul(ch: str) -> bool:
    return "\uac00" <= ch <= "\ud7a3"


def _is_word_char(ch: str) -> bool:
    return _is_hangul(ch) or ("a" <= ch <= "z") or ("0" <= ch <= "9")


def _match_boundaries_ok(text: str, start: int, end: int) -> bool:
    if start > 0 and _is_word_char(text[start - 1]):
        return False
    if end >= len(text):
        return True
    nxt = text[end]
    if not _is_word_char(nxt):
        return True
    last_matched = text[end - 1]
    if _is_hangul(last_matched):
        return bool(_KO_RIGHT_SUFFIX_RE.match(text[end:]))
    return False


def _extract_zone_spans(
    text: str,
    search_items: List[Tuple[str, Optional[str]]],
) -> Tuple[List[Tuple[int, int, str]], bool]:
    norm_text = _norm_key(text)
    if not norm_text:
        return [], False
    occupied: List[Tuple[int, int]] = []
    matches: List[Tuple[int, int, Optional[str]]] = []
    for key, canonical in search_items:
        pos = 0
        while True:
            idx = norm_text.find(key, pos)
            if idx < 0:
                break
            end = idx + len(key)
            if _match_boundaries_ok(norm_text, idx, end):
                if not any(not (end <= s or idx >= e) for s, e in occupied):
                    occupied.append((idx, end))
                    matches.append((idx, end, canonical))
            pos = end
    matches.sort(key=lambda item: item[0])
    if any(canon is None for _, _, canon in matches):
        return [], True
    ordered: List[Tuple[int, int, str]] = []
    seen: Set[str] = set()
    for start, end, canon in matches:
        assert canon is not None
        if canon not in seen:
            seen.add(canon)
            ordered.append((start, end, canon))
    return ordered, False


def _extract_explicit_objective(item: Any) -> Optional[str]:
    if isinstance(item, Mapping):
        raw = item.get("objective")
        if type(raw) is not str:
            return None
        cleaned = _norm_space(raw)
        return cleaned or None
    if type(item) is str:
        cleaned = _norm_space(item)
        return cleaned or None
    return None


def _has_action_or_transition(line: str, mentioned: List[str]) -> bool:
    goal_type, _ = zone_router._extract_goal_type_and_target(line, mentioned, cur_meta=None)
    if goal_type in ("맵 입구", "몬스터·보스", "오브젝트", "마을 복귀"):
        return True
    return bool(_ACTION_OR_TRANSITION_RE.search(line))


def _is_explicit_travel_line(line: str) -> bool:
    goal_type, _ = zone_router._extract_goal_type_and_target(line, [], cur_meta=None)
    if goal_type == "맵 입구":
        return True
    return bool(_EXPLICIT_TRAVEL_RE.search(line))


def _unique_next_hop(
    start: str,
    goal: str,
    graph: Dict[str, List[str]],
    zones: Sequence[Mapping[str, Any]],
) -> Optional[str]:
    if not start or not goal or start == goal:
        return None
    if start not in graph or goal not in graph:
        return None
    dist: Dict[str, int] = {start: 0}
    first_hops: Dict[str, Set[str]] = {start: set()}
    queue: deque[str] = deque([start])
    while queue:
        node = queue.popleft()
        if goal in dist and dist[node] >= dist[goal]:
            continue
        next_d = dist[node] + 1
        for nb in graph.get(node, ()):
            hops = {nb} if node == start else first_hops[node]
            if nb not in dist:
                dist[nb] = next_d
                first_hops[nb] = set(hops)
                queue.append(nb)
            elif dist[nb] == next_d:
                first_hops[nb].update(hops)
    if goal not in dist:
        return None
    hops_to_goal = first_hops.get(goal, set())
    if len(hops_to_goal) != 1:
        return None
    next_hop = next(iter(hops_to_goal))
    path = zone_router.find_shortest_path(start, goal, list(zones))
    if len(path) < 2 or path[0] != start or path[-1] != goal or path[1] != next_hop:
        return None
    return next_hop


def resolve_goal(
    zone: str,
    quests: Sequence[Any],
    zones: Sequence[Mapping[str, Any]],
    *,
    log_zone: str,
    observed_at: float,
    now: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    obs_ts = _valid_unix_ts(observed_at)
    now_ts = _resolve_now(now)
    if obs_ts is None or now_ts is None or not _is_fresh(obs_ts, now_ts):
        return None
    if not isinstance(quests, (list, tuple)) or not quests:
        return None
    index = _build_strict_zone_index(zones)
    if index is None:
        return None
    name_to_canonicals, search_items, graph = index
    cur_zone = _resolve_strict_zone(zone, name_to_canonicals)
    cur_log = _resolve_strict_zone(log_zone, name_to_canonicals)
    if not cur_zone or not cur_log or cur_zone != cur_log:
        return None

    matched_destinations: Set[str] = set()
    route_quests: List[Dict[str, str]] = []
    non_place_quests: List[Dict[str, str]] = []

    for item in quests:
        line = _extract_explicit_objective(item)
        if not line:
            continue
        if _CONTROL_CHAR_RE.search(line) or line.startswith(_CHAT_PREFIXES):
            continue
        if _BLOCKED_OBJECTIVE_RE.search(line):
            return None
        spans, hit_ambiguous = _extract_zone_spans(line, search_items)
        if hit_ambiguous:
            return None
        mentioned = [canon for _, _, canon in spans]
        if not spans:
            if _is_explicit_travel_line(line):
                return None
            if _has_action_or_transition(line, []):
                non_place_quests.append({"title": "", "objective": line})
            continue
        if not _has_action_or_transition(line, mentioned):
            return None
        if len(spans) == 1:
            dest = spans[0][2]
        elif len(spans) == 2:
            norm_line = _norm_key(line)
            between = norm_line[spans[0][1] : spans[1][0]]
            after = norm_line[spans[1][1] :]
            picked = zone_router._pick_primary_quest_zone(line, mentioned)
            if (
                _ENTRANCE_BETWEEN_RE.match(between)
                and "입구" in after
                and picked == [spans[0][2]]
                and spans[1][2] in graph.get(spans[0][2], ())
            ):
                dest = spans[0][2]
            else:
                return None
        else:
            return None
        matched_destinations.add(dest)
        route_quests.append({"title": "", "objective": line})

    if len(matched_destinations) != 1:
        return None
    quest_target = next(iter(matched_destinations))
    if quest_target == cur_zone:
        return None

    next_hop = _unique_next_hop(cur_zone, quest_target, graph, zones)
    if not next_hop:
        return None

    advice = zone_router.analyze_zone_route(
        cur_zone,
        route_quests + non_place_quests,
        list(zones),
    )
    if (
        advice.status not in ("town", "transit", "wrong_zone")
        or advice.next_exit_zone != next_hop
        or len(advice.shortest_path) < 2
        or advice.shortest_path[0] != cur_zone
        or advice.shortest_path[1] != next_hop
        or advice.shortest_path[-1] != quest_target
    ):
        return None

    return _validate_goal_payload(
        {
            "version": SCHEMA_VERSION,
            "zone": cur_zone,
            "target": next_hop,
            "quest_target": quest_target,
            "observed_at": obs_ts,
        }
    )


def publish_goal(
    root: Path | str,
    goal: Optional[Mapping[str, Any]],
) -> Optional[Dict[str, Any]]:
    payload = _validate_goal_payload(goal) if goal is not None else None
    base = _safe_root_dir(root, create=payload is not None)
    if base is None:
        return None
    target_path = base / TOWN_GOAL_FILENAME
    if payload is None:
        if base.exists():
            _unlink_regular_file(target_path)
        return None

    try:
        st = os.lstat(target_path)
    except FileNotFoundError:
        st = None
    except OSError:
        return None
    if st is not None and (_is_reparse_or_link(st) or not stat.S_ISREG(st.st_mode)):
        return None

    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")
    if len(raw) > MAX_GOAL_FILE_BYTES:
        _unlink_regular_file(target_path)
        return None

    tmp_name: Optional[str] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=base,
            prefix=".town_goal.",
            suffix=".tmp",
            delete=False,
        ) as tmp:
            tmp_name = tmp.name
            tmp.write(raw)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_name, target_path)
        tmp_name = None
    except OSError:
        return None
    finally:
        if tmp_name is not None:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass

    verify_st = _safe_regular_file(target_path)
    if verify_st is None or verify_st.st_size <= 0 or verify_st.st_size > MAX_GOAL_FILE_BYTES:
        _unlink_regular_file(target_path)
        return None
    try:
        loaded = json.loads(target_path.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        _unlink_regular_file(target_path)
        return None
    verified = _validate_goal_payload(loaded)
    if verified != payload:
        _unlink_regular_file(target_path)
        return None
    return verified


def read_goal(
    root: Path | str,
    *,
    log_zone: str,
    now: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    now_ts = _resolve_now(now)
    if now_ts is None:
        return None
    base = _safe_root_dir(root, create=False)
    if base is None:
        return None
    target_path = base / TOWN_GOAL_FILENAME
    st = _safe_regular_file(target_path)
    if st is None:
        return None
    if st.st_size <= 0 or st.st_size > MAX_GOAL_FILE_BYTES:
        _unlink_regular_file(target_path)
        return None
    try:
        loaded = json.loads(target_path.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        _unlink_regular_file(target_path)
        return None
    payload = _validate_goal_payload(loaded)
    if payload is None:
        _unlink_regular_file(target_path)
        return None
    if not _is_fresh(payload["observed_at"], now_ts):
        _unlink_regular_file(target_path)
        return None
    if type(log_zone) is not str or not log_zone.strip():
        return None
    if _norm_key(log_zone) != _norm_key(payload["zone"]):
        _unlink_regular_file(target_path)
        return None
    return dict(payload)


def _extract_trusted_log_body(line: str) -> Optional[str]:
    if not line or "]" not in line:
        return None
    if "님이 " in line or "has joined the area" in line.lower():
        return None
    header_m = _CLIENT_HEADER_RE.search(line)
    if header_m is not None:
        body = header_m.group(1).lstrip()
    else:
        body = line.lstrip()
    if not body:
        return None
    if body.startswith("[SCENE]") or body.startswith("[LOADING SCREEN]"):
        return body
    if body.startswith(":"):
        after_colon = body[1:].lstrip()
        if after_colon and not after_colon.startswith(_CHAT_PREFIXES):
            return body
    return None


def latest_zone(
    log_path: Path | str,
    zones: Sequence[Mapping[str, Any]],
) -> Optional[str]:
    index = _build_strict_zone_index(zones)
    if index is None:
        return None
    name_to_canonicals, _, _ = index
    path = _coerce_local_path(log_path)
    if path is None:
        return None
    st = _safe_regular_file(path)
    if st is None or st.st_size <= 0:
        return None
    try:
        with path.open("rb") as fp:
            fst = os.fstat(fp.fileno())
            if not stat.S_ISREG(fst.st_mode):
                return None
            end_pos = fp.seek(0, os.SEEK_END)
            if end_pos <= 0:
                return None
            start = max(0, end_pos - MAX_LOG_TAIL_BYTES)
            fp.seek(start)
            chunk = fp.read(MAX_LOG_TAIL_BYTES)
    except OSError:
        return None
    if start > 0:
        newline_idx = chunk.find(b"\n")
        if newline_idx < 0:
            return None
        chunk = chunk[newline_idx + 1 :]
    text = chunk.decode("utf-8", errors="replace")
    for raw_line in reversed(text.splitlines()):
        line = raw_line.strip()
        body = _extract_trusted_log_body(line)
        if body is None:
            continue
        if _SESSION_END_RE.search(body):
            return None
        ev = _LOG_PARSER.parse_line("] " + body)
        if ev is None or ev.kind != "zone":
            continue
        raw_zone = str(ev.value or "").strip()
        if not raw_zone or _NON_ZONE_SCENE_RE.match(raw_zone):
            continue
        return _resolve_strict_zone(raw_zone, name_to_canonicals)
    return None


_HUB_ZONE_RE = re.compile(
    r"(?:은신처|마을|야영지|hideout|town|encampment|camp|refuge|ziggurat)",
    re.IGNORECASE,
)


def _is_hub_zone_name(name: str, zones: Optional[Sequence[Mapping[str, Any]]] = None) -> bool:
    if not isinstance(name, str) or not name.strip():
        return True
    cleaned = name.strip()
    if _HUB_ZONE_RE.search(cleaned):
        return True
    if isinstance(zones, (list, tuple)):
        norm = _norm_key(cleaned)
        for entry in zones:
            if not isinstance(entry, Mapping):
                continue
            names = [entry.get("name_ko"), entry.get("name_en")]
            aliases = entry.get("aliases_ko")
            if isinstance(aliases, (list, tuple)):
                names.extend(aliases)
            if any(isinstance(n, str) and _norm_key(n) == norm for n in names):
                if entry.get("is_town") is True or entry.get("kind") in ("town", "hideout"):
                    return True
    return False


def _read_log_zones_reversed(log_path: Path | str, *, max_bytes: int = MAX_LOG_TAIL_BYTES) -> List[str]:
    path = _coerce_local_path(log_path)
    if path is None:
        return []
    st = _safe_regular_file(path)
    if st is None or st.st_size <= 0:
        return []
    read_bytes = max(MAX_LOG_TAIL_BYTES, int(max_bytes))
    try:
        with path.open("rb") as fp:
            fst = os.fstat(fp.fileno())
            if not stat.S_ISREG(fst.st_mode):
                return []
            end_pos = fp.seek(0, os.SEEK_END)
            if end_pos <= 0:
                return []
            start = max(0, end_pos - read_bytes)
            fp.seek(start)
            chunk = fp.read(read_bytes)
    except OSError:
        return []
    if start > 0:
        newline_idx = chunk.find(b"\n")
        if newline_idx < 0:
            return []
        chunk = chunk[newline_idx + 1 :]
    text = chunk.decode("utf-8", errors="replace")
    found: List[str] = []
    for raw_line in reversed(text.splitlines()):
        line = raw_line.strip()
        body = _extract_trusted_log_body(line)
        if body is None:
            continue
        if _SESSION_END_RE.search(body):
            break
        ev = _LOG_PARSER.parse_line("] " + body)
        if ev is None or ev.kind != "zone":
            continue
        raw_zone = str(ev.value or "").strip()
        if not raw_zone or _NON_ZONE_SCENE_RE.match(raw_zone):
            continue
        found.append(raw_zone)
    return found


def latest_field_zone(
    log_path: Path | str,
    *,
    current_zone: Optional[str] = None,
    zones: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Optional[str]:
    """Return the most recently visited non-town/non-hideout hunting field zone from client log."""
    cur_norm = _norm_key(current_zone) if isinstance(current_zone, str) and current_zone.strip() else ""
    for tail_size in (MAX_LOG_TAIL_BYTES, MAX_LOG_TAIL_BYTES * 8):
        for raw_zone in _read_log_zones_reversed(log_path, max_bytes=tail_size):
            cleaned = _valid_place_field(raw_zone)
            if not cleaned or _NON_ZONE_SCENE_RE.match(cleaned):
                continue
            if cur_norm and _norm_key(cleaned) == cur_norm:
                continue
            if _is_hub_zone_name(cleaned, zones=zones):
                continue
            return cleaned
    return None


def ensure_auto_town_goal(
    root: Path | str,
    *,
    current_zone: Optional[str] = None,
    log_path: Optional[Path | str] = None,
    quests: Optional[Sequence[Any]] = None,
    zones: Optional[Sequence[Mapping[str, Any]]] = None,
    now: Optional[float] = None,
    refresh_after_sec: Optional[float] = 15.0,
) -> Optional[Dict[str, Any]]:
    """Ensure an active town/hideout travel goal exists; auto-clear once in a field zone.

    Priority:
      1) Keep existing valid fresh town_goal.json for current_zone.
      2) Resolve from active quests + zones graph when available.
      3) Fallback to most recent non-hub hunting field zone in KakaoClient.txt.
    """
    now_ts = _resolve_now(now)
    if now_ts is None:
        return None
    cur = _valid_place_field(current_zone) if isinstance(current_zone, str) else None
    if not cur and log_path is not None:
        recent = _read_log_zones_reversed(log_path)
        if recent:
            cur = _valid_place_field(recent[0])
    if not cur:
        return None

    # Arrived at a non-hub hunting field -> clear any leftover town_goal.json
    if not _is_hub_zone_name(cur, zones=zones):
        publish_goal(root, None)
        return None

    existing = read_goal(root, log_zone=cur, now=now_ts)
    if existing is not None:
        if (
            refresh_after_sec is not None
            and isinstance(refresh_after_sec, (int, float))
            and not isinstance(refresh_after_sec, bool)
            and math.isfinite(float(refresh_after_sec))
            and float(refresh_after_sec) >= 0.0
            and float(refresh_after_sec) <= (now_ts - float(existing["observed_at"])) < 30.0
        ):
            refreshed = publish_goal(root, {**existing, "observed_at": now_ts})
            if refreshed is not None:
                return refreshed
        return existing

    # Priority 1: active quest objective
    if quests and zones:
        resolved = resolve_goal(
            cur,
            quests,
            zones,
            log_zone=cur,
            observed_at=now_ts,
            now=now_ts,
        )
        if resolved is not None:
            return publish_goal(root, resolved)

    # Priority 2: most recent non-hub hunting field from KakaoClient.txt
    if log_path is not None:
        field_zone = latest_field_zone(log_path, current_zone=cur, zones=zones)
        if field_zone and _norm_key(field_zone) != _norm_key(cur):
            return publish_goal(
                root,
                {
                    "version": SCHEMA_VERSION,
                    "zone": cur,
                    "target": field_zone,
                    "quest_target": field_zone,
                    "observed_at": now_ts,
                },
            )
    return None
