from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from functools import lru_cache
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat
import time
from typing import Any, Callable

import numpy as np


_FRAME_WIDTH = 960
_FRAME_HEIGHT = 576
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_LOG_LINE_TS_RE = re.compile(r"^(?P<ts>\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2})\s+")
_ZONE_ENTRY_PATTERNS = (
    re.compile(r"\]\s*:\s*(.+?)(?:에|으로)\s*(?:진입했습니다|입장했습니다|들어왔습니다)\.?\s*$"),
    re.compile(r"\]\s*:\s*You have entered\s+(.+?)\.?\s*$", re.IGNORECASE),
    re.compile(r"\]\s*\[SCENE\]\s+Set\s+Source\s+\[(.+?)\]\s*$", re.IGNORECASE),
    re.compile(r"\]\s*\[LOADING SCREEN\]\s+\((.+?)\)\s+Duration\b", re.IGNORECASE),
)
_CHAT_ZONE_PREFIXES = ("#", "$", "@", "%", "&", "<")
_SESSION_BOUNDARY_RE = re.compile(
    r"(?:LoginState|SelectCharacterState|CreateCharacterState|WaitingForLogin|Disconnected|Logout|ExitState|Client\.exe)",
    re.IGNORECASE,
)
_NON_ZONE_SCENE_RE = re.compile(
    r"^(?:\([^)]*\)|\d+장|act\s*\d+|엔드게임|endgame|world|credits|loading|login|select|character\s*select|title|none|unknown|캐릭터\s*선택|로그인|로딩)$",
    re.IGNORECASE,
)
_AMBIGUOUS_TARGET_RE = re.compile(r"[/,|;]|\s+(?:또는|or)\s+", re.IGNORECASE)
_WASD_ACTIONS = frozenset({"move_up", "move_down", "move_left", "move_right"})
_PROHIBITED_PANEL_NAMES = frozenset(
    {
        "inventory",
        "equipment",
        "vendor",
        "shop",
        "merchant",
        "stash",
        "guild_stash",
        "trade",
        "logout",
        "settings",
        "options",
        "skills",
        "passive",
        "passive_refund",
        "gem_cutting",
        "gem_cutting_skill",
        "gem_cutting_support",
        "gem_cutting_spirit",
        "world",
        "social",
        "challenges",
        "checkpoint",
        "pause",
        "chat",
        "dialog",
        "death",
    }
)
_CHECKPOINT_OCR_TOKENS = frozenset({"체크포인트", "checkpoint"})
_PROHIBITED_OCR_TOKENS = frozenset(
    {
        "인벤토리",
        "소지품",
        "장비",
        "보관함",
        "길드보관함",
        "상점",
        "상인",
        "거래",
        "로그아웃",
        "설정",
        "옵션",
        "캐릭터선택",
        "게임종료",
        "inventory",
        "equipment",
        "vendor",
        "stash",
        "trade",
        "logout",
        "options",
        "settings",
    }
)
_NON_WAYPOINT_CLOSE_POINTS = ((938, 51), (327, 51), (475, 120))
_WAYPOINT_CLOSE_POINT = (612, 32)
_WAYPOINT_CLOSE_POINTS = ((612, 32), (600, 15), (750, 25))
_MAX_EVAL_BYTES = 4 * 1024 * 1024
_MAX_MODEL_BYTES = 64 * 1024 * 1024
_ALLOWED_TOWN_KINDS = frozenset({"town_move", "waypoint_open", "waypoint_select"})
_LOCAL_FALLBACK_HEX64 = "a" * 64
_VALID_EVAL_STATUSES = frozenset({"evaluated", "passed", "ok", "success", "ready"})
_EXTRA_KNOWN_ZONES: dict[str, tuple[str, ...]] = {
    "데샤르": (),
    "통곡의 길": (),
    "데샤르의 첨탑": (),
    "들끓는 불모지": (),
    "아자크 습지대": (),
    "물에 잠긴 도시": ("침수된 도시",),
    "오물의 정점": (),
    "녹아내린 금고": (),
    "마틀란 수로": (),
    "키메랄 습지대": ("키메라 습지대",),
    # 4~6장 및 후반 사냥터
    "타락한 광야": ("타락한광야",),
    "타바카이의 꿈": ("타바카이의꿈",),
    "도리아니의 꿈": ("도리아니의꿈",),
    "아살라의 꿈": ("아살라의꿈",),
    "오리아나의 꿈": ("오리아나의꿈",),
    "짐승의 영역": (),
    "악몽의 연결부": (),
    "킹스마치의 폐허": (),
    "항만": (),
    "개울": (),
    "유황 동굴": (),
    "혈족의 섬": (),
    "화산 땅굴": (),
    "와카파누 섬": (),
    "노래하는 암굴": (),
    "히네코라의 눈": (),
    "죽음의 전당": (),
    "선조들의 심판": (),
    "아라스타스": (),
    "닻의 만": (),
    "여정의 끝": (),
    "버려진 감옥": (),
    "독방 감금실": (),
    "때까치 섬": (),
    "발굴터": (),
    "응가카누": (),
    "심연 지하": (),
    "부족의 심장부": (),
    "테오폴리스의 빈민가": (),
    "수로": (),
    "후원자들의 대광장": (),
    "대 투기장": (),
    "영원한 판테온": (),
    "거룩한 무덤": (),
    "세실리아의 정원": (),
    "몰락한 영지": (),
    "쾌락의 굴": (),
    "고위 템플러의 영지": (),
    "둥근 지하실": (),
    "아홉의 요람": (),
    "행진의 전당": (),
    "고귀한 테라스": (),
    "구원자의 광장": (),
    "남은 모든 것": (),
    # 마을 및 은신처
    "성소 은신처": ("성소은신처",),
    "운하 은신처": (),
    "석회암 은신처": (),
    "벌채된 은신처": (),
    "해안선 은신처": (),
    "희생의 정점 은신처": (),
    "거신의 정점 은신처": (),
    "신성의 정점 은신처": (),
    "드레드노트 은신처": (),
    "피 강탈자 저택 은신처": (),
    "킹스마치": (),
    "오리아스 항구": (),
    "은신처": (),
    "지구라트 피난처": (),
}

_EXTRA_TOWN_ZONES: frozenset[str] = frozenset(
    {
        "성소 은신처",
        "운하 은신처",
        "석회암 은신처",
        "벌채된 은신처",
        "해안선 은신처",
        "희생의 정점 은신처",
        "거신의 정점 은신처",
        "신성의 정점 은신처",
        "드레드노트 은신처",
        "피 강탈자 저택 은신처",
        "킹스마치",
        "오리아스 항구",
        "은신처",
        "지구라트 피난처",
    }
)


class TownState(StrEnum):
    IDLE = "idle"
    TOWN_MOVE = "town_move"
    WAYPOINT_OPEN = "waypoint_open"
    AWAITING_WAYPOINT_MAP = "awaiting_waypoint_map"
    WAYPOINT_SELECT = "waypoint_select"
    AWAITING_TRANSITION = "awaiting_transition"
    TRANSITION_CONFIRMED = "transition_confirmed"
    HOLD_TIMEOUT = "hold_timeout"
    HOLD_UNEXPECTED_ZONE = "hold_unexpected_zone"
    STOPPED = "stopped"


@dataclass(frozen=True)
class TownControlConfig:
    min_confidence: float = 0.75
    max_goal_age_sec: float = 30.0
    max_log_zone_age_sec: float = 900.0
    max_frame_age_sec: float = 0.6
    max_pair_gap_sec: float = 1.5
    max_reval_age_sec: float = 0.5
    max_future_skew_sec: float = 5.0
    click_lockout_sec: float = 2.0
    select_lockout_sec: float = 8.0
    waypoint_open_timeout_sec: float = 5.0
    waypoint_select_timeout_sec: float = 10.0
    transition_timeout_sec: float = 15.0
    town_move_timeout_sec: float = 25.0
    max_move_steps: int = 40
    max_waypoint_open_attempts: int = 2
    max_waypoint_select_attempts: int = 1
    waypoint_match_radius_px: float = 36.0
    pair_cursor_tolerance_px: float = 16.0
    log_tail_bytes: int = 262_144


@dataclass(frozen=True)
class LogZoneObservation:
    zone: str
    observed_at: float
    offset: int


@dataclass(frozen=True)
class ArtifactVerification:
    ok: bool
    artifact_dir: Path | None
    model_path: Path | None
    model_sha256: str
    exam_id: str
    reason: str
    diagnostic: str


@dataclass(frozen=True)
class TownDecision:
    allow: bool
    state: TownState
    kind: str = "hold"
    actions: tuple[str, ...] = ()
    cursor: tuple[float, float] | None = None
    target_px: tuple[int, int] | None = None
    verified_px: tuple[int, int] | None = None
    confidence: float = 0.0
    current_zone: str = ""
    target_zone: str = ""
    quest_target: str = ""
    reason: str = ""
    diagnostic: str = ""
    primed: bool = False
    completed: bool = False
    decision_id: str = ""
    frame_id: int | None = None
    issued_at: float | None = None
    model_sha256: str = ""
    exam_id: str = ""


@dataclass(frozen=True)
class _PairCandidate:
    kind: str
    current_zone: str
    target_zone: str
    actions: tuple[str, ...]
    cursor: tuple[float, float] | None
    target_px: tuple[int, int] | None
    verified_px: tuple[int, int] | None
    frame_id: int
    captured_at: float
    digest: bytes


@dataclass
class _PendingDecision:
    decision: TownDecision
    captured_at: float
    log_offset: int
    log_observed_at: float
    root: Path | None = None
    log_path: Path | None = None
    validated: bool = False


def _normalize_ko(text: Any) -> str:
    return re.sub(r"[^가-힣A-Za-z0-9]", "", str(text or "")).lower()


def _is_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _is_reparse_or_link(path: Path) -> bool:
    try:
        info = path.lstat()
    except OSError:
        return True
    return bool(stat.S_ISLNK(info.st_mode) or (getattr(info, "st_file_attributes", 0) & 1024))


def _safe_trusted_dir(path: Path) -> Path | None:
    try:
        if not os.path.lexists(path) or _is_reparse_or_link(path):
            return None
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode):
            return None
        resolved = path.resolve(strict=True)
        if resolved != Path(os.path.abspath(path)):
            return None
        return resolved
    except OSError:
        return None


def _safe_trusted_file(path: Path, max_bytes: int) -> Path | None:
    try:
        if not os.path.lexists(path) or _is_reparse_or_link(path):
            return None
        info = path.lstat()
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_size <= 0
            or info.st_size > max_bytes
        ):
            return None
        resolved = path.resolve(strict=True)
        if resolved != Path(os.path.abspath(path)):
            return None
        return resolved
    except OSError:
        return None


def _safe_log_file(path: Path) -> Path | None:
    try:
        if not os.path.lexists(path) or _is_reparse_or_link(path):
            return None
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
            return None
        return path.resolve(strict=True)
    except OSError:
        return None


def default_town_artifact_dir() -> Path | None:
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if not local_app:
        return None
    try:
        cur = Path(local_app).resolve(strict=True)
    except OSError:
        return None
    for part in ("Poe2GuideExperiments", "ui-navigation", "town"):
        cur = _safe_trusted_dir(cur / part)
        if cur is None:
            return None
    return cur


@lru_cache(maxsize=1)
def _load_zone_tables() -> tuple[dict[str, str], frozenset[str]]:
    alias_to_canon: dict[str, str] = {}
    town_zones: set[str] = set()
    acts_path = Path(__file__).resolve().parent.parent / "data" / "acts_zones.json"
    if acts_path.is_file():
        try:
            raw = json.loads(acts_path.read_text(encoding="utf-8-sig"))
            for entry in raw.get("zones") or ():
                if not isinstance(entry, dict):
                    continue
                name_ko = str(entry.get("name_ko") or "").strip()
                if not name_ko:
                    continue
                alias_to_canon[_normalize_ko(name_ko)] = name_ko
                name_en = str(entry.get("name_en") or "").strip()
                if name_en:
                    alias_to_canon[_normalize_ko(name_en)] = name_ko
                for alias in entry.get("aliases_ko") or ():
                    alias_s = str(alias or "").strip()
                    if alias_s:
                        alias_to_canon[_normalize_ko(alias_s)] = name_ko
                if entry.get("is_town") is True:
                    town_zones.add(name_ko)
        except Exception:
            pass
    for canon, aliases in _EXTRA_KNOWN_ZONES.items():
        alias_to_canon.setdefault(_normalize_ko(canon), canon)
        for alias in aliases:
            alias_to_canon.setdefault(_normalize_ko(alias), canon)
    town_zones.update(_EXTRA_TOWN_ZONES)
    alias_to_canon.setdefault(_normalize_ko("아르두라 카라반"), "아르듀라 카라반")
    alias_to_canon.setdefault(_normalize_ko("정글 유적"), "밀림 유적")
    return alias_to_canon, frozenset(town_zones)


def canonical_zone_name(name: Any) -> str:
    if not isinstance(name, str):
        return ""
    cleaned = name.strip()
    if not cleaned:
        return ""
    alias_to_canon, _ = _load_zone_tables()
    return alias_to_canon.get(_normalize_ko(cleaned), "")


def is_verified_town(zone: Any) -> bool:
    canon = canonical_zone_name(zone)
    if not canon:
        return False
    _, town_zones = _load_zone_tables()
    return canon in town_zones


def _unique_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("Duplicate JSON key")
        out[k] = v
    return out


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"Invalid JSON constant: {token}")


def _extract_exam_id(ev: dict[str, Any]) -> str:
    found: list[str] = []
    containers: list[dict[str, Any]] = [ev]
    for key in ("heldout", "frozen_exam"):
        sub = ev.get(key)
        if isinstance(sub, dict):
            containers.append(sub)
    for container in containers:
        if "exam_id" not in container:
            continue
        candidate = container.get("exam_id")
        if not isinstance(candidate, str) or not _SHA256_RE.fullmatch(candidate):
            return ""
        found.append(candidate)
    if not found or len(set(found)) != 1:
        return ""
    return found[0]


def _is_exact_route_zone(value: Any) -> bool:
    return (
        type(value) is str
        and bool(value)
        and value == value.strip()
        and not any(ord(ch) < 32 or ord(ch) == 127 for ch in value)
        and not _AMBIGUOUS_TARGET_RE.search(value)
    )


def _parse_approved_routes(raw_routes: Any) -> list[tuple[str, str, str]] | None:
    if not isinstance(raw_routes, list) or not raw_routes:
        return None
    parsed: list[tuple[str, str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for entry in raw_routes:
        if not isinstance(entry, dict):
            return None
        kind = entry.get("kind")
        zone = entry.get("zone")
        target = entry.get("target")
        if (
            type(kind) is not str
            or kind not in _ALLOWED_TOWN_KINDS
            or not _is_exact_route_zone(zone)
            or not _is_exact_route_zone(target)
            or zone == target
        ):
            return None
        triple = (kind, zone, target)
        if triple in seen:
            return None
        seen.add(triple)
        parsed.append(triple)
    return parsed


def _parse_approved_kinds(raw_kinds: Any) -> list[str] | None:
    if not isinstance(raw_kinds, list) or not raw_kinds:
        return None
    seen: set[str] = set()
    parsed: list[str] = []
    for item in raw_kinds:
        if type(item) is not str or item not in _ALLOWED_TOWN_KINDS or item in seen:
            return None
        seen.add(item)
        parsed.append(item)
    return parsed


def _validate_eval_routes_and_metrics(ev: dict[str, Any], *, is_ready_schema: bool) -> bool:
    routes: list[tuple[str, str, str]] | None = None
    if is_ready_schema or "approved_routes" in ev:
        routes = _parse_approved_routes(ev.get("approved_routes"))
        if routes is None:
            return False

    approved_kinds: list[str] | None = None
    if "approved_kinds" in ev:
        approved_kinds = _parse_approved_kinds(ev.get("approved_kinds"))
        if approved_kinds is None:
            return False
        if routes is not None and any(kind not in approved_kinds for kind, _, _ in routes):
            return False

    required_kinds: set[str] = set()
    if approved_kinds is not None:
        required_kinds.update(approved_kinds)
    if routes is not None:
        required_kinds.update(kind for kind, _, _ in routes)

    if "metrics_by_kind" in ev:
        metrics_by_kind = ev.get("metrics_by_kind")
        if not isinstance(metrics_by_kind, dict):
            return False
        for kind in required_kinds:
            kind_metric = metrics_by_kind.get(kind)
            if not isinstance(kind_metric, dict) or kind_metric.get("approved") is not True:
                return False

    if "metrics_by_route" in ev:
        metrics_by_route = ev.get("metrics_by_route")
        if not isinstance(metrics_by_route, dict):
            return False
        if routes is not None:
            for kind, zone, target in routes:
                rkey = f"{zone}\u2192{target}"
                route_entry = metrics_by_route.get(rkey)
                if (
                    not isinstance(route_entry, dict)
                    or route_entry.get("zone") != zone
                    or route_entry.get("target") != target
                ):
                    return False
                by_kind = route_entry.get("by_kind")
                if not isinstance(by_kind, dict):
                    return False
                route_metric = by_kind.get(kind)
                if not isinstance(route_metric, dict) or route_metric.get("approved") is not True:
                    return False

    return True


def _validate_inference_artifact(
    inf_doc: Any,
    *,
    ev: dict[str, Any],
    exam_id: str,
) -> bool:
    if not isinstance(inf_doc, dict):
        return False
    if (
        type(inf_doc.get("version")) is not int
        or inf_doc["version"] != 1
        or inf_doc.get("status") != "ready"
        or inf_doc.get("allow_actions") is not True
        or inf_doc.get("exam_id") != exam_id
    ):
        return False
    inf_routes = _parse_approved_routes(inf_doc.get("approved_routes"))
    if inf_routes is None:
        return False
    if "approved_routes" in ev:
        ev_routes = _parse_approved_routes(ev.get("approved_routes"))
        if ev_routes is None or set(inf_routes) != set(ev_routes):
            return False
    if "approved_kinds" in inf_doc:
        inf_kinds = _parse_approved_kinds(inf_doc.get("approved_kinds"))
        if inf_kinds is None or any(kind not in inf_kinds for kind, _, _ in inf_routes):
            return False
    buckets = inf_doc.get("buckets")
    if not isinstance(buckets, dict) or not buckets:
        return False
    for kind, zone, target in inf_routes:
        bucket = buckets.get(f"{kind}|{zone}|{target}")
        if (
            not isinstance(bucket, dict)
            or bucket.get("approved") is not True
            or bucket.get("kind") != kind
            or bucket.get("zone") != zone
            or bucket.get("target") != target
        ):
            return False
    return True


def _heldout_sample_count(ev: dict[str, Any]) -> int:
    heldout = ev.get("heldout")
    if isinstance(heldout, dict):
        for key in ("n", "frames", "samples", "total", "frame_count", "sample_count"):
            val = heldout.get(key)
            if type(val) is int and val > 0:
                return val
        nested_total = 0
        for val in heldout.values():
            if isinstance(val, dict):
                sub_n = val.get("n")
                if type(sub_n) is int and sub_n > 0:
                    nested_total += sub_n
        if nested_total > 0:
            return nested_total
    for key in ("heldout_frames", "heldout_samples", "exam_frames"):
        val = ev.get(key)
        if type(val) is int and val > 0:
            return val
    return 0


def _independent_heldout_proven(ev: dict[str, Any]) -> bool:
    if not isinstance(ev, dict):
        return False
    status = ev.get("status")
    if not isinstance(status, str):
        return False
    status_norm = status.strip().lower()
    if status_norm not in _VALID_EVAL_STATUSES:
        return False
    is_ready_schema = status_norm == "ready"

    if "allow_actions" in ev:
        if ev["allow_actions"] is not True:
            return False
    elif is_ready_schema:
        return False

    if is_ready_schema and ev.get("passed") is not True:
        return False

    pass_flags: list[bool] = []
    for key in ("passed", "ok", "gate_passed", "eval_passed", "evaluation_passed"):
        if key in ev:
            if ev[key] is not True:
                return False
            pass_flags.append(True)
    heldout = ev.get("heldout")
    if is_ready_schema:
        if (
            not isinstance(heldout, dict)
            or heldout.get("independent") is not True
            or heldout.get("disjoint") is not True
            or heldout.get("passed") is not True
        ):
            return False
    if isinstance(heldout, dict):
        if "independent" in heldout and heldout["independent"] is not True:
            return False
        if "disjoint" in heldout and heldout["disjoint"] is not True:
            return False
        for key in ("passed", "ok", "gate_passed"):
            if key in heldout:
                if heldout[key] is not True:
                    return False
                pass_flags.append(True)
    if not pass_flags and status_norm != "passed":
        return False

    if not _extract_exam_id(ev):
        return False

    disjoint_proven = False
    splits = ev.get("splits")
    if isinstance(splits, dict):
        disjoint_keys = [k for k in splits if "disjoint" in k or k == "independent_heldout"]
        if disjoint_keys:
            if any(splits[k] is not True for k in disjoint_keys):
                return False
            disjoint_proven = True
        if "train_sessions" in splits or "exam_sessions" in splits:
            train_s = splits.get("train_sessions")
            exam_s = splits.get("exam_sessions")
            if (
                not isinstance(train_s, list)
                or not isinstance(exam_s, list)
                or not train_s
                or not exam_s
                or not all(type(s) is str and bool(s.strip()) and s == s.strip() for s in train_s)
                or not all(type(s) is str and bool(s.strip()) and s == s.strip() for s in exam_s)
                or not set(train_s).isdisjoint(exam_s)
            ):
                return False

    leakage = ev.get("leakage_check")
    if isinstance(leakage, dict):
        overlap = leakage.get("train_exam_overlap")
        used_heldout = leakage.get("used_fixed_heldouts_for_training")
        if overlap not in (None, 0) or used_heldout is True:
            return False
        if overlap == 0 and used_heldout is False:
            disjoint_proven = True

    if isinstance(heldout, dict) and heldout.get("independent") is True and heldout.get("disjoint") is True:
        disjoint_proven = True

    if not disjoint_proven:
        return False

    if _heldout_sample_count(ev) <= 0:
        return False

    return _validate_eval_routes_and_metrics(ev, is_ready_schema=is_ready_schema)


def verify_town_artifact(artifact_dir: Path | None) -> ArtifactVerification:
    if artifact_dir is None:
        return ArtifactVerification(
            ok=False,
            artifact_dir=None,
            model_path=None,
            model_sha256="",
            exam_id="",
            reason="artifact_dir_missing",
            diagnostic="마을 모델 아티팩트 경로를 찾을 수 없어 마을 이동 제어를 대기합니다.",
        )
    folder = _safe_trusted_dir(Path(artifact_dir))
    if folder is None:
        return ArtifactVerification(
            ok=False,
            artifact_dir=None,
            model_path=None,
            model_sha256="",
            exam_id="",
            reason="artifact_dir_invalid",
            diagnostic="마을 모델 아티팩트 디렉터리가 없거나 신뢰할 수 없는 경로입니다.",
        )
    eval_path = _safe_trusted_file(folder / "evaluation.json", _MAX_EVAL_BYTES)
    if eval_path is None:
        eval_path = _safe_trusted_file(folder / "summary.json", _MAX_EVAL_BYTES)
    if eval_path is None:
        return ArtifactVerification(
            ok=False,
            artifact_dir=folder,
            model_path=None,
            model_sha256="",
            exam_id="",
            reason="eval_missing",
            diagnostic="독립 평가 결과 파일(evaluation.json)이 없어 마을 모델을 사용할 수 없습니다.",
        )
    try:
        ev = json.loads(
            eval_path.read_bytes().decode("utf-8"),
            object_pairs_hook=_unique_json_pairs,
            parse_constant=_reject_json_constant,
        )
    except (OSError, ValueError, UnicodeDecodeError):
        return ArtifactVerification(
            ok=False,
            artifact_dir=folder,
            model_path=None,
            model_sha256="",
            exam_id="",
            reason="eval_corrupt",
            diagnostic="독립 평가 결과 파일을 정상적으로 읽을 수 없어 마을 제어를 중단합니다.",
        )
    if not _independent_heldout_proven(ev):
        return ArtifactVerification(
            ok=False,
            artifact_dir=folder,
            model_path=None,
            model_sha256="",
            exam_id="",
            reason="eval_unverified",
            diagnostic="독립 홀드아웃 평가 합격 및 데이터 분리 검증이 확인되지 않아 마을 모델을 차단했습니다.",
        )
    expected_sha = ev.get("model_sha256")
    if not isinstance(expected_sha, str) or not _SHA256_RE.fullmatch(expected_sha):
        return ArtifactVerification(
            ok=False,
            artifact_dir=folder,
            model_path=None,
            model_sha256="",
            exam_id="",
            reason="model_hash_missing",
            diagnostic="평가 결과에 유효한 모델 해시(model_sha256)가 없어 마을 모델을 차단했습니다.",
        )
    recorded_model = ev.get("model_path")
    if isinstance(recorded_model, str) and recorded_model.strip():
        raw_model = Path(recorded_model.strip())
        if not raw_model.is_absolute() and ".." in raw_model.parts:
            return ArtifactVerification(
                ok=False,
                artifact_dir=folder,
                model_path=None,
                model_sha256="",
                exam_id="",
                reason="model_path_outside_artifact",
                diagnostic="평가 결과의 모델 경로가 아티팩트 디렉터리 밖을 가리켜 차단했습니다.",
            )
        candidate_model = raw_model if raw_model.is_absolute() else (folder / raw_model)
    elif str(ev.get("status") or "").strip().lower() == "ready" or (
        os.path.lexists(folder / "inference.json") and not os.path.lexists(folder / "model.pt")
    ):
        candidate_model = folder / "inference.json"
    else:
        candidate_model = folder / "model.pt"
    model_path = _safe_trusted_file(candidate_model, _MAX_MODEL_BYTES)
    if model_path is None:
        return ArtifactVerification(
            ok=False,
            artifact_dir=folder,
            model_path=None,
            model_sha256="",
            exam_id="",
            reason="model_missing",
            diagnostic="검증된 마을 모델 파일이 존재하지 않습니다.",
        )
    try:
        model_path.relative_to(folder)
    except ValueError:
        return ArtifactVerification(
            ok=False,
            artifact_dir=folder,
            model_path=None,
            model_sha256="",
            exam_id="",
            reason="model_path_outside_artifact",
            diagnostic="평가 결과의 모델 경로가 아티팩트 디렉터리 밖을 가리켜 차단했습니다.",
        )
    try:
        model_bytes = model_path.read_bytes()
        actual_sha = hashlib.sha256(model_bytes).hexdigest()
    except OSError:
        return ArtifactVerification(
            ok=False,
            artifact_dir=folder,
            model_path=model_path,
            model_sha256="",
            exam_id="",
            reason="model_unreadable",
            diagnostic="마을 모델 파일을 읽을 수 없어 실행을 중단합니다.",
        )
    if not secrets.compare_digest(actual_sha, expected_sha):
        return ArtifactVerification(
            ok=False,
            artifact_dir=folder,
            model_path=model_path,
            model_sha256="",
            exam_id="",
            reason="model_hash_mismatch",
            diagnostic="평가 결과의 모델 해시와 실제 모델 파일이 일치하지 않아 마을 모델을 차단했습니다.",
        )
    exam_id = _extract_exam_id(ev)
    if model_path.suffix.lower() == ".json":
        try:
            inf_doc = json.loads(
                model_bytes.decode("utf-8"),
                object_pairs_hook=_unique_json_pairs,
                parse_constant=_reject_json_constant,
            )
        except (ValueError, UnicodeDecodeError):
            return ArtifactVerification(
                ok=False,
                artifact_dir=folder,
                model_path=model_path,
                model_sha256="",
                exam_id="",
                reason="eval_corrupt",
                diagnostic="마을 추론 아티팩트(inference.json)를 정상적으로 읽을 수 없어 실행을 중단합니다.",
            )
        if not _validate_inference_artifact(inf_doc, ev=ev, exam_id=exam_id):
            return ArtifactVerification(
                ok=False,
                artifact_dir=folder,
                model_path=model_path,
                model_sha256="",
                exam_id="",
                reason="eval_unverified",
                diagnostic="마을 추론 아티팩트(inference.json)의 허용 상태 또는 평가 ID 검증에 실패해 차단했습니다.",
            )
    town_exam_index = folder / "town_exam" / "index.json"
    if os.path.lexists(town_exam_index):
        safe_idx = _safe_trusted_file(town_exam_index, _MAX_EVAL_BYTES)
        if safe_idx is None:
            return ArtifactVerification(
                ok=False,
                artifact_dir=folder,
                model_path=model_path,
                model_sha256="",
                exam_id="",
                reason="eval_unverified",
                diagnostic="고정 시험 인덱스(town_exam/index.json) 경로를 신뢰할 수 없어 차단했습니다.",
            )
        try:
            idx_doc = json.loads(
                safe_idx.read_bytes().decode("utf-8"),
                object_pairs_hook=_unique_json_pairs,
                parse_constant=_reject_json_constant,
            )
        except (OSError, ValueError, UnicodeDecodeError):
            return ArtifactVerification(
                ok=False,
                artifact_dir=folder,
                model_path=model_path,
                model_sha256="",
                exam_id="",
                reason="eval_corrupt",
                diagnostic="고정 시험 인덱스(town_exam/index.json)를 정상적으로 읽을 수 없어 차단했습니다.",
            )
        if not isinstance(idx_doc, dict) or idx_doc.get("exam_id") != exam_id:
            return ArtifactVerification(
                ok=False,
                artifact_dir=folder,
                model_path=model_path,
                model_sha256="",
                exam_id="",
                reason="eval_unverified",
                diagnostic="고정 시험 인덱스의 평가 ID가 평가 결과와 일치하지 않아 마을 모델을 차단했습니다.",
            )
    return ArtifactVerification(
        ok=True,
        artifact_dir=folder,
        model_path=model_path,
        model_sha256=actual_sha,
        exam_id=exam_id,
        reason="",
        diagnostic="",
    )


def _parse_log_zone_line(line: str) -> tuple[str | None, float | None, bool]:
    text = line.strip()
    if not text or "]" not in text:
        return None, None, False
    if ("[SCENE]" in text or "[LOADING SCREEN]" in text) and _SESSION_BOUNDARY_RE.search(text):
        return None, None, True
    if "님이 " in text or "has joined the area" in text.lower():
        return None, None, False
    ts_match = _LOG_LINE_TS_RE.match(text)
    if ts_match is None:
        return None, None, False
    for pattern in _ZONE_ENTRY_PATTERNS:
        m = pattern.search(text)
        if m is None:
            continue
        zone = m.group(1).strip().rstrip(".")
        if not zone or zone.startswith(_CHAT_ZONE_PREFIXES) or ":" in zone or _NON_ZONE_SCENE_RE.match(zone):
            return None, None, False
        try:
            observed_at = datetime.strptime(ts_match.group("ts"), "%Y/%m/%d %H:%M:%S").timestamp()
        except ValueError:
            return None, None, False
        return zone, observed_at, False
    return None, None, False


def read_recent_zone_from_log(
    log_path: Path | None,
    *,
    now: float,
    max_age_sec: float = 900.0,
    max_future_skew_sec: float = 60.0,
    tail_bytes: int = 262_144,
) -> tuple[LogZoneObservation | None, str, str]:
    if not _is_finite_number(now) or float(now) <= 0.0:
        return None, "invalid_clock", "현재 시각 값이 유효하지 않아 구역 로그를 검증할 수 없습니다."
    if log_path is None:
        return None, "zone_log_missing", "KakaoClient 로그 경로가 없어 현재 구역을 확인할 수 없습니다."
    safe_path = _safe_log_file(Path(log_path))
    if safe_path is None:
        return None, "zone_log_missing", "KakaoClient 로그 파일이 없거나 읽을 수 없는 경로입니다."
    try:
        with safe_path.open("rb") as fp:
            file_size = fp.seek(0, os.SEEK_END)
            read_start = max(0, file_size - max(1024, int(tail_bytes)))
            fp.seek(read_start)
            raw = fp.read(file_size - read_start)
    except OSError:
        return None, "zone_log_unreadable", "KakaoClient 로그 파일을 읽는 중 오류가 발생했습니다."

    parts = raw.splitlines(keepends=True)
    offsets: list[int] = []
    cursor = read_start
    for chunk in parts:
        offsets.append(cursor)
        cursor += len(chunk)

    for idx in range(len(parts) - 1, -1, -1):
        line_text = parts[idx].decode("utf-8", errors="replace")
        zone, observed_at, is_boundary = _parse_log_zone_line(line_text)
        if is_boundary:
            return None, "zone_log_missing", "최근 접속·캐릭터 선택 이후 구역 진입 로그가 확인되지 않았습니다."
        if zone is None or observed_at is None:
            continue
        if observed_at > float(now) + float(max_future_skew_sec):
            return None, "zone_log_future", "구역 진입 로그 시각이 현재 시각보다 앞서 있어 신뢰할 수 없습니다."
        if float(now) - observed_at > float(max_age_sec):
            return None, "zone_log_stale", "최근 구역 진입 로그가 너무 오래되어 현재 위치를 확정할 수 없습니다."
        canon = canonical_zone_name(zone) or zone
        return LogZoneObservation(zone=canon, observed_at=observed_at, offset=offsets[idx]), "", ""
    return None, "zone_log_missing", "최근 KakaoClient 로그에서 구역 진입 기록을 찾을 수 없습니다."


def _valid_frame(frame_bgr: Any) -> bool:
    if (
        not isinstance(frame_bgr, np.ndarray)
        or frame_bgr.shape != (_FRAME_HEIGHT, _FRAME_WIDTH, 3)
        or frame_bgr.dtype != np.uint8
    ):
        return False
    sample = frame_bgr[::8, ::8]
    if float(sample.mean()) < 4.0 or float(sample.std()) < 3.0:
        return False
    return True


def _frame_digest(frame_bgr: np.ndarray) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    h.update(np.ascontiguousarray(frame_bgr).tobytes())
    return h.digest()


def _normalize_wasd_actions(raw_actions: Any) -> tuple[str, ...] | None:
    if not isinstance(raw_actions, list) or not raw_actions or any(type(a) is not str for a in raw_actions):
        return None
    unique = set(raw_actions)
    if len(unique) != len(raw_actions):
        return None
    if not unique <= _WASD_ACTIONS:
        return None
    if {"move_up", "move_down"} <= unique or {"move_left", "move_right"} <= unique:
        return None
    return tuple(sorted(unique))


def _normalize_cursor(raw_cursor: Any) -> tuple[float, float] | None:
    if not isinstance(raw_cursor, (list, tuple)) or len(raw_cursor) != 2:
        return None
    u, v = raw_cursor
    if not (_is_finite_number(u) and _is_finite_number(v)):
        return None
    uf, vf = float(u), float(v)
    if not (0.0 <= uf <= 1.0 and 0.0 <= vf <= 1.0):
        return None
    return (uf, vf)


def _cursor_to_px(cursor: tuple[float, float]) -> tuple[int, int]:
    return (
        max(0, min(_FRAME_WIDTH - 1, int(round(cursor[0] * _FRAME_WIDTH)))),
        max(0, min(_FRAME_HEIGHT - 1, int(round(cursor[1] * _FRAME_HEIGHT)))),
    )


def _lazy_read_goal(root: Path | None, *, log_zone: str, now: float) -> tuple[Any, str, str]:
    try:
        mod = importlib.import_module("play_runtime.vision_town_goal")
        fn = getattr(mod, "read_goal", None)
        if not callable(fn):
            return None, "goal_module_unavailable", "마을 목표 모듈(vision_town_goal.read_goal)을 불러올 수 없습니다."
    except Exception:
        return None, "goal_module_unavailable", "마을 목표 모듈(vision_town_goal)을 불러올 수 없어 대기합니다."
    try:
        return fn(root, log_zone=log_zone, now=now), "", ""
    except Exception:
        return None, "goal_read_failed", "마을 목표를 읽는 중 오류가 발생해 대기합니다."


def _lazy_infer(
    artifact_dir: Path,
    frame_bgr: np.ndarray,
    current_zone: str,
    target_zone: str,
    *,
    kind: str,
) -> tuple[Any, str, str]:
    try:
        mod = importlib.import_module("play_runtime.vision_town_exam")
        fn = getattr(mod, "infer", None)
        if not callable(fn):
            return None, "infer_module_unavailable", "마을 추론 모듈(vision_town_exam.infer)을 불러올 수 없습니다."
    except Exception:
        return None, "infer_module_unavailable", "마을 추론 모듈(vision_town_exam)을 불러올 수 없어 대기합니다."
    try:
        return fn(artifact_dir, frame_bgr, current_zone, target_zone, kind=kind), "", ""
    except Exception:
        return None, "infer_failed", "마을 모델 추론 중 오류가 발생해 대기합니다."


def _default_waypoint_name(frame_bgr: np.ndarray) -> tuple[int, int] | None:
    mod = importlib.import_module("play_runtime.farm_travel")
    return mod.waypoint_name(frame_bgr)


def _default_waypoint_map(frame_bgr: np.ndarray) -> bool:
    mod = importlib.import_module("play_runtime.panels")
    return bool(mod.waypoint_map(frame_bgr))


def _default_checkpoint_map(frame_bgr: np.ndarray) -> bool:
    mod = importlib.import_module("play_runtime.panels")
    return bool(mod.checkpoint_map(frame_bgr))


def _default_detect_headers(frame_bgr: np.ndarray) -> Any:
    mod = importlib.import_module("ui_header_detector")
    return mod.detect_ui_headers(frame_bgr)


def _default_ocr_reader(patch_bgr: np.ndarray) -> list[dict[str, Any]]:
    mod = importlib.import_module("play_runtime.panels")
    return list(mod.passive_text(patch_bgr) or ())


def _default_prohibited_ui(frame_bgr: np.ndarray) -> tuple[str, ...]:
    detected: list[str] = []
    try:
        panels_mod = importlib.import_module("play_runtime.panels")
        for cx, cy in _NON_WAYPOINT_CLOSE_POINTS:
            if panels_mod.close_point(frame_bgr, cx, cy):
                detected.append("panel_close")
                break
    except Exception:
        detected.append("panel_check_error")
    try:
        demo_mod = importlib.import_module("play_runtime.demo_recording")
        if demo_mod._chat(frame_bgr):
            detected.append("chat")
        if demo_mod._pause_menu(frame_bgr):
            detected.append("settings")
    except Exception:
        detected.append("menu_check_error")
    try:
        inv_mod = importlib.import_module("play_runtime.inventory")
        if inv_mod._dialog_exit_point(frame_bgr) is not None:
            detected.append("vendor")
    except Exception:
        detected.append("dialog_check_error")
    try:
        cp_mod = importlib.import_module("play_runtime.poe2_checkpoint")
        if cp_mod._button_point(frame_bgr) is not None:
            detected.append("checkpoint")
    except Exception:
        detected.append("checkpoint_check_error")
    return tuple(detected)


def _parse_ocr_rows(raw_rows: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_rows, (list, tuple)):
        return []
    parsed: list[dict[str, Any]] = []
    for row in raw_rows:
        if not isinstance(row, dict):
            continue
        text = row.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        x = row.get("x", 0)
        y = row.get("y", 0)
        w = row.get("w", 0)
        h = row.get("h", 0)
        if not all(_is_finite_number(v) for v in (x, y, w, h)):
            continue
        parsed.append(
            {
                "text": text.strip(),
                "x": float(x),
                "y": float(y),
                "w": max(0.0, float(w)),
                "h": max(0.0, float(h)),
            }
        )
    return parsed


def find_waypoint_blue_nodes(frame_bgr: np.ndarray) -> list[tuple[int, int]]:
    """Detect blue waypoint orbs inside the waypoint map area, excluding close buttons and top tabs."""
    if not isinstance(frame_bgr, np.ndarray) or frame_bgr.shape != (_FRAME_HEIGHT, _FRAME_WIDTH, 3):
        return []
    import cv2
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (85, 65, 142), (132, 255, 255))
    num, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    nodes: list[tuple[int, int]] = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < 40:
            continue
        cx = int(round(float(centroids[i][0])))
        cy = int(round(float(centroids[i][1])))
        if not (45 < cx < 908 and 76 < cy < 469):
            continue
        if any(math.hypot(cx - clx, cy - cly) <= 28.0 for clx, cly in _WAYPOINT_CLOSE_POINTS):
            continue
        nodes.append((cx, cy))
    nodes.sort(key=lambda pt: (pt[1], pt[0]))
    return nodes


class TownDecisionGate:
    def __init__(
        self,
        *,
        root: Path | None = None,
        artifact_dir: Path | None = None,
        log_path: Path | None = None,
        config: TownControlConfig | None = None,
        infer_fn: Callable[..., Any] | None = None,
        read_goal_fn: Callable[..., Any] | None = None,
        log_zone_fn: Callable[[float], Any] | None = None,
        waypoint_name_fn: Callable[[np.ndarray], tuple[int, int] | None] | None = None,
        waypoint_map_fn: Callable[[np.ndarray], bool] | None = None,
        checkpoint_map_fn: Callable[[np.ndarray], bool] | None = None,
        detect_headers_fn: Callable[[np.ndarray], Any] | None = None,
        ocr_reader_fn: Callable[[np.ndarray], list[dict[str, Any]]] | None = None,
        prohibited_ui_fn: Callable[[np.ndarray], Any] | None = None,
        allow_local_waypoint_fallback: bool = False,
    ) -> None:
        self._root = Path(root) if root is not None else None
        self._artifact_dir = Path(artifact_dir) if artifact_dir is not None else None
        self._log_path = Path(log_path) if log_path is not None else None
        self._config = config if config is not None else TownControlConfig()
        self._infer_fn = infer_fn
        self._read_goal_fn = read_goal_fn
        self._log_zone_fn = log_zone_fn
        self._waypoint_name_fn = waypoint_name_fn or _default_waypoint_name
        self._waypoint_map_fn = waypoint_map_fn or _default_waypoint_map
        self._checkpoint_map_fn = checkpoint_map_fn or _default_checkpoint_map
        self._detect_headers_fn = detect_headers_fn or _default_detect_headers
        self._ocr_reader_fn = ocr_reader_fn or _default_ocr_reader
        self._prohibited_ui_fn = prohibited_ui_fn or _default_prohibited_ui
        self._allow_local_waypoint_fallback = bool(allow_local_waypoint_fallback)
        self._artifact_cache_key: tuple[Any, ...] | None = None
        self._artifact_cache_value: ArtifactVerification | None = None
        self._stopped = False
        self._stop_reason = ""
        self._state = TownState.IDLE
        self._last_decision: TownDecision | None = None
        self._reset_runtime_fields()

    def _reset_runtime_fields(self) -> None:
        self._pair: _PairCandidate | None = None
        self._pending: _PendingDecision | None = None
        self._active_town = ""
        self._active_target = ""
        self._move_started_at: float | None = None
        self._move_steps = 0
        self._waypoint_open_attempts = 0
        self._waypoint_open_dispatched_at: float | None = None
        self._waypoint_select_started_at: float | None = None
        self._waypoint_select_attempts = 0
        self._click_lockout_until = 0.0
        self._transition_started_at: float | None = None
        self._transition_origin = ""
        self._transition_target = ""
        self._transition_log_offset = -1
        self._local_hover_idx = 0
        self._local_hover_last_mono = 0.0
        self._last_hover_pt: tuple[int, int] | None = None
        self._transition_log_ts = -1.0
        self._transition_log_path: Path | None = None

    @property
    def state(self) -> TownState:
        return self._state

    @property
    def is_stopped(self) -> bool:
        return self._stopped

    @property
    def last_decision(self) -> TownDecision | None:
        return self._last_decision

    def stop(self, reason: str = "user_stopped") -> None:
        self._stopped = True
        self._stop_reason = reason or "user_stopped"
        self._state = TownState.STOPPED
        self._pair = None
        self._pending = None

    def reset(self, *, clear_stop: bool = True) -> None:
        if clear_stop:
            self._stopped = False
            self._stop_reason = ""
            self._state = TownState.IDLE
        else:
            self._state = TownState.STOPPED if self._stopped else TownState.IDLE
        self._last_decision = None
        self._reset_runtime_fields()

    def _emit(self, decision: TownDecision) -> TownDecision:
        self._last_decision = decision
        return decision

    def _hold(
        self,
        reason: str,
        diagnostic: str,
        *,
        state: TownState | None = None,
        current_zone: str = "",
        target_zone: str = "",
        quest_target: str = "",
        primed: bool = False,
        completed: bool = False,
        frame_id: int | None = None,
        model_sha256: str = "",
        exam_id: str = "",
    ) -> TownDecision:
        resolved_state = state if state is not None else self._state
        self._state = resolved_state
        return self._emit(
            TownDecision(
                allow=False,
                state=resolved_state,
                kind="hold",
                actions=(),
                cursor=None,
                target_px=None,
                verified_px=None,
                confidence=0.0,
                current_zone=current_zone,
                target_zone=target_zone,
                quest_target=quest_target,
                reason=reason,
                diagnostic=diagnostic,
                primed=primed,
                completed=completed,
                decision_id="",
                frame_id=frame_id,
                issued_at=None,
                model_sha256=model_sha256,
                exam_id=exam_id,
            )
        )

    def _resolve_artifact_dir(self) -> Path | None:
        return self._artifact_dir if self._artifact_dir is not None else default_town_artifact_dir()

    def _artifact_stat_key(
        self,
        target_dir: Path,
        model_path: Path | None,
    ) -> tuple[Any, ...] | None:
        try:
            eval_candidate = target_dir / "evaluation.json"
            if not os.path.lexists(eval_candidate):
                eval_candidate = target_dir / "summary.json"
            eval_st = eval_candidate.lstat() if os.path.lexists(eval_candidate) else None
            model_st = model_path.lstat() if model_path is not None and os.path.lexists(model_path) else None
            exam_idx = target_dir / "town_exam" / "index.json"
            exam_st = exam_idx.lstat() if os.path.lexists(exam_idx) else None
            return (
                str(target_dir),
                str(eval_candidate),
                (eval_st.st_ino, eval_st.st_mtime_ns, eval_st.st_size) if eval_st else None,
                str(model_path) if model_path is not None else None,
                (model_st.st_ino, model_st.st_mtime_ns, model_st.st_size) if model_st else None,
                (exam_st.st_ino, exam_st.st_mtime_ns, exam_st.st_size) if exam_st else None,
            )
        except OSError:
            return None

    def _verify_artifact_cached(self) -> ArtifactVerification:
        target_dir = self._resolve_artifact_dir()
        if target_dir is None:
            return verify_town_artifact(None)
        if self._artifact_cache_value is not None and self._artifact_cache_key is not None:
            cur_key = self._artifact_stat_key(target_dir, self._artifact_cache_value.model_path)
            if cur_key is not None and cur_key == self._artifact_cache_key:
                return self._artifact_cache_value
        result = verify_town_artifact(target_dir)
        if result.ok:
            new_key = self._artifact_stat_key(target_dir, result.model_path)
            if new_key is not None:
                self._artifact_cache_key = new_key
                self._artifact_cache_value = result
            else:
                self._artifact_cache_key = None
                self._artifact_cache_value = None
        else:
            self._artifact_cache_key = None
            self._artifact_cache_value = None
        return result

    def _read_zone_observation(
        self,
        *,
        now: float,
        log_path: Path | None,
    ) -> tuple[LogZoneObservation | None, str, str]:
        if not _is_finite_number(now) or float(now) <= 0.0:
            return None, "invalid_clock", "현재 시각 값이 유효하지 않아 구역 로그를 검증할 수 없습니다."
        if self._log_zone_fn is not None:
            try:
                raw = self._log_zone_fn(now)
            except Exception:
                return None, "zone_log_unreadable", "구역 로그 조회 중 오류가 발생했습니다."
            if raw is None:
                return None, "zone_log_missing", "최근 구역 로그가 확인되지 않았습니다."
            if isinstance(raw, LogZoneObservation):
                if (
                    not isinstance(raw.zone, str)
                    or not raw.zone.strip()
                    or not _is_finite_number(raw.observed_at)
                    or type(raw.offset) is not int
                ):
                    return None, "zone_log_missing", "구역 로그 형식이 유효하지 않습니다."
                obs = LogZoneObservation(
                    zone=canonical_zone_name(raw.zone) or raw.zone.strip(),
                    observed_at=float(raw.observed_at),
                    offset=raw.offset,
                )
            elif isinstance(raw, dict):
                zone = raw.get("zone")
                observed_at = raw.get("observed_at")
                offset = raw.get("offset", 0)
                if not isinstance(zone, str) or not zone.strip() or not _is_finite_number(observed_at) or type(offset) is not int:
                    return None, "zone_log_missing", "구역 로그 형식이 유효하지 않습니다."
                obs = LogZoneObservation(
                    zone=canonical_zone_name(zone) or zone.strip(),
                    observed_at=float(observed_at),
                    offset=offset,
                )
            else:
                return None, "zone_log_missing", "구역 로그 형식이 유효하지 않습니다."
            if obs.observed_at > float(now) + self._config.max_future_skew_sec:
                return None, "zone_log_future", "구역 로그 시각이 현재 시각보다 앞서 있습니다."
            if float(now) - obs.observed_at > self._config.max_log_zone_age_sec:
                return None, "zone_log_stale", "구역 로그가 오래되어 현재 위치를 확정할 수 없습니다."
            return obs, "", ""
        if log_path is not None:
            try:
                resolved_log: Path | None = Path(log_path)
            except (TypeError, ValueError):
                return None, "zone_log_missing", "KakaoClient 로그 경로 형식이 유효하지 않습니다."
        else:
            resolved_log = self._log_path
        return read_recent_zone_from_log(
            resolved_log,
            now=now,
            max_age_sec=self._config.max_log_zone_age_sec,
            max_future_skew_sec=self._config.max_future_skew_sec,
            tail_bytes=self._config.log_tail_bytes,
        )

    def _read_and_validate_goal(
        self,
        *,
        root: Path | None,
        current_zone: str,
        now: float,
    ) -> tuple[tuple[str, str] | None, str, str]:
        if root is not None:
            try:
                resolved_root: Path | None = Path(root)
            except (TypeError, ValueError):
                return None, "goal_invalid", "마을 목표 경로 형식이 올바르지 않습니다."
        else:
            resolved_root = self._root
        if self._read_goal_fn is not None:
            try:
                goal = self._read_goal_fn(resolved_root, log_zone=current_zone, now=now)
            except Exception:
                return None, "goal_read_failed", "마을 목표를 읽는 중 오류가 발생했습니다."
        else:
            goal, err_code, err_diag = _lazy_read_goal(resolved_root, log_zone=current_zone, now=now)
            if err_code:
                return None, err_code, err_diag
        if goal is None:
            return None, "goal_missing", "신선한 마을 이동 목표가 없어 대기합니다."
        if not isinstance(goal, dict):
            return None, "goal_invalid", "마을 목표 형식이 올바르지 않아 대기합니다."
        if type(goal.get("version")) is not int or goal["version"] != 1:
            return None, "goal_invalid", "마을 목표 버전이 1이 아니어서 대기합니다."
        if goal.get("ambiguous") is True:
            return None, "goal_ambiguous", "마을 이동 목표가 모호해 입력을 차단했습니다."
        candidates = goal.get("candidates")
        if isinstance(candidates, (list, tuple, set)):
            distinct = {str(item).strip() for item in candidates if isinstance(item, str) and item.strip()}
            if len(distinct) > 1:
                return None, "goal_ambiguous", "마을 이동 후보가 여러 개여서 단일 목적지를 확정할 수 없습니다."
        raw_zone = goal.get("zone")
        if not isinstance(raw_zone, str) or not raw_zone.strip():
            return None, "goal_invalid", "마을 목표에 현재 구역 정보가 없습니다."
        goal_zone = canonical_zone_name(raw_zone) or raw_zone.strip()
        if _normalize_ko(goal_zone) != _normalize_ko(current_zone):
            return None, "goal_zone_mismatch", f"목표 구역({goal_zone})이 실제 로그 구역({current_zone})과 일치하지 않습니다."
        raw_target = goal.get("target")
        if not isinstance(raw_target, str) or not raw_target.strip():
            return None, "goal_invalid", "마을 목표의 목적지가 비어 있습니다."
        if _AMBIGUOUS_TARGET_RE.search(raw_target):
            return None, "goal_ambiguous", f"목적지({raw_target})가 단일 구역으로 확정되지 않아 대기합니다."
        target_zone = canonical_zone_name(raw_target)
        if not target_zone and raw_target == goal.get("quest_target"):
            try:
                from . import vision_town_goal as _vtg
                cleaned_target = _vtg._valid_place_field(raw_target.strip())
                if (
                    cleaned_target
                    and not _vtg._NON_ZONE_SCENE_RE.match(cleaned_target)
                    and not _vtg._is_hub_zone_name(cleaned_target)
                ):
                    target_zone = cleaned_target
            except Exception:
                target_zone = None
        if not target_zone:
            return None, "goal_unknown_target", f"알 수 없는 목적지({raw_target})여서 이동을 차단했습니다."
        if _normalize_ko(target_zone) == _normalize_ko(current_zone):
            return None, "already_at_target", f"이미 목적지({target_zone})에 있어 마을 이동이 필요하지 않습니다."
        quest_target = goal.get("quest_target")
        if not isinstance(quest_target, str) or not quest_target.strip():
            return None, "goal_invalid", "마을 목표의 퀘스트 대상(quest_target)이 비어 있습니다."
        observed_at = goal.get("observed_at")
        if not _is_finite_number(observed_at):
            return None, "goal_invalid", "마을 목표의 관측 시각(observed_at)이 유효하지 않습니다."
        obs_f = float(observed_at)
        if obs_f > float(now) + self._config.max_future_skew_sec:
            return None, "goal_future", "마을 목표의 관측 시각이 현재 시각보다 앞서 있습니다."
        if float(now) - obs_f > self._config.max_goal_age_sec:
            return None, "goal_stale", "마을 목표가 신선도 제한 시간을 초과해 대기합니다."
        return (target_zone, quest_target.strip()), "", ""

    def _inspect_ui(self, frame_bgr: np.ndarray) -> tuple[bool, set[str], set[str], str, str]:
        try:
            if bool(self._checkpoint_map_fn(frame_bgr)):
                return False, set(), {"checkpoint"}, "checkpoint_forbidden", "체크포인트 지도 화면에서는 입력을 차단합니다."
        except Exception:
            return False, set(), {"checkpoint"}, "ui_check_failed", "체크포인트 화면 검증 중 오류가 발생했습니다."
        try:
            wp_open = bool(self._waypoint_map_fn(frame_bgr))
        except Exception:
            return False, set(), set(), "ui_check_failed", "순간이동 창 검증 중 오류가 발생했습니다."
        try:
            headers = self._detect_headers_fn(frame_bgr)
            raw_panels = getattr(headers, "visible_panels", set())
            visible_panels = {str(p).strip().lower() for p in raw_panels if isinstance(p, str) and p.strip()}
        except Exception:
            return False, set(), set(), "ui_check_failed", "UI 헤더 검증 중 오류가 발생했습니다."
        extra_prohibited: set[str] = set()
        try:
            extra_raw = self._prohibited_ui_fn(frame_bgr)
            if isinstance(extra_raw, bool):
                if extra_raw:
                    extra_prohibited.add("prohibited_ui")
            elif isinstance(extra_raw, str):
                if extra_raw.strip():
                    extra_prohibited.add(extra_raw.strip().lower())
            elif isinstance(extra_raw, (list, tuple, set, frozenset)):
                for item in extra_raw:
                    if isinstance(item, str) and item.strip():
                        extra_prohibited.add(item.strip().lower())
            elif extra_raw is not None:
                extra_prohibited.add("prohibited_ui")
        except Exception:
            return False, visible_panels, {"prohibited_ui"}, "ui_check_failed", "금지 UI 검사 중 오류가 발생했습니다."
        return wp_open, visible_panels, extra_prohibited, "", ""

    def _check_ui_allowed(
        self,
        *,
        wp_open: bool,
        visible_panels: set[str],
        extra_prohibited: set[str],
        require_waypoint_map: bool,
    ) -> tuple[bool, str, str]:
        if require_waypoint_map:
            if not wp_open:
                return False, "waypoint_map_not_open", "순간이동 창이 확인되지 않아 거점 선택을 차단했습니다."
            overlap = (visible_panels - {"waypoint"}) | extra_prohibited
            if overlap:
                joined = ", ".join(sorted(overlap))
                return False, "prohibited_ui_overlap", f"순간이동 창과 다른 UI({joined})가 겹쳐 있어 입력을 차단했습니다."
            return True, "", ""
        if wp_open:
            return False, "waypoint_map_open", "순간이동 창이 열려 있어 마을 이동·거점 열기 입력을 차단했습니다."
        blocked = (visible_panels & (_PROHIBITED_PANEL_NAMES | {"waypoint"})) | visible_panels | extra_prohibited
        if blocked:
            joined = ", ".join(sorted(blocked))
            return False, "prohibited_ui_open", f"금지된 UI({joined})가 열려 있어 마을 이동 입력을 차단했습니다."
        return True, "", ""

    def _verify_waypoint_open_point(
        self,
        frame_bgr: np.ndarray,
        predicted_px: tuple[int, int],
        *,
        precomputed_waypoint: tuple[int, int] | None = None,
    ) -> tuple[tuple[int, int] | None, str, str]:
        px, py = predicted_px
        if not (65 < px < 895 and 95 < py < 444):
            return None, "cursor_out_of_bounds", "거점 예측 좌표가 안전한 게임 화면 범위를 벗어났습니다."
        top = max(0, py - 24)
        bottom = min(_FRAME_HEIGHT, py + 24)
        left = max(0, px - 64)
        right = min(_FRAME_WIDTH, px + 64)
        try:
            rows = _parse_ocr_rows(self._ocr_reader_fn(frame_bgr[top:bottom, left:right]))
        except Exception:
            rows = []
        for row in rows:
            norm = _normalize_ko(row["text"])
            if norm in _CHECKPOINT_OCR_TOKENS or "체크포인트" in norm:
                return None, "checkpoint_forbidden", "예측 위치에서 체크포인트가 감지되어 클릭을 차단했습니다."
            if norm in _PROHIBITED_OCR_TOKENS:
                return None, "prohibited_ui_open", f"예측 위치에서 금지된 대상({row['text']})이 감지되어 차단했습니다."
        if precomputed_waypoint is not None:
            confirmed = precomputed_waypoint
        else:
            try:
                confirmed = self._waypoint_name_fn(frame_bgr)
            except Exception:
                return None, "waypoint_check_failed", "거점 시각 검증 중 오류가 발생했습니다."
        if (
            not isinstance(confirmed, (tuple, list))
            or len(confirmed) != 2
            or not all(_is_finite_number(v) for v in confirmed)
        ):
            return None, "waypoint_not_confirmed", "현재 화면에서 실제 거점(체크포인트 제외)이 확인되지 않았습니다."
        wx, wy = int(round(float(confirmed[0]))), int(round(float(confirmed[1])))
        if math.hypot(px - wx, py - wy) > self._config.waypoint_match_radius_px:
            return None, "waypoint_location_mismatch", "예측 좌표가 실제 확인된 거점 위치와 일치하지 않아 클릭을 차단했습니다."
        return (wx, wy), "", ""

    def _verify_waypoint_select_ocr(
        self,
        frame_bgr: np.ndarray,
        predicted_px: tuple[int, int],
        target_zone: str,
        *,
        precomputed_ocr_rows: list[dict[str, Any]] | None = None,
    ) -> tuple[tuple[int, int] | None, str, str]:
        px, py = predicted_px
        if not (45 < px < 908 and 76 < py < 469):
            return None, "cursor_out_of_bounds", "거점 선택 좌표가 순간이동 지도 범위를 벗어났습니다."
        if any(math.hypot(px - cx, py - cy) <= 28.0 for cx, cy in _WAYPOINT_CLOSE_POINTS):
            return None, "cursor_out_of_bounds", "거점 선택 좌표가 닫기 버튼과 겹쳐 차단했습니다."
        top = max(20, py - 210)
        bottom = min(_FRAME_HEIGHT, py + 130)
        left = max(0, px - 200)
        right = min(_FRAME_WIDTH, px + 200)
        if precomputed_ocr_rows is not None:
            rows = []
            for row in _parse_ocr_rows(precomputed_ocr_rows):
                rcx = row["x"] + row["w"] * 0.5
                rcy = row["y"] + row["h"] * 0.5
                if left <= rcx <= right and top <= rcy <= bottom:
                    rows.append(
                        {
                            "text": row["text"],
                            "x": row["x"] - left,
                            "y": row["y"] - top,
                            "w": row["w"],
                            "h": row["h"],
                        }
                    )
        else:
            patch = frame_bgr[top:bottom, left:right]
            if patch.size == 0:
                return None, "waypoint_target_ocr_unverified", "목적지 OCR 영역을 추출할 수 없습니다."
            try:
                rows = _parse_ocr_rows(self._ocr_reader_fn(patch))
            except Exception:
                return None, "waypoint_target_ocr_failed", "로컬 한글 OCR 검증 중 오류가 발생했습니다."
        if not rows:
            return None, "waypoint_target_ocr_unverified", f"예측 위치에서 목적지({target_zone}) 한글 이름을 확인하지 못했습니다."

        target_canon = canonical_zone_name(target_zone) or target_zone
        target_norm = _normalize_ko(target_canon)
        matched_hits: list[tuple[float, tuple[int, int]]] = []
        other_hits: list[tuple[float, str]] = []
        for row in rows:
            norm = _normalize_ko(row["text"])
            if norm in _CHECKPOINT_OCR_TOKENS or "체크포인트" in norm:
                return None, "checkpoint_forbidden", "순간이동 OCR 영역에서 체크포인트가 감지되어 차단했습니다."
            if norm in _PROHIBITED_OCR_TOKENS:
                return None, "prohibited_ui_overlap", f"순간이동 OCR 영역에 금지된 UI({row['text']})가 겹쳐 차단했습니다."
            cx = left + row["x"] + row["w"] * 0.5
            cy = top + row["y"] + row["h"] * 0.5
            dx = abs(cx - px)
            dy = py - cy
            if dx > 165.0 or not (-70.0 <= dy <= 200.0):
                continue
            dist = math.hypot(cx - px, cy - py)
            row_canon = canonical_zone_name(row["text"])
            if not row_canon and target_norm and norm == target_norm:
                row_canon = target_canon
            if not row_canon:
                continue
            if _normalize_ko(row_canon) == target_norm:
                matched_hits.append((dist, (int(round(cx)), int(round(cy)))))
            else:
                other_hits.append((dist, row_canon))
        if not matched_hits:
            return None, "waypoint_target_ocr_unverified", f"예측 위치의 로컬 한글 OCR에서 목적지({target_zone})가 확인되지 않았습니다."
        matched_hits.sort(key=lambda item: item[0])
        best_dist, best_center = matched_hits[0]
        if other_hits:
            other_hits.sort(key=lambda item: item[0])
            if other_hits[0][0] <= best_dist:
                return None, "waypoint_target_ocr_ambiguous", f"예측 위치에 다른 구역({other_hits[0][1]})이 더 가까워 거점 선택을 차단했습니다."
        return best_center, "", ""

    def _run_infer(
        self,
        *,
        artifact: ArtifactVerification,
        frame_bgr: np.ndarray,
        current_zone: str,
        target_zone: str,
        kind: str,
    ) -> tuple[dict[str, Any] | None, str, str]:
        assert artifact.artifact_dir is not None
        if self._infer_fn is not None:
            try:
                pred = self._infer_fn(artifact.artifact_dir, frame_bgr, current_zone, target_zone, kind=kind)
            except Exception:
                return None, "infer_failed", "마을 모델 추론 중 오류가 발생했습니다."
        else:
            pred, err_code, err_diag = _lazy_infer(
                artifact.artifact_dir,
                frame_bgr,
                current_zone,
                target_zone,
                kind=kind,
            )
            if err_code:
                return None, err_code, err_diag
        if pred is None:
            return None, "infer_abstain", "마을 모델이 현재 화면에서 동작을 보류했습니다."
        if not isinstance(pred, dict):
            return None, "infer_invalid", "마을 모델 추론 반환 형식이 올바르지 않습니다."
        if "model_sha256" in pred:
            got_sha = pred.get("model_sha256")
            if not isinstance(got_sha, str) or not secrets.compare_digest(got_sha, artifact.model_sha256):
                return None, "infer_model_mismatch", "추론에 사용된 모델 해시가 검증된 모델과 일치하지 않습니다."
        if "exam_id" in pred:
            got_exam = pred.get("exam_id")
            if not isinstance(got_exam, str) or got_exam != artifact.exam_id:
                return None, "infer_model_mismatch", "추론에 사용된 평가 ID가 검증된 독립 평가와 일치하지 않습니다."
        for flag in ("evaluation_verified", "verified"):
            if flag in pred and pred[flag] is not True:
                return None, "infer_model_mismatch", "추론 결과가 독립 평가 검증 통과를 확인하지 못했습니다."
        if pred.get("kind") != kind:
            return None, "infer_kind_mismatch", "추론 결과의 동작 종류가 현재 단계와 일치하지 않습니다."
        pred_zone = canonical_zone_name(pred.get("zone")) or str(pred.get("zone") or "").strip()
        pred_target = canonical_zone_name(pred.get("target")) or str(pred.get("target") or "").strip()
        if _normalize_ko(pred_zone) != _normalize_ko(current_zone):
            return None, "infer_zone_mismatch", "추론 결과의 현재 구역이 실제 구역과 일치하지 않습니다."
        if _normalize_ko(pred_target) != _normalize_ko(target_zone):
            return None, "infer_target_mismatch", "추론 결과의 목적지가 현재 목표와 일치하지 않습니다."
        conf = pred.get("confidence")
        if not _is_finite_number(conf) or not (0.0 <= float(conf) <= 1.0):
            return None, "infer_invalid_confidence", "추론 신뢰도 값이 유효하지 않습니다."
        if float(conf) < self._config.min_confidence:
            return None, "low_confidence", f"마을 모델 신뢰도({float(conf):.2f})가 기준({self._config.min_confidence:.2f}) 미만입니다."
        return pred, "", ""

    def _validate_frame_freshness(
        self,
        *,
        frame_bgr: Any,
        frame_id: Any,
        captured_at: Any,
        now: Any,
    ) -> tuple[bool, str, str]:
        if (
            not _is_finite_number(now)
            or float(now) <= 0.0
            or not _is_finite_number(captured_at)
            or float(captured_at) <= 0.0
            or type(frame_id) is not int
            or frame_id < 0
        ):
            return False, "invalid_frame_meta", "프레임 식별자 또는 시각 정보가 유효하지 않습니다."
        if not _valid_frame(frame_bgr):
            return False, "invalid_frame", "게임 화면 프레임이 유효하지 않거나 빈 화면입니다."
        age = float(now) - float(captured_at)
        if age < -self._config.max_future_skew_sec:
            return False, "frame_future", "프레임 캡처 시각이 현재 시각보다 앞서 있습니다."
        if age > self._config.max_frame_age_sec:
            return False, "frame_stale", "프레임이 최신 제한 시간을 초과해 입력을 보류합니다."
        return True, "", ""

    def _check_awaiting_transition(
        self,
        *,
        obs: LogZoneObservation | None,
        obs_reason: str,
        obs_diag: str,
        now: float,
        frame_id: int | None,
    ) -> TownDecision:
        if not _is_finite_number(now) or float(now) <= 0.0:
            return self._hold(
                "invalid_clock",
                "현재 시각 값이 유효하지 않아 구역 전환 상태를 검증할 수 없습니다.",
                state=TownState.AWAITING_TRANSITION,
                current_zone=obs.zone if obs else self._transition_origin,
                target_zone=self._transition_target,
                frame_id=frame_id,
            )
        if obs is not None:
            is_new_entry = (
                obs.offset > self._transition_log_offset
                or obs.observed_at > self._transition_log_ts
            )
            if is_new_entry:
                if _normalize_ko(obs.zone) == _normalize_ko(self._transition_target):
                    return self._hold(
                        "area_transition_confirmed",
                        f"실제 구역 로그에서 목적지({self._transition_target}) 진입이 확인되어 마을 이동을 완료했습니다.",
                        state=TownState.TRANSITION_CONFIRMED,
                        current_zone=obs.zone,
                        target_zone=self._transition_target,
                        completed=True,
                        frame_id=frame_id,
                    )
                if _normalize_ko(obs.zone) != _normalize_ko(self._transition_origin):
                    return self._hold(
                        "unexpected_zone",
                        f"예상하지 못한 구역({obs.zone})으로 이동되어 마을 제어를 중단합니다. (목적지: {self._transition_target})",
                        state=TownState.HOLD_UNEXPECTED_ZONE,
                        current_zone=obs.zone,
                        target_zone=self._transition_target,
                        frame_id=frame_id,
                    )
        if self._transition_started_at is not None and (float(now) - self._transition_started_at) >= self._config.transition_timeout_sec:
            return self._hold(
                "transition_timeout",
                f"거점 선택 후 구역 전환 로그가 제한 시간({self._config.transition_timeout_sec:.1f}초) 내에 확인되지 않아 대기합니다.",
                state=TownState.HOLD_TIMEOUT,
                current_zone=obs.zone if obs else self._transition_origin,
                target_zone=self._transition_target,
                frame_id=frame_id,
            )
        diag = (
            f"거점 선택 완료 후 실제 구역 로그의 목적지({self._transition_target}) 전환을 기다리며 추가 입력을 차단 중입니다."
            if not obs_reason
            else f"구역 전환 로그 확인 대기 중입니다. ({obs_diag})"
        )
        return self._hold(
            "awaiting_area_transition",
            diag,
            state=TownState.AWAITING_TRANSITION,
            current_zone=obs.zone if obs else self._transition_origin,
            target_zone=self._transition_target,
            frame_id=frame_id,
        )

    def _evaluate_pair_and_issue(
        self,
        *,
        kind: str,
        current_zone: str,
        target_zone: str,
        quest_target: str,
        actions: tuple[str, ...],
        cursor: tuple[float, float] | None,
        target_px: tuple[int, int] | None,
        verified_px: tuple[int, int] | None,
        confidence: float,
        frame_bgr: np.ndarray,
        frame_id: int,
        captured_at: float,
        now: float,
        obs: LogZoneObservation,
        artifact: ArtifactVerification,
        next_state: TownState,
        root: Path | None = None,
        log_path: Path | None = None,
    ) -> TownDecision:
        digest = _frame_digest(frame_bgr)
        prev = self._pair
        if prev is not None and (frame_id <= prev.frame_id or digest == prev.digest):
            return self._hold(
                "duplicate_frame",
                "동일하거나 갱신되지 않은 프레임이 반복되어 2프레임 확정을 보류합니다.",
                state=next_state,
                current_zone=current_zone,
                target_zone=target_zone,
                quest_target=quest_target,
                frame_id=frame_id,
                model_sha256=artifact.model_sha256,
                exam_id=artifact.exam_id,
            )
        confirmed = False
        if (
            prev is not None
            and prev.kind == kind
            and prev.current_zone == current_zone
            and prev.target_zone == target_zone
            and prev.actions == actions
            and frame_id > prev.frame_id
            and captured_at > prev.captured_at
            and (captured_at - prev.captured_at) <= self._config.max_pair_gap_sec
        ):
            if kind == "town_move":
                confirmed = True
            elif target_px is not None and prev.target_px is not None:
                if math.hypot(target_px[0] - prev.target_px[0], target_px[1] - prev.target_px[1]) <= self._config.pair_cursor_tolerance_px:
                    confirmed = True
        if not confirmed:
            self._pair = _PairCandidate(
                kind=kind,
                current_zone=current_zone,
                target_zone=target_zone,
                actions=actions,
                cursor=cursor,
                target_px=target_px,
                verified_px=verified_px,
                frame_id=frame_id,
                captured_at=captured_at,
                digest=digest,
            )
            return self._hold(
                "awaiting_second_frame",
                "동작 확정 전 서로 다른 2번째 최신 프레임 확인을 대기합니다.",
                state=next_state,
                current_zone=current_zone,
                target_zone=target_zone,
                quest_target=quest_target,
                primed=True,
                frame_id=frame_id,
                model_sha256=artifact.model_sha256,
                exam_id=artifact.exam_id,
            )
        self._pair = None
        self._state = next_state
        decision = TownDecision(
            allow=True,
            state=next_state,
            kind=kind,
            actions=actions,
            cursor=cursor,
            target_px=target_px,
            verified_px=verified_px,
            confidence=confidence,
            current_zone=current_zone,
            target_zone=target_zone,
            quest_target=quest_target,
            reason="ok",
            diagnostic=f"2프레임 검증 통과({kind}): 실행 직전 즉시 재검증(validate) 후 수행하세요.",
            primed=False,
            completed=False,
            decision_id=secrets.token_hex(12),
            frame_id=frame_id,
            issued_at=float(now),
            model_sha256=artifact.model_sha256,
            exam_id=artifact.exam_id,
        )
        self._pending = _PendingDecision(
            decision=decision,
            captured_at=float(captured_at),
            log_offset=obs.offset,
            log_observed_at=obs.observed_at,
            root=Path(root) if root is not None else self._root,
            log_path=Path(log_path) if log_path is not None else self._log_path,
            validated=False,
        )
        return self._emit(decision)

    def _is_hub_zone_allowed(self, zone_name: str) -> bool:
        if is_verified_town(zone_name):
            return True
        if not self._allow_local_waypoint_fallback:
            return False
        try:
            from . import vision_town_goal as _vtg
            return bool(_vtg._is_hub_zone_name(zone_name))
        except Exception:
            return False

    def _verify_artifact_for_gate(self) -> ArtifactVerification:
        artifact = self._verify_artifact_cached()
        if artifact.ok or not self._allow_local_waypoint_fallback:
            return artifact
        return ArtifactVerification(
            ok=True,
            reason="local_waypoint_fallback",
            diagnostic="로컬 거점 탐지 폴백 모드로 동작합니다.",
            artifact_dir=artifact.artifact_dir,
            model_path=None,
            model_sha256=_LOCAL_FALLBACK_HEX64,
            exam_id=_LOCAL_FALLBACK_HEX64,
        )

    def next_local_waypoint_hover_px(
        self,
        frame_bgr: np.ndarray,
        *,
        now_mono: float | None = None,
        min_interval_sec: float = 0.80,
    ) -> tuple[int, int] | None:
        now_m = time.monotonic() if now_mono is None else float(now_mono)
        if self._local_hover_last_mono > 0.0 and (now_m - self._local_hover_last_mono) < min_interval_sec:
            return None
        nodes = find_waypoint_blue_nodes(frame_bgr)
        if not nodes:
            return None
        pt = nodes[self._local_hover_idx % len(nodes)]
        self._local_hover_idx = (self._local_hover_idx + 1) % len(nodes)
        self._local_hover_last_mono = now_m
        self._last_hover_pt = pt
        return pt

    def _find_local_waypoint_select(
        self,
        frame_bgr: np.ndarray,
        target_zone: str,
    ) -> tuple[int, int, str, list[dict[str, Any]]] | None:
        try:
            rows = self._ocr_reader_fn(frame_bgr)
        except Exception:
            return None
        if not isinstance(rows, list):
            return None
        nodes = find_waypoint_blue_nodes(frame_bgr)

        def _snap_to_node(cx: int, cy: int) -> tuple[int, int]:
            if self._last_hover_pt is not None:
                hx, hy = self._last_hover_pt
                if abs(cx - hx) <= 45 and -70 <= (hy - cy) <= 200:
                    for bx, by in nodes:
                        if math.hypot(bx - hx, by - hy) <= 12.0:
                            return bx, by
            best = None
            for bx, by in nodes:
                if abs(cx - bx) <= 165 and -70 <= (by - cy) <= 200:
                    score = abs(cx - bx) * 4.0 + abs(by - cy) * 0.25
                    if best is None or score < best[0]:
                        best = (score, bx, by)
            return (best[1], best[2]) if best is not None else (cx, cy)

        target_norm = _normalize_ko(target_zone)
        fallback_field: tuple[int, int, str, list[dict[str, Any]]] | None = None
        subtitle_tokens = ("몬스터", "레벨", "리밥", "비빈", "이동합니다")
        parsed_rows: list[tuple[int, int, str]] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            text = str(row.get("text") or "").strip()
            x = row.get("x")
            y = row.get("y")
            w = row.get("w", 0)
            h = row.get("h", 0)
            if text and all(isinstance(v, (int, float)) for v in (x, y, w, h)):
                parsed_rows.append(
                    (
                        int(round(float(x) + float(w) / 2.0)),
                        int(round(float(y) + float(h) / 2.0)),
                        text,
                    )
                )

        def _has_tooltip_subtitle(cx: int, cy: int) -> bool:
            for ncx, ncy, ntxt in parsed_rows:
                if 4 <= (ncy - cy) <= 34 and abs(ncx - cx) <= 85:
                    if any(tok in ntxt for tok in subtitle_tokens):
                        return True
            return False

        for cx, cy, text in parsed_rows:
            if not (45 < cx < 908 and 76 < cy < 469):
                continue
            if any(math.hypot(cx - clx, cy - cly) <= 28.0 for clx, cly in _WAYPOINT_CLOSE_POINTS):
                continue
            row_norm = _normalize_ko(text)
            if target_norm and (row_norm == target_norm or target_norm in row_norm):
                sx, sy = _snap_to_node(cx, cy)
                return sx, sy, target_zone, rows
            canon = canonical_zone_name(text)
            if canon and not is_verified_town(canon) and fallback_field is None:
                sx, sy = _snap_to_node(cx, cy)
                fallback_field = (sx, sy, canon, rows)
            elif (
                not canon
                and fallback_field is None
                and nodes
                and _has_tooltip_subtitle(cx, cy)
                and not is_verified_town(text)
                and "은신처" not in text
                and "마을" not in text
            ):
                sx, sy = _snap_to_node(cx, cy)
                if (sx, sy) != (cx, cy):
                    fallback_field = (sx, sy, text, rows)
        return fallback_field

    def decide(
        self,
        *,
        frame_bgr: Any,
        frame_id: int,
        captured_at: float,
        now: float,
        log_path: Path | None = None,
        root: Path | None = None,
        stopped: bool = False,
        fallback_zone: str = "",
    ) -> TownDecision:
        safe_frame_id = frame_id if type(frame_id) is int and frame_id >= 0 else None
        if stopped:
            self.stop("user_stopped")
        if self._stopped or self._state == TownState.STOPPED:
            return self._hold(
                self._stop_reason or "user_stopped",
                "사용자 중지 요청으로 마을 이동 제어를 정지했습니다.",
                state=TownState.STOPPED,
                frame_id=safe_frame_id,
            )
        if self._state in (TownState.TRANSITION_CONFIRMED, TownState.HOLD_TIMEOUT, TownState.HOLD_UNEXPECTED_ZONE):
            if self._last_decision is not None:
                return self._last_decision
            return self._hold(
                "terminal_hold",
                "마을 이동 제어가 종료 또는 대기 상태입니다. reset() 후 다시 시작하세요.",
                state=self._state,
            )

        effective_log_path = log_path if log_path is not None else (
            self._transition_log_path if self._state == TownState.AWAITING_TRANSITION else None
        )
        obs, obs_reason, obs_diag = self._read_zone_observation(now=now, log_path=effective_log_path)
        if self._state == TownState.AWAITING_TRANSITION:
            return self._check_awaiting_transition(
                obs=obs,
                obs_reason=obs_reason,
                obs_diag=obs_diag,
                now=now,
                frame_id=safe_frame_id,
            )

        ok_frame, frame_reason, frame_diag = self._validate_frame_freshness(
            frame_bgr=frame_bgr,
            frame_id=frame_id,
            captured_at=captured_at,
            now=now,
        )
        if not ok_frame:
            self._pair = None
            return self._hold(frame_reason, frame_diag)

        if obs is None:
            fb_z = fallback_zone.strip() if isinstance(fallback_zone, str) else ""
            if (
                self._allow_local_waypoint_fallback
                and self._state != TownState.AWAITING_TRANSITION
                and obs_reason in ("zone_log_missing", "zone_log_stale")
                and fb_z
                and self._is_hub_zone_allowed(fb_z)
            ):
                fb_offset = 0
                if effective_log_path is not None:
                    try:
                        fb_offset = int(Path(effective_log_path).stat().st_size)
                    except OSError:
                        fb_offset = 0
                obs = LogZoneObservation(zone=fb_z, observed_at=float(now), offset=fb_offset)
            else:
                self._pair = None
                return self._hold(obs_reason, obs_diag, frame_id=frame_id)

        current_zone = obs.zone
        if self._active_town and _normalize_ko(current_zone) != _normalize_ko(self._active_town):
            if self._active_target and _normalize_ko(current_zone) == _normalize_ko(self._active_target):
                self._pair = None
                self._pending = None
                return self._hold(
                    "area_transition_confirmed",
                    f"실제 구역 로그에서 목적지({self._active_target}) 진입이 확인되었습니다.",
                    state=TownState.TRANSITION_CONFIRMED,
                    current_zone=current_zone,
                    target_zone=self._active_target,
                    completed=True,
                    frame_id=frame_id,
                )
            self._pair = None
            self._pending = None
            return self._hold(
                "unexpected_zone",
                f"예상하지 못한 구역({current_zone})으로 변경되어 마을 제어를 중단합니다.",
                state=TownState.HOLD_UNEXPECTED_ZONE,
                current_zone=current_zone,
                target_zone=self._active_target,
                frame_id=frame_id,
            )

        if not self._is_hub_zone_allowed(current_zone):
            self._pair = None
            return self._hold(
                "not_in_town",
                f"현재 구역({current_zone})이 확인된 마을이 아니어서 마을 이동 제어를 대기합니다.",
                current_zone=current_zone,
                frame_id=frame_id,
            )

        goal_pair, goal_reason, goal_diag = self._read_and_validate_goal(
            root=root,
            current_zone=current_zone,
            now=now,
        )
        if goal_pair is None:
            self._pair = None
            return self._hold(goal_reason, goal_diag, current_zone=current_zone, frame_id=frame_id)
        target_zone, quest_target = goal_pair

        if (
            self._active_target
            and _normalize_ko(self._active_target) != _normalize_ko(target_zone)
            and not (
                self._allow_local_waypoint_fallback
                and self._pair is not None
                and self._pair.kind == "waypoint_select"
            )
        ):
            self._pair = None
            self._pending = None
        self._active_town = current_zone
        self._active_target = target_zone

        artifact = self._verify_artifact_for_gate()
        if not artifact.ok:
            self._pair = None
            return self._hold(
                artifact.reason,
                artifact.diagnostic,
                current_zone=current_zone,
                target_zone=target_zone,
                quest_target=quest_target,
                frame_id=frame_id,
            )

        if self._pending is not None:
            pending_age = float(now) - float(self._pending.decision.issued_at or now)
            if -self._config.max_future_skew_sec <= pending_age <= self._config.max_reval_age_sec:
                return self._hold(
                    "pending_decision_active",
                    "이전 확정 동작의 재검증 또는 완료 응답(acknowledge)을 기다리는 중입니다.",
                    current_zone=current_zone,
                    target_zone=target_zone,
                    quest_target=quest_target,
                    frame_id=frame_id,
                    model_sha256=artifact.model_sha256,
                    exam_id=artifact.exam_id,
                )
            self._pending = None

        wp_open, visible_panels, extra_prohibited, ui_err, ui_diag = self._inspect_ui(frame_bgr)
        if ui_err:
            self._pair = None
            return self._hold(
                ui_err,
                ui_diag,
                current_zone=current_zone,
                target_zone=target_zone,
                quest_target=quest_target,
                frame_id=frame_id,
                model_sha256=artifact.model_sha256,
                exam_id=artifact.exam_id,
            )

        if wp_open:
            ok_ui, reason, diag = self._check_ui_allowed(
                wp_open=True,
                visible_panels=visible_panels,
                extra_prohibited=extra_prohibited,
                require_waypoint_map=True,
            )
            if not ok_ui:
                self._pair = None
                return self._hold(
                    reason,
                    diag,
                    state=TownState.WAYPOINT_SELECT,
                    current_zone=current_zone,
                    target_zone=target_zone,
                    quest_target=quest_target,
                    frame_id=frame_id,
                    model_sha256=artifact.model_sha256,
                    exam_id=artifact.exam_id,
                )
            if self._waypoint_select_attempts >= self._config.max_waypoint_select_attempts:
                return self._hold(
                    "click_lockout",
                    "거점 선택 클릭이 이미 수행되어 중복 클릭을 차단했습니다.",
                    state=TownState.WAYPOINT_SELECT,
                    current_zone=current_zone,
                    target_zone=target_zone,
                    quest_target=quest_target,
                    frame_id=frame_id,
                    model_sha256=artifact.model_sha256,
                    exam_id=artifact.exam_id,
                )
            if float(now) < self._click_lockout_until:
                return self._hold(
                    "click_lockout",
                    "직전 클릭 이후 중복 클릭 방지 잠금 구간이라 거점 선택을 잠시 대기합니다.",
                    state=TownState.WAYPOINT_SELECT,
                    current_zone=current_zone,
                    target_zone=target_zone,
                    quest_target=quest_target,
                    frame_id=frame_id,
                    model_sha256=artifact.model_sha256,
                    exam_id=artifact.exam_id,
                )
            if self._waypoint_select_started_at is None:
                self._waypoint_select_started_at = float(now)
            elif (float(now) - self._waypoint_select_started_at) >= self._config.waypoint_select_timeout_sec:
                if artifact.model_path is None and self._allow_local_waypoint_fallback:
                    self._waypoint_select_started_at = float(now)
                else:
                    self._pair = None
                    return self._hold(
                        "waypoint_select_timeout",
                        f"순간이동 창에서 목적지({target_zone})를 제한 시간 내에 선택하지 못해 대기합니다.",
                        state=TownState.HOLD_TIMEOUT,
                        current_zone=current_zone,
                        target_zone=target_zone,
                        quest_target=quest_target,
                        frame_id=frame_id,
                        model_sha256=artifact.model_sha256,
                        exam_id=artifact.exam_id,
                    )
            effective_target = target_zone
            precomputed_ocr_rows = None
            if artifact.model_path is None and self._allow_local_waypoint_fallback:
                found_wp = self._find_local_waypoint_select(frame_bgr, target_zone)
                if found_wp is None:
                    self._pair = None
                    return self._hold(
                        "local_waypoint_ocr_waiting",
                        f"거점 지도에서 목적지({target_zone}) 또는 사냥터를 확인하는 중입니다.",
                        state=TownState.WAYPOINT_SELECT,
                        current_zone=current_zone,
                        target_zone=target_zone,
                        quest_target=quest_target,
                        frame_id=frame_id,
                        model_sha256=artifact.model_sha256,
                        exam_id=artifact.exam_id,
                    )
                fx, fy, effective_target, precomputed_ocr_rows = found_wp
                self._active_target = effective_target
                pred = {
                    "actions": ["mouse_left"],
                    "cursor": [fx / 960.0, fy / 576.0],
                    "confidence": 0.90,
                }
            else:
                pred, p_reason, p_diag = self._run_infer(
                    artifact=artifact,
                    frame_bgr=frame_bgr,
                    current_zone=current_zone,
                    target_zone=target_zone,
                    kind="waypoint_select",
                )
                if pred is None:
                    self._pair = None
                    return self._hold(
                        p_reason,
                        p_diag,
                        state=TownState.WAYPOINT_SELECT,
                        current_zone=current_zone,
                        target_zone=target_zone,
                        quest_target=quest_target,
                        frame_id=frame_id,
                        model_sha256=artifact.model_sha256,
                        exam_id=artifact.exam_id,
                    )
            if pred.get("actions") != ["mouse_left"]:
                self._pair = None
                return self._hold(
                    "invalid_waypoint_select_actions",
                    "거점 선택 단계에서는 단일 좌클릭(mouse_left)만 허용됩니다.",
                    state=TownState.WAYPOINT_SELECT,
                    current_zone=current_zone,
                    target_zone=target_zone,
                    quest_target=quest_target,
                    frame_id=frame_id,
                    model_sha256=artifact.model_sha256,
                    exam_id=artifact.exam_id,
                )
            cursor = _normalize_cursor(pred.get("cursor"))
            if cursor is None:
                self._pair = None
                return self._hold(
                    "invalid_cursor",
                    "거점 선택 예측 좌표가 유효하지 않습니다.",
                    state=TownState.WAYPOINT_SELECT,
                    current_zone=current_zone,
                    target_zone=target_zone,
                    quest_target=quest_target,
                    frame_id=frame_id,
                    model_sha256=artifact.model_sha256,
                    exam_id=artifact.exam_id,
                )
            target_px = _cursor_to_px(cursor)
            verified_px, ocr_reason, ocr_diag = self._verify_waypoint_select_ocr(
                frame_bgr,
                target_px,
                effective_target,
                precomputed_ocr_rows=precomputed_ocr_rows,
            )
            if verified_px is None:
                self._pair = None
                return self._hold(
                    ocr_reason,
                    ocr_diag,
                    state=TownState.WAYPOINT_SELECT,
                    current_zone=current_zone,
                    target_zone=effective_target,
                    quest_target=quest_target,
                    frame_id=frame_id,
                    model_sha256=artifact.model_sha256,
                    exam_id=artifact.exam_id,
                )
            return self._evaluate_pair_and_issue(
                kind="waypoint_select",
                current_zone=current_zone,
                target_zone=effective_target,
                quest_target=quest_target,
                actions=("mouse_left",),
                cursor=cursor,
                target_px=target_px,
                verified_px=verified_px,
                confidence=float(pred["confidence"]),
                frame_bgr=frame_bgr,
                frame_id=frame_id,
                captured_at=float(captured_at),
                now=float(now),
                obs=obs,
                artifact=artifact,
                next_state=TownState.WAYPOINT_SELECT,
                root=root,
                log_path=log_path,
            )

        self._waypoint_select_started_at = None
        if self._state == TownState.AWAITING_WAYPOINT_MAP:
            if float(now) < self._click_lockout_until:
                return self._hold(
                    "click_lockout",
                    "거점 클릭 직후 중복 클릭 방지 잠금 구간이라 순간이동 창 열림을 기다립니다.",
                    state=TownState.AWAITING_WAYPOINT_MAP,
                    current_zone=current_zone,
                    target_zone=target_zone,
                    quest_target=quest_target,
                    frame_id=frame_id,
                    model_sha256=artifact.model_sha256,
                    exam_id=artifact.exam_id,
                )
            if (
                self._waypoint_open_dispatched_at is not None
                and (float(now) - self._waypoint_open_dispatched_at) >= self._config.waypoint_open_timeout_sec
            ):
                if self._waypoint_open_attempts >= self._config.max_waypoint_open_attempts:
                    return self._hold(
                        "waypoint_open_timeout",
                        "거점 클릭 후 순간이동 창이 제한 시간 내에 열리지 않아 대기합니다.",
                        state=TownState.HOLD_TIMEOUT,
                        current_zone=current_zone,
                        target_zone=target_zone,
                        quest_target=quest_target,
                        frame_id=frame_id,
                        model_sha256=artifact.model_sha256,
                        exam_id=artifact.exam_id,
                    )
                self._state = TownState.TOWN_MOVE
            else:
                return self._hold(
                    "awaiting_waypoint_map",
                    "거점 클릭 후 순간이동 창이 열리기를 기다리는 중입니다.",
                    state=TownState.AWAITING_WAYPOINT_MAP,
                    current_zone=current_zone,
                    target_zone=target_zone,
                    quest_target=quest_target,
                    frame_id=frame_id,
                    model_sha256=artifact.model_sha256,
                    exam_id=artifact.exam_id,
                )

        ok_ui, reason, diag = self._check_ui_allowed(
            wp_open=False,
            visible_panels=visible_panels,
            extra_prohibited=extra_prohibited,
            require_waypoint_map=False,
        )
        if not ok_ui:
            self._pair = None
            return self._hold(
                reason,
                diag,
                current_zone=current_zone,
                target_zone=target_zone,
                quest_target=quest_target,
                frame_id=frame_id,
                model_sha256=artifact.model_sha256,
                exam_id=artifact.exam_id,
            )

        try:
            detected_waypoint = self._waypoint_name_fn(frame_bgr)
        except Exception:
            detected_waypoint = None

        if detected_waypoint is not None and self._waypoint_open_attempts < self._config.max_waypoint_open_attempts:
            if float(now) < self._click_lockout_until:
                return self._hold(
                    "click_lockout",
                    "거점 클릭 잠금 시간이 남아 있어 중복 클릭을 차단했습니다.",
                    state=TownState.WAYPOINT_OPEN,
                    current_zone=current_zone,
                    target_zone=target_zone,
                    quest_target=quest_target,
                    frame_id=frame_id,
                    model_sha256=artifact.model_sha256,
                    exam_id=artifact.exam_id,
                )
            if artifact.model_path is None and self._allow_local_waypoint_fallback:
                wx, wy = detected_waypoint
                pred = {
                    "actions": ["mouse_left"],
                    "cursor": [float(wx) / 960.0, float(wy) / 576.0],
                    "confidence": 0.90,
                }
            else:
                pred, p_reason, p_diag = self._run_infer(
                    artifact=artifact,
                    frame_bgr=frame_bgr,
                    current_zone=current_zone,
                    target_zone=target_zone,
                    kind="waypoint_open",
                )
            if pred is not None:
                if pred.get("actions") != ["mouse_left"]:
                    self._pair = None
                    return self._hold(
                        "invalid_waypoint_open_actions",
                        "거점 열기 단계에서는 단일 좌클릭(mouse_left)만 허용됩니다.",
                        state=TownState.WAYPOINT_OPEN,
                        current_zone=current_zone,
                        target_zone=target_zone,
                        quest_target=quest_target,
                        frame_id=frame_id,
                        model_sha256=artifact.model_sha256,
                        exam_id=artifact.exam_id,
                    )
                cursor = _normalize_cursor(pred.get("cursor"))
                if cursor is None:
                    self._pair = None
                    return self._hold(
                        "invalid_cursor",
                        "거점 열기 예측 좌표가 유효하지 않습니다.",
                        state=TownState.WAYPOINT_OPEN,
                        current_zone=current_zone,
                        target_zone=target_zone,
                        quest_target=quest_target,
                        frame_id=frame_id,
                        model_sha256=artifact.model_sha256,
                        exam_id=artifact.exam_id,
                    )
                target_px = _cursor_to_px(cursor)
                verified_px, wp_reason, wp_diag = self._verify_waypoint_open_point(
                    frame_bgr,
                    target_px,
                    precomputed_waypoint=detected_waypoint,
                )
                if verified_px is None:
                    self._pair = None
                    return self._hold(
                        wp_reason,
                        wp_diag,
                        state=TownState.WAYPOINT_OPEN,
                        current_zone=current_zone,
                        target_zone=target_zone,
                        quest_target=quest_target,
                        frame_id=frame_id,
                        model_sha256=artifact.model_sha256,
                        exam_id=artifact.exam_id,
                    )
                return self._evaluate_pair_and_issue(
                    kind="waypoint_open",
                    current_zone=current_zone,
                    target_zone=target_zone,
                    quest_target=quest_target,
                    actions=("mouse_left",),
                    cursor=cursor,
                    target_px=target_px,
                    verified_px=verified_px,
                    confidence=float(pred["confidence"]),
                    frame_bgr=frame_bgr,
                    frame_id=frame_id,
                    captured_at=float(captured_at),
                    now=float(now),
                    obs=obs,
                    artifact=artifact,
                    next_state=TownState.WAYPOINT_OPEN,
                    root=root,
                    log_path=log_path,
                )
            if p_reason != "infer_abstain":
                self._pair = None
                return self._hold(
                    p_reason,
                    p_diag,
                    state=TownState.WAYPOINT_OPEN,
                    current_zone=current_zone,
                    target_zone=target_zone,
                    quest_target=quest_target,
                    frame_id=frame_id,
                    model_sha256=artifact.model_sha256,
                    exam_id=artifact.exam_id,
                )

        if artifact.model_path is None and self._allow_local_waypoint_fallback:
            self._pair = None
            return self._hold(
                "local_waypoint_scanning",
                "로컬 거점 탐지 모드에서 화면의 거점을 찾는 중입니다.",
                state=TownState.IDLE,
                current_zone=current_zone,
                target_zone=target_zone,
                quest_target=quest_target,
                frame_id=frame_id,
                model_sha256=artifact.model_sha256,
                exam_id=artifact.exam_id,
            )

        if self._move_started_at is None:
            self._move_started_at = float(now)
        if self._move_steps >= self._config.max_move_steps:
            self._pair = None
            return self._hold(
                "town_move_limit_exceeded",
                f"마을 이동 허용 횟수({self._config.max_move_steps}회) 내에 거점에 도달하지 못해 대기합니다.",
                state=TownState.HOLD_TIMEOUT,
                current_zone=current_zone,
                target_zone=target_zone,
                quest_target=quest_target,
                frame_id=frame_id,
                model_sha256=artifact.model_sha256,
                exam_id=artifact.exam_id,
            )
        if (float(now) - self._move_started_at) >= self._config.town_move_timeout_sec:
            self._pair = None
            return self._hold(
                "town_move_timeout",
                f"마을 이동 제한 시간({self._config.town_move_timeout_sec:.1f}초) 내에 거점을 찾지 못해 대기합니다.",
                state=TownState.HOLD_TIMEOUT,
                current_zone=current_zone,
                target_zone=target_zone,
                quest_target=quest_target,
                frame_id=frame_id,
                model_sha256=artifact.model_sha256,
                exam_id=artifact.exam_id,
            )

        pred, p_reason, p_diag = self._run_infer(
            artifact=artifact,
            frame_bgr=frame_bgr,
            current_zone=current_zone,
            target_zone=target_zone,
            kind="town_move",
        )
        if pred is None:
            self._pair = None
            return self._hold(
                p_reason,
                p_diag,
                state=TownState.TOWN_MOVE,
                current_zone=current_zone,
                target_zone=target_zone,
                quest_target=quest_target,
                frame_id=frame_id,
                model_sha256=artifact.model_sha256,
                exam_id=artifact.exam_id,
            )
        raw_cursor = pred.get("cursor")
        if raw_cursor is not None and _normalize_cursor(raw_cursor) is None:
            self._pair = None
            return self._hold(
                "invalid_cursor",
                "마을 이동 추론 결과의 커서 형식이 유효하지 않습니다.",
                state=TownState.TOWN_MOVE,
                current_zone=current_zone,
                target_zone=target_zone,
                quest_target=quest_target,
                frame_id=frame_id,
                model_sha256=artifact.model_sha256,
                exam_id=artifact.exam_id,
            )
        wasd = _normalize_wasd_actions(pred.get("actions"))
        if wasd is None:
            self._pair = None
            return self._hold(
                "invalid_town_move_actions",
                "마을 이동(town_move) 단계에서는 충돌 없는 WASD 방향 입력만 허용됩니다.",
                state=TownState.TOWN_MOVE,
                current_zone=current_zone,
                target_zone=target_zone,
                quest_target=quest_target,
                frame_id=frame_id,
                model_sha256=artifact.model_sha256,
                exam_id=artifact.exam_id,
            )
        return self._evaluate_pair_and_issue(
            kind="town_move",
            current_zone=current_zone,
            target_zone=target_zone,
            quest_target=quest_target,
            actions=wasd,
            cursor=None,
            target_px=None,
            verified_px=None,
            confidence=float(pred["confidence"]),
            frame_bgr=frame_bgr,
            frame_id=frame_id,
            captured_at=float(captured_at),
            now=float(now),
            obs=obs,
            artifact=artifact,
            next_state=TownState.TOWN_MOVE,
            root=root,
            log_path=log_path,
        )

    def validate(
        self,
        decision: Any,
        *,
        frame_bgr: Any,
        frame_id: int,
        captured_at: float,
        now: float,
        log_path: Path | None = None,
        root: Path | None = None,
        stopped: bool = False,
        fallback_zone: str = "",
    ) -> TownDecision:
        safe_frame_id = frame_id if type(frame_id) is int and frame_id >= 0 else None
        if stopped:
            self.stop("user_stopped")
        if self._stopped or self._state == TownState.STOPPED:
            self._pending = None
            return self._hold(
                self._stop_reason or "user_stopped",
                "사용자 중지 요청으로 실행 직전 재검증을 차단했습니다.",
                state=TownState.STOPPED,
                frame_id=safe_frame_id,
            )
        pending = self._pending
        if (
            not isinstance(decision, TownDecision)
            or not decision.allow
            or not decision.decision_id
            or pending is None
            or pending.decision.decision_id != decision.decision_id
        ):
            return self._hold(
                "decision_unknown_or_consumed",
                "유효하지 않거나 이미 사용된 마을 동작 토큰이어서 실행을 차단했습니다.",
                frame_id=safe_frame_id,
            )
        reval_age = (
            float(now) - float(pending.decision.issued_at or 0.0)
            if _is_finite_number(now) and float(now) > 0.0
            else None
        )
        if (
            reval_age is None
            or reval_age < -self._config.max_future_skew_sec
            or reval_age > self._config.max_reval_age_sec
        ):
            self._pending = None
            return self._hold(
                "decision_expired",
                "확정된 동작의 즉시 재검증 유효 시간이 만료되어 실행을 취소했습니다.",
                current_zone=pending.decision.current_zone,
                target_zone=pending.decision.target_zone,
                quest_target=pending.decision.quest_target,
                frame_id=safe_frame_id,
            )
        ok_frame, frame_reason, frame_diag = self._validate_frame_freshness(
            frame_bgr=frame_bgr,
            frame_id=frame_id,
            captured_at=captured_at,
            now=now,
        )
        if not ok_frame:
            self._pending = None
            return self._hold(frame_reason, frame_diag)
        if pending.decision.frame_id is None or frame_id <= pending.decision.frame_id or float(captured_at) < pending.captured_at:
            return self._hold(
                "revalidation_frame_not_fresh",
                "실행 직전 즉시 재검증에는 확정 프레임 이후 새로 캡처된 프레임이 필요합니다.",
                current_zone=pending.decision.current_zone,
                target_zone=pending.decision.target_zone,
                quest_target=pending.decision.quest_target,
                frame_id=frame_id,
            )

        effective_log_path = log_path if log_path is not None else pending.log_path
        effective_root = root if root is not None else pending.root
        obs, obs_reason, obs_diag = self._read_zone_observation(now=now, log_path=effective_log_path)
        if obs is None:
            fb_z = fallback_zone.strip() if isinstance(fallback_zone, str) else ""
            if (
                self._allow_local_waypoint_fallback
                and self._state != TownState.AWAITING_TRANSITION
                and obs_reason in ("zone_log_missing", "zone_log_stale")
                and fb_z
                and self._is_hub_zone_allowed(fb_z)
            ):
                fb_offset = 0
                if effective_log_path is not None:
                    try:
                        fb_offset = int(Path(effective_log_path).stat().st_size)
                    except OSError:
                        fb_offset = 0
                obs = LogZoneObservation(zone=fb_z, observed_at=float(now), offset=fb_offset)
            else:
                self._pending = None
                return self._hold(obs_reason, obs_diag, frame_id=frame_id)
        if _normalize_ko(obs.zone) != _normalize_ko(pending.decision.current_zone):
            self._pending = None
            return self._hold(
                "unexpected_zone",
                f"재검증 중 구역이 {obs.zone}(으)로 변경되어 실행을 차단했습니다.",
                state=TownState.HOLD_UNEXPECTED_ZONE,
                current_zone=obs.zone,
                target_zone=pending.decision.target_zone,
                frame_id=frame_id,
            )

        goal_pair, goal_reason, goal_diag = self._read_and_validate_goal(
            root=effective_root,
            current_zone=obs.zone,
            now=now,
        )
        local_wp_alt = (
            self._allow_local_waypoint_fallback
            and pending.decision.kind == "waypoint_select"
            and goal_pair is not None
            and bool(pending.decision.target_zone)
            and not is_verified_town(pending.decision.target_zone)
        )
        if goal_pair is None or (
            not local_wp_alt
            and _normalize_ko(goal_pair[0]) != _normalize_ko(pending.decision.target_zone)
        ):
            self._pending = None
            return self._hold(
                goal_reason or "goal_changed",
                goal_diag or "재검증 중 마을 목표가 변경되어 실행을 취소했습니다.",
                current_zone=obs.zone,
                target_zone=pending.decision.target_zone,
                frame_id=frame_id,
            )

        artifact = self._verify_artifact_for_gate()
        if not artifact.ok or not secrets.compare_digest(artifact.model_sha256, pending.decision.model_sha256):
            self._pending = None
            return self._hold(
                artifact.reason or "model_hash_mismatch",
                artifact.diagnostic or "재검증 중 모델 검증 상태가 변경되어 실행을 취소했습니다.",
                current_zone=obs.zone,
                target_zone=pending.decision.target_zone,
                frame_id=frame_id,
            )

        wp_open, visible_panels, extra_prohibited, ui_err, ui_diag = self._inspect_ui(frame_bgr)
        if ui_err:
            self._pending = None
            return self._hold(ui_err, ui_diag, current_zone=obs.zone, target_zone=pending.decision.target_zone, frame_id=frame_id)

        kind = pending.decision.kind
        if kind in ("waypoint_open", "waypoint_select") and float(now) < self._click_lockout_until:
            self._pending = None
            return self._hold(
                "click_lockout",
                "클릭 잠금 시간이 남아 있어 실행 직전 재검증에서 클릭을 차단했습니다.",
                current_zone=obs.zone,
                target_zone=pending.decision.target_zone,
                frame_id=frame_id,
            )

        ok_ui, ui_reason, ui_block_diag = self._check_ui_allowed(
            wp_open=wp_open,
            visible_panels=visible_panels,
            extra_prohibited=extra_prohibited,
            require_waypoint_map=(kind == "waypoint_select"),
        )
        if not ok_ui:
            self._pending = None
            return self._hold(
                ui_reason,
                ui_block_diag,
                current_zone=obs.zone,
                target_zone=pending.decision.target_zone,
                frame_id=frame_id,
            )

        verified_px = pending.decision.verified_px
        if kind == "town_move":
            if _normalize_wasd_actions(list(pending.decision.actions)) is None:
                self._pending = None
                return self._hold("invalid_town_move_actions", "재검증에서 WASD 외 입력이 감지되어 차단했습니다.", frame_id=frame_id)
        elif kind == "waypoint_open":
            if pending.decision.target_px is None:
                self._pending = None
                return self._hold("invalid_cursor", "거점 열기 좌표가 누락되어 차단했습니다.", frame_id=frame_id)
            verified_px, wp_reason, wp_diag = self._verify_waypoint_open_point(frame_bgr, pending.decision.target_px)
            if verified_px is None:
                self._pending = None
                return self._hold(
                    wp_reason,
                    wp_diag,
                    current_zone=obs.zone,
                    target_zone=pending.decision.target_zone,
                    frame_id=frame_id,
                )
        elif kind == "waypoint_select":
            if pending.decision.target_px is None:
                self._pending = None
                return self._hold("invalid_cursor", "거점 선택 좌표가 누락되어 차단했습니다.", frame_id=frame_id)
            verified_px, ocr_reason, ocr_diag = self._verify_waypoint_select_ocr(
                frame_bgr,
                pending.decision.target_px,
                pending.decision.target_zone,
            )
            if verified_px is None:
                self._pending = None
                return self._hold(
                    ocr_reason,
                    ocr_diag,
                    current_zone=obs.zone,
                    target_zone=pending.decision.target_zone,
                    frame_id=frame_id,
                )
        else:
            self._pending = None
            return self._hold("invalid_kind", "알 수 없는 동작 종류여서 실행을 차단했습니다.", frame_id=frame_id)

        pending.validated = True
        pending.log_offset = obs.offset
        pending.log_observed_at = obs.observed_at
        validated_decision = TownDecision(
            allow=True,
            state=pending.decision.state,
            kind=pending.decision.kind,
            actions=pending.decision.actions,
            cursor=pending.decision.cursor,
            target_px=pending.decision.target_px,
            verified_px=verified_px,
            confidence=pending.decision.confidence,
            current_zone=pending.decision.current_zone,
            target_zone=pending.decision.target_zone,
            quest_target=pending.decision.quest_target,
            reason="validated",
            diagnostic=f"실행 직전 즉시 재검증 통과({kind}).",
            primed=False,
            completed=False,
            decision_id=pending.decision.decision_id,
            frame_id=frame_id,
            issued_at=pending.decision.issued_at,
            model_sha256=pending.decision.model_sha256,
            exam_id=pending.decision.exam_id,
        )
        return self._emit(validated_decision)

    def acknowledge(
        self,
        decision: Any,
        *,
        dispatched: bool,
        now: float,
        error: str = "",
        log_path: Path | None = None,
    ) -> TownDecision:
        if self._stopped or self._state == TownState.STOPPED:
            self._pending = None
            return self._hold(
                self._stop_reason or "user_stopped",
                "사용자 중지 상태여서 완료 처리를 정지했습니다.",
                state=TownState.STOPPED,
            )
        pending = self._pending
        if (
            not isinstance(decision, TownDecision)
            or not decision.decision_id
            or pending is None
            or pending.decision.decision_id != decision.decision_id
        ):
            return self._hold(
                "decision_unknown_or_consumed",
                "일치하는 대기 중 동작이 없어 완료 응답을 무시했습니다.",
            )
        if not dispatched:
            self._pending = None
            self._pair = None
            detail = f" ({error})" if error else ""
            return self._hold(
                "dispatch_aborted",
                f"동작 실행이 취소되어 대기 상태로 복귀했습니다.{detail}",
                current_zone=pending.decision.current_zone,
                target_zone=pending.decision.target_zone,
                quest_target=pending.decision.quest_target,
            )
        if not pending.validated:
            return self._hold(
                "revalidation_required",
                "실행 직전 즉시 재검증(validate)을 거치지 않은 동작은 완료 처리할 수 없습니다.",
                current_zone=pending.decision.current_zone,
                target_zone=pending.decision.target_zone,
                quest_target=pending.decision.quest_target,
            )

        self._pending = None
        self._pair = None
        kind = pending.decision.kind
        now_f = float(now) if _is_finite_number(now) else float(pending.decision.issued_at or 0.0)
        if kind == "town_move":
            self._move_steps += 1
            return self._hold(
                "acknowledged",
                f"마을 이동 입력을 기록했습니다. ({self._move_steps}/{self._config.max_move_steps})",
                state=TownState.TOWN_MOVE,
                current_zone=pending.decision.current_zone,
                target_zone=pending.decision.target_zone,
                quest_target=pending.decision.quest_target,
            )
        if kind == "waypoint_open":
            self._waypoint_open_attempts += 1
            self._waypoint_open_dispatched_at = now_f
            self._click_lockout_until = now_f + self._config.click_lockout_sec
            return self._hold(
                "acknowledged",
                "거점 클릭 완료. 순간이동 창이 열릴 때까지 중복 클릭을 잠금 처리했습니다.",
                state=TownState.AWAITING_WAYPOINT_MAP,
                current_zone=pending.decision.current_zone,
                target_zone=pending.decision.target_zone,
                quest_target=pending.decision.quest_target,
            )
        if kind == "waypoint_select":
            effective_log_path = log_path if log_path is not None else pending.log_path
            obs, _, _ = self._read_zone_observation(now=now_f, log_path=effective_log_path)
            baseline_offset = max(pending.log_offset, obs.offset if obs is not None and _normalize_ko(obs.zone) == _normalize_ko(pending.decision.current_zone) else pending.log_offset)
            baseline_ts = max(pending.log_observed_at, obs.observed_at if obs is not None and _normalize_ko(obs.zone) == _normalize_ko(pending.decision.current_zone) else pending.log_observed_at)
            self._waypoint_select_attempts += 1
            self._click_lockout_until = now_f + self._config.select_lockout_sec
            self._transition_started_at = now_f
            self._transition_origin = pending.decision.current_zone
            self._transition_target = pending.decision.target_zone
            self._transition_log_offset = baseline_offset
            self._transition_log_ts = baseline_ts
            try:
                self._transition_log_path = Path(effective_log_path) if effective_log_path is not None else self._log_path
            except (TypeError, ValueError):
                self._transition_log_path = self._log_path
            return self._hold(
                "acknowledged",
                f"거점 선택 클릭 완료. 실제 구역 로그에서 목적지({pending.decision.target_zone}) 전환이 확인될 때까지 추가 입력을 차단합니다.",
                state=TownState.AWAITING_TRANSITION,
                current_zone=pending.decision.current_zone,
                target_zone=pending.decision.target_zone,
                quest_target=pending.decision.quest_target,
            )
        return self._hold("invalid_kind", "알 수 없는 동작 종류입니다.")
