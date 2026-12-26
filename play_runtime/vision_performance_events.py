from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from .vision_meta_rl import META_AXES

SCHEMA_VERSION = 1
PERF_DIR_NAME = "vision_performance"
EVENTS_FILE_NAME = "events.jsonl"
DEFAULT_EVAL_INTERVAL_SEC = 60.0
EXIT_TRIAL_TIMEOUT_SEC = 15.0
MOVE_TRIAL_TIMEOUT_SEC = 10.0
COMBAT_TRIAL_TIMEOUT_SEC = 6.0
DODGE_TRIAL_TIMEOUT_SEC = 2.5
MIN_XP_GAIN_DELTA = 0.004
MAX_XP_GAIN_DELTA = 0.25

_PURE_MOVE_ORDER: Tuple[str, ...] = ("up", "down", "left", "right")
_PURE_MOVE_TOKENS: frozenset[str] = frozenset(_PURE_MOVE_ORDER)
_MOVE_INTERRUPTED_REASONS: frozenset[str] = frozenset(
    {"combat_evade_neutral", "completed_return_neutral"}
)
_MOVE_CONTINUING_REASONS: frozenset[str] = frozenset(
    {"frontier_advancing", "first_frame_baseline", "blocked_stuck"}
)

META_AXIS_SET = frozenset(META_AXES)
VALID_OUTCOMES = frozenset({"pending", "success", "failure", "unknown"})
FINAL_OUTCOMES = frozenset({"success", "failure", "unknown"})

SUCCESS_EVIDENCE_BY_AXIS: Dict[str, frozenset[str]] = {
    "route_rl": frozenset({"frontier", "distance", "exit"}),
    "combat_rl": frozenset({"kill", "evade"}),
    "atlas_loop_rl": frozenset({"quest", "map_clear"}),
    "trade_craft_rl": frozenset({"settled", "crafted"}),
    "build_research_rl": frozenset({"upgrade"}),
}

FAILURE_EVIDENCE: frozenset[str] = frozenset(
    {"death", "timeout", "stuck", "loss", "regression"}
)

ALLOWED_UNKNOWN_EVIDENCE: frozenset[str] = frozenset(
    {"unconfirmed", "session_end", "interrupted"}
)

TRADE_CRAFT_SUBSTANTIVE_ACTIONS: Dict[str, Tuple[str, str]] = {
    "list_on_angie_market": ("trade_completed", "settled"),
    "search_trade_upgrade": ("trade_completed", "settled"),
    "craft_upgrade_or_profit": ("craft_completed", "crafted"),
}

TRADE_CRAFT_SUBSTANTIVE_STEPS: frozenset[str] = frozenset(
    {
        "confirm_trade_listing",
        "submit_trade_listing",
        "list_item_confirm",
        "confirm_trade_purchase",
        "accept_trade",
        "execute_trade",
        "apply_craft_currency",
        "confirm_craft",
        "execute_craft",
    }
)

BUILD_RESEARCH_SUBSTANTIVE_ACTIONS: Dict[str, str] = {
    "invest_offense_passive": "passive_allocated",
    "invest_defense_passive": "passive_allocated",
    "refund_and_respec": "passive_allocated",
    "tune_weapon_set_split": "build_equipped",
}

BUILD_RESEARCH_SUBSTANTIVE_STEPS: frozenset[str] = frozenset(
    {
        "allocate_passive_node",
        "confirm_passive_allocation",
        "commit_passive_tree",
        "refund_passive_node",
        "confirm_passive_respec",
        "equip_bow_upgrade",
        "equip_build_item",
        "confirm_weapon_set_equip",
        "commit_weapon_set_split",
    }
)

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_:-]{0,127}$")
_BLOCKED_FRAGMENTS = (
    "data:image",
    "base64",
    "bearer",
    "password",
    "passwd",
    "secret",
    "cookie",
    "api_key",
    "apikey",
    "authorization",
    "kakaoclient",
    "client.txt",
    ":\\",
    "/users/",
    "\\users\\",
)


def events_path(root: Path | str) -> Path:
    return Path(root) / PERF_DIR_NAME / EVENTS_FILE_NAME


def _has_blocked_fragment(text: str) -> bool:
    low = text.lower()
    return any(term in low for term in _BLOCKED_FRAGMENTS)


def _normalize_text(value: Any, default: str) -> str:
    if not isinstance(value, str):
        return default
    cleaned = " ".join(value.strip().lower().split())
    return cleaned if cleaned else default


def _sanitize_id(value: Any, *, prefix: str) -> str:
    if isinstance(value, str):
        text = value.strip()
        if _ID_RE.fullmatch(text) and not _has_blocked_fragment(text):
            return text
    raw = str(value if value is not None else "")
    digest = hashlib.sha256(f"{prefix}:{raw}".encode("utf-8", errors="ignore")).hexdigest()[:16]
    return f"{prefix}_{digest}"


def stable_condition_hash(
    *,
    difficulty: str = "standard",
    task: str = "general",
    area: str = "unknown",
) -> str:
    payload = json.dumps(
        {
            "area": _normalize_text(area, "unknown"),
            "difficulty": _normalize_text(difficulty, "standard"),
            "task": _normalize_text(task, "general"),
        },
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"cond_{hashlib.sha256(payload).hexdigest()[:16]}"


def stable_policy_id(
    *,
    model_id: str = "",
    policy_fingerprint: str = "",
    explicit_policy_id: Optional[str] = None,
) -> str:
    if isinstance(explicit_policy_id, str):
        cand = explicit_policy_id.strip()
        if _ID_RE.fullmatch(cand) and not _has_blocked_fragment(cand):
            return cand
    payload = json.dumps(
        {
            "model_id": _normalize_text(model_id, "default"),
            "policy_fingerprint": _normalize_text(policy_fingerprint, "default"),
        },
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"pol_{hashlib.sha256(payload).hexdigest()[:16]}"


def make_evidence_id(*parts: Any) -> str:
    raw = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(raw.encode("utf-8", errors="ignore")).hexdigest()[:24]
    return f"ev_{digest}"


def normalize_outcome_and_evidence(axis: str, outcome: str, evidence: Any) -> Tuple[str, str]:
    if axis not in META_AXIS_SET:
        raise ValueError("invalid axis")
    if outcome == "pending":
        return "pending", "opportunity"
    ev = evidence.strip().lower() if isinstance(evidence, str) else ""
    if _has_blocked_fragment(ev):
        return "unknown", "unconfirmed"
    if outcome == "success":
        if ev in SUCCESS_EVIDENCE_BY_AXIS[axis]:
            return "success", ev
        return "unknown", "unconfirmed"
    if outcome == "failure":
        if ev in FAILURE_EVIDENCE:
            return "failure", ev
        return "unknown", "unconfirmed"
    if ev in ALLOWED_UNKNOWN_EVIDENCE:
        return "unknown", ev
    return "unknown", "unconfirmed"


def _load_default_evaluator() -> Optional[Callable[[Path], Any]]:
    try:
        mod = importlib.import_module(".vision_performance_exam", __package__)
    except Exception:
        return None
    fn = getattr(mod, "evaluate", None)
    return fn if callable(fn) else None


def _is_finite_ts(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value)) and float(value) >= 0.0


def _is_valid_xp(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value)) and 0.0 <= float(value) <= 1.0


def _is_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value))


def _is_valid_external_event_id(value: Any) -> bool:
    if type(value) is not str:
        return False
    text = value.strip()
    return bool(text) and len(value) <= 256 and not _has_blocked_fragment(text)


def normalize_pure_move_direction(direction: Any) -> Optional[str]:
    if type(direction) is str:
        raw_parts = direction.split("+")
    elif isinstance(direction, (list, tuple)):
        if not direction:
            return None
        raw_parts = list(direction)
    else:
        return None
    tokens: List[str] = []
    seen: set[str] = set()
    for part in raw_parts:
        if type(part) is not str:
            return None
        tok = part.strip().lower()
        if tok.startswith("move_"):
            tok = tok[5:]
        if tok not in _PURE_MOVE_TOKENS or tok in seen:
            return None
        seen.add(tok)
        tokens.append(tok)
    if not tokens:
        return None
    if ("up" in seen and "down" in seen) or ("left" in seen and "right" in seen):
        return None
    ordered = [tok for tok in _PURE_MOVE_ORDER if tok in seen]
    return "+".join(ordered)


_ACTIVE_MAP_STATES = frozenset({"entering_map", "hunting_in_map", "return_to_hideout"})
_HUB_AXES = frozenset({"trade_craft_rl", "build_research_rl"})


def _canon_weight_scalar(value: Any) -> float:
    try:
        f = float(value)
    except Exception:
        return 0.0
    if not math.isfinite(f):
        return 0.0
    r = round(f, 6)
    return 0.0 if r == 0.0 else r


def _canon_weight_vector(seq: Any) -> Optional[List[float]]:
    if seq is None or isinstance(seq, (str, bytes, dict)):
        return None
    try:
        return [_canon_weight_scalar(x) for x in seq]
    except Exception:
        return None


def _canon_weight_matrix(mat: Any) -> Optional[List[List[float]]]:
    if mat is None or isinstance(mat, (str, bytes, dict)):
        return None
    try:
        rows: List[List[float]] = []
        for row in mat:
            vec = _canon_weight_vector(row)
            if vec is None:
                return None
            rows.append(vec)
        return rows
    except Exception:
        return None


def _safe_snapshot_dict(runtime: Any) -> Dict[str, Any]:
    if runtime is None:
        return {}
    if isinstance(runtime, dict):
        return runtime
    snap_fn = getattr(runtime, "snapshot", None)
    if callable(snap_fn):
        try:
            res = snap_fn()
            if isinstance(res, dict):
                return res
        except Exception:
            return {}
    return {}


def _move_policy_fingerprint(runtime: Any) -> str:
    if runtime is None:
        return ""
    weights = _canon_weight_matrix(getattr(runtime, "weights", None))
    bias = _canon_weight_vector(getattr(runtime, "bias", None))
    critic_w = _canon_weight_vector(getattr(runtime, "critic_w", None))
    if weights is not None and bias is not None and critic_w is not None:
        critic_b_raw = getattr(runtime, "critic_b", 0.0)
        payload = json.dumps(
            {
                "bias": bias,
                "critic_b": _canon_weight_scalar(0.0 if critic_b_raw is None else critic_b_raw),
                "critic_w": critic_w,
                "weights": weights,
            },
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]
    return str(_safe_snapshot_dict(runtime).get("policy_id") or "")


def _exit_policy_fingerprint(runtime: Any) -> str:
    if runtime is None:
        return ""
    w_mat = _canon_weight_matrix(getattr(runtime, "W", None))
    b_vec = _canon_weight_vector(getattr(runtime, "b", None))
    v_vec = _canon_weight_vector(getattr(runtime, "V", None))
    vb_raw = getattr(runtime, "vb", None)
    if w_mat is not None and b_vec is not None and v_vec is not None and vb_raw is not None:
        payload = json.dumps(
            {
                "V": v_vec,
                "W": w_mat,
                "b": b_vec,
                "vb": _canon_weight_scalar(vb_raw),
            },
            sort_keys=True,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:16]
    return str(_safe_snapshot_dict(runtime).get("policy_id") or "")


def _extract_positive_int(value: Any) -> Optional[int]:
    if type(value) is int and value > 0:
        return value
    return None


def _resolve_condition_context_payload(
    raw_ctx: Any,
    *,
    axis: str,
    is_map_trial: bool,
    session_id: str,
    policy_id: str,
) -> Dict[str, str]:
    if axis in _HUB_AXES:
        return {"difficulty": "hub", "scenario": "hub"}
    ctx = _safe_snapshot_dict(raw_ctx)
    state = _normalize_text(ctx.get("state"), "")
    last_reason = _normalize_text(ctx.get("last_reason"), "")
    explicit_scenario = _normalize_text(ctx.get("scenario"), "")
    explicit_active_map = ctx.get("active_map") if type(ctx.get("active_map")) is bool else None
    if explicit_active_map is not None:
        is_atlas_map = bool(explicit_active_map or is_map_trial)
    elif explicit_scenario == "atlas_map":
        is_atlas_map = True
    elif explicit_scenario in ("non_map", "field", "campaign", "hub"):
        is_atlas_map = bool(is_map_trial)
    else:
        atlas_state_active = (state in _ACTIVE_MAP_STATES) and (last_reason != "direct_field_start")
        is_atlas_map = bool(atlas_state_active or is_map_trial)
    if is_atlas_map:
        tier = _extract_positive_int(ctx.get("current_tier"))
        if tier is not None:
            return {"difficulty": f"tier_{tier}", "scenario": "atlas_map"}
        cycle_id = _extract_positive_int(ctx.get("cycle_id")) or 0
        return {
            "difficulty": "unknown",
            "scenario": "atlas_map",
            "scope": f"{session_id}:{policy_id}:{cycle_id}",
        }
    return {"difficulty": "non_map", "scenario": "non_map"}


def _combine_condition_with_context(base_condition: str, context_payload: Dict[str, str]) -> str:
    payload = json.dumps(
        {
            "base": base_condition,
            "ctx": context_payload,
        },
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"cond_{hashlib.sha256(payload).hexdigest()[:16]}"


class VisionPerformanceEventCollector:
    @staticmethod
    def build_policy_fingerprint(
        *,
        axis_runtimes: Any = (),
        move_runtime: Any = None,
        exit_runtime: Any = None,
    ) -> str:
        parts = [str(_safe_snapshot_dict(rt).get("policy_id") or "") for rt in axis_runtimes]
        parts.append(f"move:{_move_policy_fingerprint(move_runtime)}")
        parts.append(f"exit:{_exit_policy_fingerprint(exit_runtime)}")
        return hashlib.sha256("|".join(parts).encode("utf-8", errors="ignore")).hexdigest()[:16]

    def __init__(
        self,
        root: Path | str,
        *,
        session_id: str,
        pure_vision_ai: bool = True,
        active: bool = True,
        model_id: str = "",
        policy_fingerprint: str = "",
        policy_id: Optional[str] = None,
        condition_context: Optional[Any] = None,
        evaluate_fn: Optional[Callable[[Path], Any]] = None,
        eval_interval_sec: float = DEFAULT_EVAL_INTERVAL_SEC,
        clock: Optional[Callable[[], float]] = None,
        mono_clock: Optional[Callable[[], float]] = None,
    ) -> None:
        self.root = Path(root)
        self.path = events_path(self.root)
        self.session_id = _sanitize_id(session_id, prefix="sess")
        self.enabled = bool(active and pure_vision_ai)
        self.policy_id = stable_policy_id(
            model_id=model_id,
            policy_fingerprint=policy_fingerprint,
            explicit_policy_id=policy_id,
        )
        self._condition_context = condition_context
        self._evaluate_fn = evaluate_fn
        self._eval_interval_sec = max(60.0, float(eval_interval_sec))
        self._clock = clock if callable(clock) else time.time
        self._mono_clock = mono_clock if callable(mono_clock) else time.monotonic
        self._lock = threading.Lock()
        self._eval_lock = threading.Lock()
        self._seen_evidence_ids: set[str] = set()
        self._known_trials: set[str] = set()
        self._finalized_trials: set[str] = set()
        self._pending_trials: Dict[str, Dict[str, Any]] = {}
        self._active_exit_trial_id: Optional[str] = None
        self._active_move_trial_id: Optional[str] = None
        self._active_combat_trial_id: Optional[str] = None
        self._active_map_trial_id: Optional[str] = None
        self._quest_trials: Dict[str, str] = {}
        self._active_trade_craft_trials: Dict[str, str] = {}
        self._active_build_research_trials: Dict[str, str] = {}
        self._seen_action_ids: set[str] = set()
        self._xp_high_water: Optional[float] = None
        self._move_discovery_high_water: Optional[int] = None
        self._trial_seq = 0
        self._verified_terminal_seq = 0
        self._verified_terminal_queue: List[Tuple[int, Dict[str, Any]]] = []
        self._write_gen = 0
        self._dirty = False
        self._last_eval_mono = float(self._mono_clock())
        self._eval_running = False
        self._eval_thread: Optional[threading.Thread] = None
        if self.enabled:
            self._preload_existing()

    def _preload_existing(self) -> None:
        try:
            if not self.path.exists() or self.path.is_symlink() or not self.path.is_file():
                return
            for raw in self.path.read_bytes().splitlines():
                if not raw:
                    continue
                try:
                    row = json.loads(raw.decode("utf-8"))
                except Exception:
                    continue
                if not isinstance(row, dict) or row.get("version") != SCHEMA_VERSION:
                    continue
                ev_id = row.get("evidence_id")
                if isinstance(ev_id, str) and ev_id:
                    self._seen_evidence_ids.add(ev_id)
                tid = row.get("trial_id")
                sid = row.get("session_id")
                if isinstance(tid, str) and tid and sid == self.session_id:
                    self._known_trials.add(tid)
                    if row.get("outcome") in FINAL_OUTCOMES:
                        self._finalized_trials.add(tid)
        except Exception:
            return

    def _now_ts(self, ts: Optional[float]) -> float:
        val = self._clock() if ts is None else ts
        if not _is_finite_ts(val):
            return round(float(time.time()), 6)
        return round(float(val), 6)

    def _now_mono(self, mono: Optional[float]) -> float:
        val = self._mono_clock() if mono is None else mono
        if type(val) not in (int, float) or not math.isfinite(float(val)):
            return float(time.monotonic())
        return float(val)

    def _next_trial_id(self, prefix: str, key: Optional[str] = None) -> str:
        if key:
            return _sanitize_id(f"{prefix}_{hashlib.sha256(f'{self.session_id}:{prefix}:{key}'.encode('utf-8')).hexdigest()[:16]}", prefix=prefix)
        self._trial_seq += 1
        return _sanitize_id(f"{prefix}_{self._trial_seq:06d}", prefix=prefix)

    def _append_row_locked(self, row: Dict[str, Any]) -> bool:
        try:
            perf_dir = self.path.parent
            if perf_dir.is_symlink():
                return False
            perf_dir.mkdir(parents=True, exist_ok=True)
            if self.path.is_symlink():
                return False
            line = json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8") + b"\n"
            with self.path.open("ab") as handle:
                handle.write(line)
                handle.flush()
            self._seen_evidence_ids.add(row["evidence_id"])
            self._write_gen += 1
            self._dirty = True
            return True
        except Exception:
            return False

    def open_trial(
        self,
        *,
        axis: str,
        condition: str,
        trial_id: Optional[str] = None,
        evidence_id: Optional[str] = None,
        policy_id: Optional[str] = None,
        ts: Optional[float] = None,
        mono: Optional[float] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self.enabled or axis not in META_AXIS_SET:
            return None
        try:
            raw_ctx = None
            ctx_failed = False
            if self._condition_context is not None:
                try:
                    raw_ctx = self._condition_context() if callable(self._condition_context) else self._condition_context
                except Exception:
                    ctx_failed = True
            with self._lock:
                tid = _sanitize_id(trial_id, prefix="trial") if trial_id else self._next_trial_id(axis)
                if tid in self._pending_trials or tid in self._finalized_trials or tid in self._known_trials:
                    return None
                cond = _sanitize_id(condition, prefix="cond")
                pol = stable_policy_id(explicit_policy_id=policy_id) if policy_id else self.policy_id
                if self._condition_context is not None:
                    if ctx_failed:
                        ctx_payload = {
                            "difficulty": "unknown",
                            "scenario": "unknown",
                            "scope": f"{self.session_id}:{pol}:err",
                        }
                    else:
                        is_map_trial = (self._active_map_trial_id is not None) or (
                            axis == "atlas_loop_rl" and tid.startswith("map_")
                        )
                        ctx_payload = _resolve_condition_context_payload(
                            raw_ctx,
                            axis=axis,
                            is_map_trial=is_map_trial,
                            session_id=self.session_id,
                            policy_id=pol,
                        )
                    cond = _combine_condition_with_context(cond, ctx_payload)
                ev_id = (
                    _sanitize_id(evidence_id, prefix="ev")
                    if evidence_id
                    else make_evidence_id(self.session_id, axis, tid, "pending")
                )
                if ev_id in self._seen_evidence_ids:
                    return None
                row_ts = self._now_ts(ts)
                row = {
                    "version": SCHEMA_VERSION,
                    "axis": axis,
                    "session_id": self.session_id,
                    "trial_id": tid,
                    "evidence_id": ev_id,
                    "condition": cond,
                    "policy_id": pol,
                    "ts": row_ts,
                    "outcome": "pending",
                    "evidence": "opportunity",
                }
                if not self._append_row_locked(row):
                    return None
                self._known_trials.add(tid)
                self._pending_trials[tid] = {
                    "axis": axis,
                    "condition": cond,
                    "policy_id": pol,
                    "pending_ts": row_ts,
                    "started_mono": self._now_mono(mono),
                    "meta": dict(meta) if isinstance(meta, dict) else {},
                }
                return dict(row)
        except Exception:
            return None

    def finalize_trial(
        self,
        *,
        trial_id: str,
        outcome: str,
        evidence: str,
        evidence_id: str,
        ts: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self.enabled or not isinstance(trial_id, str) or not trial_id.strip():
            return None
        try:
            with self._lock:
                tid = trial_id.strip()
                pending = self._pending_trials.get(tid)
                if pending is None or tid in self._finalized_trials:
                    return None
                if not isinstance(evidence_id, str) or not evidence_id.strip():
                    return None
                ev_id = _sanitize_id(evidence_id, prefix="ev")
                if ev_id in self._seen_evidence_ids:
                    return None
                axis = pending["axis"]
                norm_outcome, norm_evidence = normalize_outcome_and_evidence(axis, outcome, evidence)
                if norm_outcome == "pending":
                    return None
                row_ts = max(self._now_ts(ts), float(pending["pending_ts"]))
                row = {
                    "version": SCHEMA_VERSION,
                    "axis": axis,
                    "session_id": self.session_id,
                    "trial_id": tid,
                    "evidence_id": ev_id,
                    "condition": pending["condition"],
                    "policy_id": pending["policy_id"],
                    "ts": row_ts,
                    "outcome": norm_outcome,
                    "evidence": norm_evidence,
                }
                if not self._append_row_locked(row):
                    return None
                self._pending_trials.pop(tid, None)
                self._finalized_trials.add(tid)
                if norm_outcome in ("success", "failure"):
                    self._verified_terminal_seq += 1
                    self._verified_terminal_queue.append((self._verified_terminal_seq, dict(row)))
                    if len(self._verified_terminal_queue) > 256:
                        del self._verified_terminal_queue[:-256]
                if self._active_exit_trial_id == tid:
                    self._active_exit_trial_id = None
                if self._active_move_trial_id == tid:
                    self._active_move_trial_id = None
                if self._active_combat_trial_id == tid:
                    self._active_combat_trial_id = None
                if self._active_map_trial_id == tid:
                    self._active_map_trial_id = None
                meta = pending.get("meta")
                if isinstance(meta, dict):
                    act_id = meta.get("action_id")
                    if isinstance(act_id, str):
                        if axis == "trade_craft_rl" and self._active_trade_craft_trials.get(act_id) == tid:
                            self._active_trade_craft_trials.pop(act_id, None)
                        elif axis == "build_research_rl" and self._active_build_research_trials.get(act_id) == tid:
                            self._active_build_research_trials.pop(act_id, None)
                return dict(row)
        except Exception:
            return None

    def note_exit_attempt_acked(
        self,
        *,
        from_zone_key: str,
        from_zone_kind: str,
        difficulty: str = "standard",
        task: str = "field_play",
        attempt_key: Optional[str] = None,
        ts: Optional[float] = None,
        mono: Optional[float] = None,
    ) -> Optional[str]:
        if not self.enabled:
            return None
        if str(from_zone_kind or "").strip().lower() not in ("field", "combat"):
            return None
        if self._active_exit_trial_id is not None:
            return None
        cond = stable_condition_hash(difficulty=difficulty, task=task, area=from_zone_key)
        tid = self._next_trial_id("exit", attempt_key)
        opened = self.open_trial(
            axis="route_rl",
            condition=cond,
            trial_id=tid,
            ts=ts,
            mono=mono,
            meta={
                "from_zone_key": _normalize_text(from_zone_key, "unknown"),
                "from_zone_kind": _normalize_text(from_zone_kind, "unknown"),
                "timeout_sec": EXIT_TRIAL_TIMEOUT_SEC,
            },
        )
        if opened is None:
            return None
        self._active_exit_trial_id = opened["trial_id"]
        return opened["trial_id"]

    def observe_zone_state(
        self,
        *,
        zone_key: str,
        zone_kind: str,
        trusted_transition: bool,
        deaths_delta: int = 0,
        transition_seq: Optional[int] = None,
        ts: Optional[float] = None,
        mono: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        if not self.enabled:
            return []
        emitted: List[Dict[str, Any]] = []
        now_m = self._now_mono(mono)
        z_key = _normalize_text(zone_key, "unknown")
        z_kind = _normalize_text(zone_kind, "unknown")
        deaths = int(deaths_delta) if type(deaths_delta) is int and deaths_delta > 0 else 0

        exit_tid = self._active_exit_trial_id
        if exit_tid is not None:
            pending = self._pending_trials.get(exit_tid)
            if pending is None:
                self._active_exit_trial_id = None
            else:
                meta = pending["meta"]
                elapsed = now_m - float(pending["started_mono"])
                if deaths > 0:
                    row = self.finalize_trial(
                        trial_id=exit_tid,
                        outcome="failure",
                        evidence="death",
                        evidence_id=make_evidence_id(self.session_id, exit_tid, "death", deaths),
                        ts=ts,
                    )
                    if row is not None:
                        emitted.append(row)
                elif (
                    trusted_transition is True
                    and z_kind != "unknown"
                    and (z_key != meta.get("from_zone_key") or z_kind != meta.get("from_zone_kind"))
                ):
                    row = self.finalize_trial(
                        trial_id=exit_tid,
                        outcome="success",
                        evidence="exit",
                        evidence_id=make_evidence_id(
                            self.session_id,
                            exit_tid,
                            "exit",
                            meta.get("from_zone_key"),
                            z_key,
                            transition_seq if transition_seq is not None else 0,
                        ),
                        ts=ts,
                    )
                    if row is not None:
                        emitted.append(row)
                elif elapsed >= float(meta.get("timeout_sec", EXIT_TRIAL_TIMEOUT_SEC)):
                    row = self.finalize_trial(
                        trial_id=exit_tid,
                        outcome="failure",
                        evidence="timeout",
                        evidence_id=make_evidence_id(self.session_id, exit_tid, "timeout"),
                        ts=ts,
                    )
                    if row is not None:
                        emitted.append(row)

        move_tid = self._active_move_trial_id
        if move_tid is not None:
            pending_move = self._pending_trials.get(move_tid)
            if pending_move is None:
                self._active_move_trial_id = None
            else:
                move_meta = pending_move["meta"]
                move_elapsed = now_m - float(pending_move["started_mono"])
                move_zone_mismatch = (
                    z_kind not in ("field", "combat")
                    or (
                        trusted_transition is True
                        and (
                            z_key != move_meta.get("zone_key")
                            or z_kind != move_meta.get("zone_kind")
                        )
                    )
                    or (
                        z_key != "unknown"
                        and move_meta.get("zone_key") not in (None, "unknown")
                        and z_key != move_meta.get("zone_key")
                    )
                )
                if deaths > 0 or move_zone_mismatch:
                    move_row = self.finalize_trial(
                        trial_id=move_tid,
                        outcome="unknown",
                        evidence="interrupted",
                        evidence_id=make_evidence_id(
                            self.session_id,
                            move_tid,
                            "interrupted",
                            "zone_state",
                            z_key,
                            transition_seq if transition_seq is not None else 0,
                            deaths,
                        ),
                        ts=ts,
                    )
                    if move_row is not None:
                        emitted.append(move_row)
                elif move_elapsed >= float(move_meta.get("timeout_sec", MOVE_TRIAL_TIMEOUT_SEC)):
                    move_row = self.finalize_trial(
                        trial_id=move_tid,
                        outcome="unknown",
                        evidence="unconfirmed",
                        evidence_id=make_evidence_id(self.session_id, move_tid, "unconfirmed", "timeout"),
                        ts=ts,
                    )
                    if move_row is not None:
                        emitted.append(move_row)

        map_tid = self._active_map_trial_id
        if map_tid is not None and (deaths > 0 or (trusted_transition is True and z_kind in ("hideout", "town", "hub"))):
            map_row = self.observe_map_run_state(
                zone_key=zone_key,
                zone_kind=zone_kind,
                map_clear_verified=False,
                deaths_delta=deaths,
                ts=ts,
                mono=now_m,
            )
            if map_row is not None:
                emitted.append(map_row)

        return emitted

    def note_move_action_acked(
        self,
        *,
        direction: Any,
        zone_key: str,
        zone_kind: str,
        novelty_discoveries: int,
        worker_action: str = "vision_hold",
        attack: Any = "",
        acked: bool = True,
        fresh: bool = True,
        vetoed: bool = False,
        dropped: bool = False,
        redirected: bool = False,
        combat_engaged: bool = False,
        interrupted: bool = False,
        reloaded: bool = False,
        difficulty: str = "standard",
        attempt_key: Optional[str] = None,
        ts: Optional[float] = None,
        mono: Optional[float] = None,
    ) -> Optional[str]:
        if not self.enabled:
            return None
        if acked is not True or fresh is not True:
            return None
        if vetoed or dropped or redirected or combat_engaged or interrupted or reloaded:
            return None
        if str(worker_action or "").strip().lower() != "vision_hold":
            return None
        if attack not in (None, ""):
            return None
        norm_dir = normalize_pure_move_direction(direction)
        if norm_dir is None:
            return None
        z_kind = _normalize_text(zone_kind, "unknown")
        if z_kind not in ("field", "combat"):
            return None
        if type(novelty_discoveries) is not int or novelty_discoveries < 0:
            return None
        if self._active_move_trial_id is not None:
            return None
        cond = stable_condition_hash(difficulty=difficulty, task="explore", area=zone_key)
        tid = self._next_trial_id("move", attempt_key)
        opened = self.open_trial(
            axis="route_rl",
            condition=cond,
            trial_id=tid,
            ts=ts,
            mono=mono,
            meta={
                "direction": norm_dir,
                "zone_key": _normalize_text(zone_key, "unknown"),
                "zone_kind": z_kind,
                "start_discoveries": int(novelty_discoveries),
                "timeout_sec": MOVE_TRIAL_TIMEOUT_SEC,
            },
        )
        if opened is None:
            return None
        self._active_move_trial_id = opened["trial_id"]
        return opened["trial_id"]

    def observe_move_outcome(
        self,
        *,
        zone_key: str,
        zone_kind: str,
        outcome_observed: bool,
        reward_reason: Optional[str],
        novelty_discoveries: int,
        combat_engaged: bool = False,
        map_completed: bool = False,
        interrupted: bool = False,
        reloaded: bool = False,
        zone_changed: bool = False,
        deaths_delta: int = 0,
        evidence_key: Optional[str] = None,
        ts: Optional[float] = None,
        mono: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        tid = self._active_move_trial_id
        if tid is None:
            return None
        pending = self._pending_trials.get(tid)
        if pending is None:
            self._active_move_trial_id = None
            return None

        meta = pending["meta"]
        now_m = self._now_mono(mono)
        elapsed = now_m - float(pending["started_mono"])
        z_key = _normalize_text(zone_key, "unknown")
        z_kind = _normalize_text(zone_kind, "unknown")
        reason = _normalize_text(reward_reason, "")
        deaths = int(deaths_delta) if type(deaths_delta) is int and deaths_delta > 0 else 0
        same_zone = (
            z_kind in ("field", "combat")
            and zone_changed is not True
            and z_key == meta.get("zone_key")
        )

        if (
            interrupted is True
            or reloaded is True
            or combat_engaged is True
            or map_completed is True
            or deaths > 0
            or not same_zone
            or reason in _MOVE_INTERRUPTED_REASONS
        ):
            return self.finalize_trial(
                trial_id=tid,
                outcome="unknown",
                evidence="interrupted",
                evidence_id=make_evidence_id(
                    self.session_id,
                    tid,
                    "interrupted",
                    z_key,
                    reason or "interrupt",
                ),
                ts=ts,
            )

        if outcome_observed is True:
            if reason == "verified_progress":
                start_disc = int(meta.get("start_discoveries", 0))
                baseline_disc = (
                    max(start_disc, self._move_discovery_high_water)
                    if self._move_discovery_high_water is not None
                    else start_disc
                )
                if type(novelty_discoveries) is int and novelty_discoveries > baseline_disc:
                    if _is_valid_external_event_id(evidence_key):
                        ev_id = make_evidence_id(
                            self.session_id,
                            "route_explore_frontier",
                            evidence_key.strip(),
                        )
                    else:
                        ev_id = make_evidence_id(
                            self.session_id,
                            "route_explore_frontier",
                            meta.get("zone_key"),
                            int(novelty_discoveries),
                        )
                    row = self.finalize_trial(
                        trial_id=tid,
                        outcome="success",
                        evidence="frontier",
                        evidence_id=ev_id,
                        ts=ts,
                    )
                    if row is not None:
                        self._move_discovery_high_water = int(novelty_discoveries)
                    return row
                return self.finalize_trial(
                    trial_id=tid,
                    outcome="unknown",
                    evidence="unconfirmed",
                    evidence_id=make_evidence_id(
                        self.session_id,
                        tid,
                        "unconfirmed",
                        "no_discovery_delta",
                    ),
                    ts=ts,
                )
            if reason == "repeated_blocked_stuck":
                if _is_valid_external_event_id(evidence_key):
                    ev_id = make_evidence_id(
                        self.session_id,
                        "route_explore_stuck",
                        evidence_key.strip(),
                    )
                else:
                    ev_id = make_evidence_id(self.session_id, tid, "stuck")
                return self.finalize_trial(
                    trial_id=tid,
                    outcome="failure",
                    evidence="stuck",
                    evidence_id=ev_id,
                    ts=ts,
                )
            if reason not in _MOVE_CONTINUING_REASONS:
                return self.finalize_trial(
                    trial_id=tid,
                    outcome="unknown",
                    evidence="unconfirmed",
                    evidence_id=make_evidence_id(
                        self.session_id,
                        tid,
                        "unconfirmed",
                        reason or "insufficient",
                    ),
                    ts=ts,
                )

        if elapsed >= float(meta.get("timeout_sec", MOVE_TRIAL_TIMEOUT_SEC)):
            return self.finalize_trial(
                trial_id=tid,
                outcome="unknown",
                evidence="unconfirmed",
                evidence_id=make_evidence_id(self.session_id, tid, "unconfirmed", "timeout"),
                ts=ts,
            )
        return None

    def note_combat_action_acked(
        self,
        *,
        action: str,
        zone_key: str,
        zone_kind: str,
        target_xy: Optional[Tuple[float, float]],
        had_target: bool,
        had_healthbar: bool,
        enemy_count: int,
        hp_ratio: float,
        xp_fill: Optional[float],
        difficulty: str = "standard",
        task: str = "field_play",
        attempt_key: Optional[str] = None,
        ts: Optional[float] = None,
        mono: Optional[float] = None,
    ) -> Optional[str]:
        if not self.enabled:
            return None
        if str(zone_kind or "").strip().lower() not in ("field", "combat"):
            return None
        if not had_target or int(enemy_count) <= 0:
            return None
        if self._active_combat_trial_id is not None:
            return None
        act = str(action or "").strip()
        if not act:
            return None
        cond = stable_condition_hash(difficulty=difficulty, task=task, area=zone_key)
        tid = self._next_trial_id("combat", attempt_key)
        txy = (
            (float(target_xy[0]), float(target_xy[1]))
            if isinstance(target_xy, (list, tuple)) and len(target_xy) == 2
            else None
        )
        opened = self.open_trial(
            axis="combat_rl",
            condition=cond,
            trial_id=tid,
            ts=ts,
            mono=mono,
            meta={
                "action": act,
                "zone_key": _normalize_text(zone_key, "unknown"),
                "target_xy": txy,
                "had_healthbar": bool(had_healthbar),
                "start_enemy_count": int(enemy_count),
                "start_hp": float(hp_ratio) if type(hp_ratio) in (int, float) and math.isfinite(float(hp_ratio)) else 1.0,
                "start_xp": float(xp_fill) if _is_valid_xp(xp_fill) else None,
                "timeout_sec": DODGE_TRIAL_TIMEOUT_SEC if act == "dodge_evade" else COMBAT_TRIAL_TIMEOUT_SEC,
            },
        )
        if opened is None:
            return None
        self._active_combat_trial_id = opened["trial_id"]
        return opened["trial_id"]

    def observe_combat_state(
        self,
        *,
        zone_key: str,
        zone_kind: str,
        enemy_count: int,
        healthbar_count: int,
        target_xy: Optional[Tuple[float, float]],
        xp_fill: Optional[float],
        deaths_delta: int = 0,
        verified_evade: bool = False,
        evade_event_key: Optional[str] = None,
        ts: Optional[float] = None,
        mono: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        tid = self._active_combat_trial_id
        if tid is None:
            return None
        pending = self._pending_trials.get(tid)
        if pending is None:
            self._active_combat_trial_id = None
            return None

        meta = pending["meta"]
        now_m = self._now_mono(mono)
        elapsed = now_m - float(pending["started_mono"])
        deaths = int(deaths_delta) if type(deaths_delta) is int and deaths_delta > 0 else 0
        z_key = _normalize_text(zone_key, "unknown")
        z_kind = _normalize_text(zone_kind, "unknown")

        if deaths > 0:
            return self.finalize_trial(
                trial_id=tid,
                outcome="failure",
                evidence="death",
                evidence_id=make_evidence_id(self.session_id, tid, "death", deaths),
                ts=ts,
            )

        if z_kind not in ("field", "combat") or (z_key != "unknown" and z_key != meta.get("zone_key")):
            return self.finalize_trial(
                trial_id=tid,
                outcome="unknown",
                evidence="unconfirmed",
                evidence_id=make_evidence_id(self.session_id, tid, "zone_left", z_key),
                ts=ts,
            )

        act = str(meta.get("action") or "")
        if act in ("attack_burst", "kite_attack", "flask_and_attack"):
            start_xp = meta.get("start_xp")
            xp_gained = False
            if _is_valid_xp(start_xp) and _is_valid_xp(xp_fill):
                s_xp = float(start_xp)
                c_xp = float(xp_fill)
                baseline_xp = s_xp
                if self._xp_high_water is not None:
                    wrapped = s_xp < 0.15 and self._xp_high_water > 0.85
                    if not wrapped:
                        baseline_xp = max(s_xp, self._xp_high_water)
                xp_delta = c_xp - baseline_xp
                xp_gained = MIN_XP_GAIN_DELTA <= xp_delta <= MAX_XP_GAIN_DELTA

            had_hbar = bool(meta.get("had_healthbar"))
            start_cnt = int(meta.get("start_enemy_count", 1))
            orig_xy = meta.get("target_xy")
            shifted_away = False
            if orig_xy is not None and isinstance(target_xy, (list, tuple)) and len(target_xy) == 2:
                shifted_away = math.hypot(float(target_xy[0]) - orig_xy[0], float(target_xy[1]) - orig_xy[1]) > 0.18
            if had_hbar:
                same_target_dead = int(healthbar_count) == 0 or (shifted_away and int(healthbar_count) < start_cnt)
            else:
                same_target_dead = int(enemy_count) < start_cnt or (target_xy is None and int(enemy_count) == 0)

            if same_target_dead and xp_gained:
                row = self.finalize_trial(
                    trial_id=tid,
                    outcome="success",
                    evidence="kill",
                    evidence_id=make_evidence_id(self.session_id, tid, "kill", round(float(xp_fill), 5)),
                    ts=ts,
                )
                if row is not None:
                    self._xp_high_water = float(xp_fill)
                return row
        elif act == "dodge_evade":
            if verified_evade is True and isinstance(evade_event_key, str) and evade_event_key.strip():
                return self.finalize_trial(
                    trial_id=tid,
                    outcome="success",
                    evidence="evade",
                    evidence_id=make_evidence_id(self.session_id, tid, "evade", evade_event_key.strip()),
                    ts=ts,
                )

        if elapsed >= float(meta.get("timeout_sec", COMBAT_TRIAL_TIMEOUT_SEC)):
            return self.finalize_trial(
                trial_id=tid,
                outcome="unknown",
                evidence="unconfirmed",
                evidence_id=make_evidence_id(self.session_id, tid, "unconfirmed"),
                ts=ts,
            )
        return None

    def observe_quest_state(
        self,
        *,
        active_quest_id: Optional[str],
        completed_quest: Optional[Dict[str, Any]],
        zone_key: str = "unknown",
        difficulty: str = "standard",
        task: str = "field_play",
        ts: Optional[float] = None,
        mono: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        if not self.enabled:
            return []
        emitted: List[Dict[str, Any]] = []
        cond = stable_condition_hash(difficulty=difficulty, task=task, area=zone_key)

        if isinstance(active_quest_id, str) and active_quest_id.strip():
            qid = active_quest_id.strip()
            if qid not in self._quest_trials:
                tid = self._next_trial_id("quest", qid)
                opened = self.open_trial(
                    axis="atlas_loop_rl",
                    condition=cond,
                    trial_id=tid,
                    evidence_id=make_evidence_id(self.session_id, "atlas_quest_pending", qid),
                    ts=ts,
                    mono=mono,
                    meta={"quest_id": qid},
                )
                if opened is not None:
                    self._quest_trials[qid] = opened["trial_id"]
                    emitted.append(opened)

        if (
            isinstance(completed_quest, dict)
            and completed_quest.get("verified") is True
            and completed_quest.get("completed") is True
        ):
            qid = completed_quest.get("quest_id")
            ev_raw = completed_quest.get("event_id")
            if isinstance(qid, str) and qid.strip() and isinstance(ev_raw, str) and ev_raw.strip():
                qid_s = qid.strip()
                ev_id = make_evidence_id("atlas_quest_complete", ev_raw.strip())
                if ev_id not in self._seen_evidence_ids:
                    tid = self._quest_trials.get(qid_s)
                    if tid is None:
                        cand_tid = self._next_trial_id("quest", qid_s)
                        opened = self.open_trial(
                            axis="atlas_loop_rl",
                            condition=cond,
                            trial_id=cand_tid,
                            evidence_id=make_evidence_id(self.session_id, "atlas_quest_pending", qid_s),
                            ts=ts,
                            mono=mono,
                            meta={"quest_id": qid_s},
                        )
                        if opened is not None:
                            tid = opened["trial_id"]
                            self._quest_trials[qid_s] = tid
                            emitted.append(opened)
                    if tid is not None:
                        done = self.finalize_trial(
                            trial_id=tid,
                            outcome="success",
                            evidence="quest",
                            evidence_id=ev_id,
                            ts=ts,
                        )
                        if done is not None:
                            emitted.append(done)
        return emitted

    def note_map_entry_confirmed(
        self,
        *,
        from_zone_kind: str,
        to_zone_key: str,
        to_zone_kind: str,
        trusted_transition: bool,
        committed_portal_entry: bool,
        difficulty: str = "standard",
        task: str = "field_play",
        entry_key: Optional[str] = None,
        ts: Optional[float] = None,
        mono: Optional[float] = None,
    ) -> Optional[str]:
        if not self.enabled:
            return None
        if trusted_transition is not True or committed_portal_entry is not True:
            return None
        if str(from_zone_kind or "").strip().lower() not in ("hideout", "town", "hub"):
            return None
        if str(to_zone_kind or "").strip().lower() not in ("field", "combat"):
            return None
        if self._active_map_trial_id is not None:
            return None
        cond = stable_condition_hash(difficulty=difficulty, task=task, area=to_zone_key)
        tid = self._next_trial_id("map", entry_key)
        opened = self.open_trial(
            axis="atlas_loop_rl",
            condition=cond,
            trial_id=tid,
            ts=ts,
            mono=mono,
            meta={"zone_key": _normalize_text(to_zone_key, "unknown")},
        )
        if opened is None:
            return None
        self._active_map_trial_id = opened["trial_id"]
        return opened["trial_id"]

    def observe_map_run_state(
        self,
        *,
        zone_key: str,
        zone_kind: str,
        map_clear_verified: bool = False,
        clear_event_key: Optional[str] = None,
        deaths_delta: int = 0,
        ts: Optional[float] = None,
        mono: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        tid = self._active_map_trial_id
        if tid is None:
            return None
        if tid not in self._pending_trials:
            self._active_map_trial_id = None
            return None
        deaths = int(deaths_delta) if type(deaths_delta) is int and deaths_delta > 0 else 0
        z_kind = _normalize_text(zone_kind, "unknown")
        if deaths > 0:
            return self.finalize_trial(
                trial_id=tid,
                outcome="failure",
                evidence="death",
                evidence_id=make_evidence_id(self.session_id, tid, "death", deaths),
                ts=ts,
            )
        if (
            map_clear_verified is True
            and isinstance(clear_event_key, str)
            and clear_event_key.strip()
            and z_kind in ("field", "combat")
        ):
            return self.finalize_trial(
                trial_id=tid,
                outcome="success",
                evidence="map_clear",
                evidence_id=make_evidence_id(self.session_id, tid, "map_clear", clear_event_key.strip()),
                ts=ts,
            )
        if z_kind in ("hideout", "town", "hub"):
            return self.finalize_trial(
                trial_id=tid,
                outcome="unknown",
                evidence="unconfirmed",
                evidence_id=make_evidence_id(self.session_id, tid, "hub_return"),
                ts=ts,
            )
        return None

    def _validate_action_id(self, action_id: Optional[str]) -> Tuple[bool, Optional[str]]:
        if action_id is None:
            return True, None
        if type(action_id) is not str:
            return False, None
        cleaned = action_id.strip()
        if not cleaned or len(cleaned) > 128 or _has_blocked_fragment(cleaned):
            return False, None
        return True, cleaned

    def _resolve_active_axis_trial(
        self,
        *,
        axis: str,
        active_map: Dict[str, str],
        trial_id: Optional[str],
        action_id: Optional[str],
    ) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
        tid_arg = trial_id.strip() if type(trial_id) is str and trial_id.strip() else None
        aid_arg = action_id.strip() if type(action_id) is str and action_id.strip() else None
        if tid_arg is None and aid_arg is None:
            return None, None
        with self._lock:
            tid = tid_arg if tid_arg is not None else active_map.get(aid_arg)
            if not tid:
                return None, None
            pending = self._pending_trials.get(tid)
            if pending is None or pending.get("axis") != axis:
                return None, None
            meta = dict(pending.get("meta") or {})
            if aid_arg is not None and meta.get("action_id") != aid_arg:
                return None, None
            return tid, meta

    def note_trade_craft_attempt_acked(
        self,
        *,
        action: str,
        step_label: str,
        acked: bool = True,
        zone_key: str = "hideout",
        zone_kind: str = "hideout",
        action_id: Optional[str] = None,
        difficulty: str = "standard",
        task: str = "hideout_economy",
        ts: Optional[float] = None,
        mono: Optional[float] = None,
    ) -> Optional[str]:
        if not self.enabled or acked is not True:
            return None
        if str(zone_kind or "").strip().lower() not in ("hideout", "town", "hub"):
            return None
        act = action.strip() if type(action) is str else ""
        if act not in TRADE_CRAFT_SUBSTANTIVE_ACTIONS:
            return None
        step = step_label.strip().lower() if type(step_label) is str else ""
        if step not in TRADE_CRAFT_SUBSTANTIVE_STEPS:
            return None
        aid_ok, aid_clean = self._validate_action_id(action_id)
        if not aid_ok:
            return None
        with self._lock:
            if aid_clean is not None:
                if f"trade_craft_rl:{aid_clean}" in self._seen_action_ids:
                    return None
                tid = self._next_trial_id("trade_craft", aid_clean)
                act_key = aid_clean
            else:
                tid = self._next_trial_id("trade_craft")
                act_key = tid
        cond = stable_condition_hash(difficulty=difficulty, task=task, area=zone_key)
        opened = self.open_trial(
            axis="trade_craft_rl",
            condition=cond,
            trial_id=tid,
            ts=ts,
            mono=mono,
            meta={
                "action": act,
                "action_id": act_key,
                "step_label": step,
                "zone_key": _normalize_text(zone_key, "unknown"),
            },
        )
        if opened is None:
            return None
        with self._lock:
            self._seen_action_ids.add(f"trade_craft_rl:{act_key}")
            self._active_trade_craft_trials[act_key] = opened["trial_id"]
        return opened["trial_id"]

    def observe_trade_craft_outcome(
        self,
        *,
        trial_id: Optional[str] = None,
        action_id: Optional[str] = None,
        executed_action: Optional[str] = None,
        reward_evidence: Optional[Dict[str, Any]] = None,
        finalize_unconfirmed: bool = True,
        ts: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        tid, meta = self._resolve_active_axis_trial(
            axis="trade_craft_rl",
            active_map=self._active_trade_craft_trials,
            trial_id=trial_id,
            action_id=action_id,
        )
        if tid is None or meta is None:
            return None
        pending_action = str(meta.get("action") or "")
        expected = TRADE_CRAFT_SUBSTANTIVE_ACTIONS.get(pending_action)
        valid = False
        ev_id = ""
        outcome = "unknown"
        evidence = "unconfirmed"
        if (
            expected is not None
            and type(executed_action) is str
            and executed_action == pending_action
            and isinstance(reward_evidence, dict)
            and reward_evidence.get("verified") is True
        ):
            expected_kind, success_evidence = expected
            raw_event_id = reward_evidence.get("event_id")
            session_ok = "session_id" not in reward_evidence or reward_evidence.get("session_id") == self.session_id
            action_id_ok = "action_id" not in reward_evidence or reward_evidence.get("action_id") == meta.get("action_id")
            ev_action_ok = "action" not in reward_evidence or reward_evidence.get("action") == pending_action
            ev_exec_ok = (
                "executed_action" not in reward_evidence
                or reward_evidence.get("executed_action") == pending_action
            )
            net_profit = reward_evidence.get("net_profit")
            if (
                session_ok
                and action_id_ok
                and ev_action_ok
                and ev_exec_ok
                and _is_valid_external_event_id(raw_event_id)
                and reward_evidence.get("kind") == expected_kind
                and _is_finite_number(net_profit)
                and float(net_profit) != 0.0
            ):
                valid = True
                ev_id = make_evidence_id("trade_craft_rl", raw_event_id.strip())
                if float(net_profit) > 0.0:
                    outcome = "success"
                    evidence = success_evidence
                else:
                    outcome = "failure"
                    evidence = "loss"
        if valid:
            return self.finalize_trial(
                trial_id=tid,
                outcome=outcome,
                evidence=evidence,
                evidence_id=ev_id,
                ts=ts,
            )
        if not finalize_unconfirmed:
            return None
        return self.finalize_trial(
            trial_id=tid,
            outcome="unknown",
            evidence="unconfirmed",
            evidence_id=make_evidence_id(self.session_id, tid, "unconfirmed"),
            ts=ts,
        )

    def note_build_research_attempt_acked(
        self,
        *,
        action: str,
        step_label: str,
        acked: bool = True,
        zone_key: str = "hideout",
        zone_kind: str = "hideout",
        action_id: Optional[str] = None,
        difficulty: str = "standard",
        task: str = "hideout_build",
        ts: Optional[float] = None,
        mono: Optional[float] = None,
    ) -> Optional[str]:
        if not self.enabled or acked is not True:
            return None
        if str(zone_kind or "").strip().lower() not in ("hideout", "town", "hub"):
            return None
        act = action.strip() if type(action) is str else ""
        if act not in BUILD_RESEARCH_SUBSTANTIVE_ACTIONS:
            return None
        step = step_label.strip().lower() if type(step_label) is str else ""
        if step not in BUILD_RESEARCH_SUBSTANTIVE_STEPS:
            return None
        aid_ok, aid_clean = self._validate_action_id(action_id)
        if not aid_ok:
            return None
        with self._lock:
            if aid_clean is not None:
                if f"build_research_rl:{aid_clean}" in self._seen_action_ids:
                    return None
                tid = self._next_trial_id("build_research", aid_clean)
                act_key = aid_clean
            else:
                tid = self._next_trial_id("build_research")
                act_key = tid
        cond = stable_condition_hash(difficulty=difficulty, task=task, area=zone_key)
        opened = self.open_trial(
            axis="build_research_rl",
            condition=cond,
            trial_id=tid,
            ts=ts,
            mono=mono,
            meta={
                "action": act,
                "action_id": act_key,
                "step_label": step,
                "zone_key": _normalize_text(zone_key, "unknown"),
            },
        )
        if opened is None:
            return None
        with self._lock:
            self._seen_action_ids.add(f"build_research_rl:{act_key}")
            self._active_build_research_trials[act_key] = opened["trial_id"]
        return opened["trial_id"]

    def observe_build_research_outcome(
        self,
        *,
        trial_id: Optional[str] = None,
        action_id: Optional[str] = None,
        executed_action: Optional[str] = None,
        reward_evidence: Optional[Dict[str, Any]] = None,
        clear_speed_delta: Optional[float] = None,
        survival_delta: Optional[float] = None,
        death_rate_increased: bool = False,
        clear_speed_regressed: bool = False,
        finalize_unconfirmed: bool = True,
        ts: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self.enabled:
            return None
        tid, meta = self._resolve_active_axis_trial(
            axis="build_research_rl",
            active_map=self._active_build_research_trials,
            trial_id=trial_id,
            action_id=action_id,
        )
        if tid is None or meta is None:
            return None
        pending_action = str(meta.get("action") or "")
        expected_kind = BUILD_RESEARCH_SUBSTANTIVE_ACTIONS.get(pending_action)
        valid = False
        ev_id = ""
        outcome = "unknown"
        evidence = "unconfirmed"
        if (
            expected_kind is not None
            and type(executed_action) is str
            and executed_action == pending_action
            and isinstance(reward_evidence, dict)
            and reward_evidence.get("verified") is True
        ):
            raw_event_id = reward_evidence.get("event_id")
            session_ok = "session_id" not in reward_evidence or reward_evidence.get("session_id") == self.session_id
            action_id_ok = "action_id" not in reward_evidence or reward_evidence.get("action_id") == meta.get("action_id")
            ev_action_ok = "action" not in reward_evidence or reward_evidence.get("action") == pending_action
            ev_exec_ok = (
                "executed_action" not in reward_evidence
                or reward_evidence.get("executed_action") == pending_action
            )
            has_cs = clear_speed_delta is not None or "clear_speed_delta" in reward_evidence
            has_sv = survival_delta is not None or "survival_delta" in reward_evidence
            cs_val = (
                clear_speed_delta
                if clear_speed_delta is not None
                else reward_evidence.get("clear_speed_delta", 0.0)
            )
            sv_val = (
                survival_delta
                if survival_delta is not None
                else reward_evidence.get("survival_delta", 0.0)
            )
            if (
                session_ok
                and action_id_ok
                and ev_action_ok
                and ev_exec_ok
                and _is_valid_external_event_id(raw_event_id)
                and reward_evidence.get("kind") == expected_kind
                and (has_cs or has_sv)
                and _is_finite_number(cs_val)
                and _is_finite_number(sv_val)
            ):
                cs_f = float(cs_val)
                sv_f = float(sv_val)
                if min(cs_f, sv_f) < 0.0:
                    valid = True
                    ev_id = make_evidence_id("build_research_rl", raw_event_id.strip())
                    outcome = "failure"
                    evidence = "regression"
                elif (cs_f > 0.0 or sv_f > 0.0) and not death_rate_increased and not clear_speed_regressed:
                    valid = True
                    ev_id = make_evidence_id("build_research_rl", raw_event_id.strip())
                    outcome = "success"
                    evidence = "upgrade"
        if valid:
            return self.finalize_trial(
                trial_id=tid,
                outcome=outcome,
                evidence=evidence,
                evidence_id=ev_id,
                ts=ts,
            )
        if not finalize_unconfirmed:
            return None
        return self.finalize_trial(
            trial_id=tid,
            outcome="unknown",
            evidence="unconfirmed",
            evidence_id=make_evidence_id(self.session_id, tid, "unconfirmed"),
            ts=ts,
        )

    def _run_evaluate(self, eval_gen: int) -> None:
        try:
            fn = self._evaluate_fn if callable(self._evaluate_fn) else _load_default_evaluator()
            if callable(fn):
                fn(self.root)
        except Exception:
            pass
        finally:
            with self._eval_lock:
                self._eval_running = False
                if self._write_gen > eval_gen:
                    self._dirty = True

    def maybe_schedule_evaluate(self, *, force: bool = False, mono: Optional[float] = None) -> bool:
        if not self.enabled:
            return False
        now_m = self._now_mono(mono)
        with self._eval_lock:
            if not self._dirty or self._eval_running:
                return False
            if not force and (now_m - self._last_eval_mono) < self._eval_interval_sec:
                return False
            self._eval_running = True
            self._dirty = False
            self._last_eval_mono = now_m
            eval_gen = self._write_gen
            thread = threading.Thread(
                target=self._run_evaluate,
                args=(eval_gen,),
                name="vision-performance-eval",
                daemon=True,
            )
            self._eval_thread = thread
        try:
            thread.start()
            return True
        except Exception:
            with self._eval_lock:
                self._eval_running = False
                self._dirty = True
            return False

    def wait_for_evaluate(self, timeout: float = 2.0) -> None:
        thread = self._eval_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(0.0, float(timeout)))

    def end_session(
        self,
        *,
        ts: Optional[float] = None,
        mono: Optional[float] = None,
        wait_timeout: float = 0.0,
    ) -> List[Dict[str, Any]]:
        if not self.enabled:
            return []
        closed: List[Dict[str, Any]] = []
        try:
            with self._lock:
                open_ids = list(self._pending_trials.keys())
            for tid in open_ids:
                row = self.finalize_trial(
                    trial_id=tid,
                    outcome="unknown",
                    evidence="session_end",
                    evidence_id=make_evidence_id(self.session_id, tid, "session_end"),
                    ts=ts,
                )
                if row is not None:
                    closed.append(row)
            self.maybe_schedule_evaluate(force=True, mono=mono)
            if wait_timeout > 0.0:
                self.wait_for_evaluate(timeout=wait_timeout)
        except Exception:
            return closed
        return closed
