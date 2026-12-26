from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from play_runtime.vision_meta_rl import META_AXES

SCHEMA_VERSION = 1
MINIMUM_SAMPLES = 20
_WILSON_Z = 1.959963984540054
_MAX_SUMMARY_BYTES = 4 * 1024 * 1024
_PERF_DIR_NAME = "vision_performance"
_EVENTS_FILE_NAME = "events.jsonl"
_LATEST_FILE_NAME = "latest.json"
_RESULTS_FILE_NAME = "results.jsonl"

_IDENTIFIER_RE = re.compile(r"[0-9A-Za-z\uAC00-\uD7A3\u3131-\u318E._:-]{1,128}")
_OPAQUE_HEX_RE = re.compile(r"[0-9a-f]{16,64}")

_META_AXIS_SET = frozenset(META_AXES)
_VALID_OUTCOMES = frozenset({"pending", "success", "failure", "unknown"})
_VALID_VERDICTS = frozenset(
    {"insufficient", "baseline", "improved", "regressed", "inconclusive"}
)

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


@dataclass
class _TrialRecord:
    session_id: str
    trial_id: str
    axis: str
    condition: str
    policy_id: str
    pending_ts: float
    reg_order: int
    status: str = "pending"
    terminal_evidence_id: Optional[str] = None
    terminal_ts: Optional[float] = None
    last_activity_ts: float = 0.0
    last_line_order: int = 0


@dataclass(frozen=True)
class _AxisStats:
    samples: int
    successes: int
    failures: int
    pending: int
    unknown: int
    score: Optional[float]
    score_min: Optional[float]
    score_max: Optional[float]
    ci_low_raw: Optional[float]
    ci_high_raw: Optional[float]
    ci_low: Optional[float]
    ci_high: Optional[float]
    window_start_ts: Optional[float]
    window_end_ts: Optional[float]
    window_last_line_order: int
    session_ids: frozenset[str]
    trial_keys: frozenset[Tuple[str, str]]
    terminal_evidence_ids: frozenset[str]
    window_fingerprints: Tuple[str, ...]


def _reject_json_constant(_token: str) -> None:
    raise ValueError("invalid json constant")


def _unique_json_pairs(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate json key")
        out[key] = value
    return out


def _parse_json_strict(text: str) -> Any:
    return json.loads(
        text,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_unique_json_pairs,
    )


def _opaque_id(namespace: str, raw: str) -> str:
    payload = f"vision_performance_exam:{namespace}:{raw}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:24]


def _combine_axis_id(namespace: str, values_by_axis: Dict[str, Optional[str]]) -> str:
    canonical = json.dumps(
        {ax: values_by_axis.get(ax) for ax in META_AXES},
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    )
    return _opaque_id(namespace, canonical)


def _is_valid_identifier(value: Any) -> bool:
    return isinstance(value, str) and _IDENTIFIER_RE.fullmatch(value) is not None


def _is_valid_ts(value: Any) -> bool:
    if type(value) not in (int, float):
        return False
    fval = float(value)
    return math.isfinite(fval) and fval >= 0.0


def _is_valid_iso8601(value: Any) -> bool:
    if not isinstance(value, str) or not value or len(value) > 64:
        return False
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def _ts_to_iso8601(ts: float) -> str:
    clamped = min(max(float(ts), 0.0), 253402300799.0)
    return (datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=clamped)).isoformat()


def _parse_pct(value: Any) -> Optional[float]:
    if type(value) not in (int, float):
        return None
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0 or fval > 100.0:
        return None
    return round(fval, 4)


def _wilson_interval_pct(successes: int, samples: int) -> Tuple[float, float]:
    p = float(successes) / float(samples)
    z = _WILSON_Z
    z2 = z * z
    n = float(samples)
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    radicand = (p * (1.0 - p) / n) + (z2 / (4.0 * n * n))
    margin = z * math.sqrt(max(0.0, radicand)) / denom
    low = max(0.0, center - margin) * 100.0
    high = min(1.0, center + margin) * 100.0
    return low, high


def _parse_event_line(raw_line: bytes) -> Optional[Dict[str, Any]]:
    try:
        text = raw_line.decode("utf-8").strip()
    except UnicodeDecodeError:
        return None
    if not text:
        return None
    try:
        obj = _parse_json_strict(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(obj, dict):
        return None
    version = obj.get("version")
    if type(version) is not int or version != SCHEMA_VERSION:
        return None
    axis = obj.get("axis")
    if not isinstance(axis, str) or axis not in _META_AXIS_SET:
        return None
    session_id = obj.get("session_id")
    trial_id = obj.get("trial_id")
    evidence_id = obj.get("evidence_id")
    condition = obj.get("condition")
    policy_id = obj.get("policy_id")
    if not (
        _is_valid_identifier(session_id)
        and _is_valid_identifier(trial_id)
        and _is_valid_identifier(evidence_id)
        and _is_valid_identifier(condition)
        and _is_valid_identifier(policy_id)
    ):
        return None
    ts = obj.get("ts")
    if not _is_valid_ts(ts):
        return None
    outcome = obj.get("outcome")
    if not isinstance(outcome, str) or outcome not in _VALID_OUTCOMES:
        return None
    evidence = obj.get("evidence")
    if not isinstance(evidence, str) or len(evidence) > 128:
        return None
    return {
        "version": SCHEMA_VERSION,
        "axis": axis,
        "session_id": session_id,
        "trial_id": trial_id,
        "evidence_id": evidence_id,
        "condition": condition,
        "policy_id": policy_id,
        "ts": float(ts),
        "outcome": outcome,
        "evidence": evidence,
    }


def _resolve_terminal_status(axis: str, outcome: str, evidence: str) -> str:
    if outcome == "success":
        if evidence in SUCCESS_EVIDENCE_BY_AXIS[axis]:
            return "success"
        return "unknown"
    if outcome == "failure":
        if evidence in FAILURE_EVIDENCE:
            return "failure"
        return "unknown"
    return "unknown"


def _load_trials(events_path: Path) -> List[_TrialRecord]:
    if not events_path.exists() or events_path.is_symlink() or not events_path.is_file():
        return []
    try:
        raw_bytes = events_path.read_bytes()
    except OSError:
        return []

    trials_by_key: Dict[Tuple[str, str, str, str, str], _TrialRecord] = {}
    used_terminal_evidence_ids: Set[str] = set()
    reg_counter = 0

    for line_idx, raw_line in enumerate(raw_bytes.splitlines()):
        event = _parse_event_line(raw_line)
        if event is None:
            continue
        key = (
            event["session_id"],
            event["trial_id"],
            event["axis"],
            event["condition"],
            event["policy_id"],
        )
        outcome = event["outcome"]
        if outcome == "pending":
            if key not in trials_by_key:
                reg_counter += 1
                trials_by_key[key] = _TrialRecord(
                    session_id=event["session_id"],
                    trial_id=event["trial_id"],
                    axis=event["axis"],
                    condition=event["condition"],
                    policy_id=event["policy_id"],
                    pending_ts=event["ts"],
                    reg_order=reg_counter,
                    status="pending",
                    last_activity_ts=event["ts"],
                    last_line_order=line_idx,
                )
            continue

        trial = trials_by_key.get(key)
        if trial is None:
            continue
        if trial.status != "pending":
            continue
        if event["ts"] < trial.pending_ts:
            continue
        ev_id = event["evidence_id"]
        if ev_id in used_terminal_evidence_ids:
            continue

        used_terminal_evidence_ids.add(ev_id)
        trial.status = _resolve_terminal_status(
            event["axis"], outcome, event["evidence"]
        )
        trial.terminal_evidence_id = ev_id
        trial.terminal_ts = event["ts"]
        trial.last_activity_ts = max(trial.last_activity_ts, event["ts"])
        trial.last_line_order = line_idx

    return list(trials_by_key.values())


def _select_cohort_window(ordered: Sequence[_TrialRecord]) -> List[_TrialRecord]:
    if len(ordered) < MINIMUM_SAMPLES:
        return list(ordered)
    block_count = len(ordered) // MINIMUM_SAMPLES
    for block_idx in range(block_count - 1, -1, -1):
        start = block_idx * MINIMUM_SAMPLES
        candidate = ordered[start : start + MINIMUM_SAMPLES]
        if all(t.status != "pending" for t in candidate):
            return list(candidate)
    return list(ordered[:MINIMUM_SAMPLES])


def _compute_axis_stats(trials: Sequence[_TrialRecord]) -> _AxisStats:
    ordered = sorted(trials, key=lambda t: (t.pending_ts, t.reg_order))
    window = _select_cohort_window(ordered)
    samples = len(window)
    successes = sum(1 for t in window if t.status == "success")
    failures = sum(1 for t in window if t.status == "failure")
    pending = sum(1 for t in window if t.status == "pending")
    unknown = sum(1 for t in window if t.status == "unknown")
    confirmed = successes + failures
    session_ids = frozenset(t.session_id for t in window)
    trial_keys = frozenset((t.session_id, t.trial_id) for t in window)
    term_ids = frozenset(
        t.terminal_evidence_id for t in window if t.terminal_evidence_id is not None
    )
    fingerprints = tuple(
        _opaque_id(
            "trial",
            f"{t.session_id}|{t.trial_id}|{t.status}|{t.terminal_evidence_id or ''}",
        )
        for t in window
    )
    if samples == 0:
        return _AxisStats(
            samples=0,
            successes=0,
            failures=0,
            pending=0,
            unknown=0,
            score=None,
            score_min=None,
            score_max=None,
            ci_low_raw=None,
            ci_high_raw=None,
            ci_low=None,
            ci_high=None,
            window_start_ts=None,
            window_end_ts=None,
            window_last_line_order=-1,
            session_ids=session_ids,
            trial_keys=trial_keys,
            terminal_evidence_ids=term_ids,
            window_fingerprints=fingerprints,
        )
    score_min = round((float(successes) / float(samples)) * 100.0, 4)
    score_max = round((float(successes + pending + unknown) / float(samples)) * 100.0, 4)
    window_start_ts = min(t.pending_ts for t in window)
    window_end_ts = max(
        t.terminal_ts if t.terminal_ts is not None else t.pending_ts for t in window
    )
    window_last_line_order = max(t.last_line_order for t in window)
    if confirmed == 0:
        score: Optional[float] = None
        ci_low_raw: Optional[float] = None
        ci_high_raw: Optional[float] = None
        ci_low: Optional[float] = None
        ci_high: Optional[float] = None
    else:
        score = round((float(successes) / float(confirmed)) * 100.0, 4)
        ci_low_raw, ci_high_raw = _wilson_interval_pct(successes, confirmed)
        ci_low = round(ci_low_raw, 4)
        ci_high = round(ci_high_raw, 4)
    return _AxisStats(
        samples=samples,
        successes=successes,
        failures=failures,
        pending=pending,
        unknown=unknown,
        score=score,
        score_min=score_min,
        score_max=score_max,
        ci_low_raw=ci_low_raw,
        ci_high_raw=ci_high_raw,
        ci_low=ci_low,
        ci_high=ci_high,
        window_start_ts=window_start_ts,
        window_end_ts=window_end_ts,
        window_last_line_order=window_last_line_order,
        session_ids=session_ids,
        trial_keys=trial_keys,
        terminal_evidence_ids=term_ids,
        window_fingerprints=fingerprints,
    )


def _is_confirmed_window(stats: _AxisStats) -> bool:
    return (
        stats.samples == MINIMUM_SAMPLES
        and stats.pending == 0
        and stats.unknown == 0
        and (stats.successes + stats.failures) == MINIMUM_SAMPLES
    )


def _are_disjoint(a: _AxisStats, b: _AxisStats) -> bool:
    if not a.trial_keys.isdisjoint(b.trial_keys):
        return False
    if not a.terminal_evidence_ids.isdisjoint(b.terminal_evidence_ids):
        return False
    return True


def _is_strictly_earlier_window(prior: _AxisStats, latest: _AxisStats) -> bool:
    if prior.window_end_ts is None or latest.window_start_ts is None:
        return False
    return prior.window_end_ts < latest.window_start_ts


def _has_independent_multi_sessions(latest: _AxisStats, prior: _AxisStats) -> bool:
    return (
        len(latest.session_ids) >= 2
        and len(prior.session_ids) >= 2
        and latest.session_ids.isdisjoint(prior.session_ids)
    )


def _axis_row(
    stats: _AxisStats,
    delta: Optional[float],
    verdict: str,
    conditions_id: Optional[str] = None,
    policy_id: Optional[str] = None,
    compared_at: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "samples": stats.samples,
        "successes": stats.successes,
        "failures": stats.failures,
        "pending": stats.pending,
        "unknown": stats.unknown,
        "score": stats.score,
        "score_min": stats.score_min,
        "score_max": stats.score_max,
        "ci_low": stats.ci_low,
        "ci_high": stats.ci_high,
        "delta": delta,
        "verdict": verdict,
        "conditions_id": conditions_id,
        "policy_id": policy_id,
        "compared_at": compared_at,
    }


def _compare_axis(
    latest_stats: _AxisStats,
    prior_candidates: Sequence[Tuple[str, _AxisStats]],
    axis_conditions_id: Optional[str],
    axis_policy_id: Optional[str],
) -> Tuple[Dict[str, Any], Optional[str], Optional[Tuple[str, ...]], Optional[float]]:
    if not _is_confirmed_window(latest_stats):
        return (
            _axis_row(
                latest_stats,
                None,
                "insufficient",
                axis_conditions_id,
                axis_policy_id,
                None,
            ),
            None,
            None,
            None,
        )

    matched_prior_policy: Optional[str] = None
    matched_prior_stats: Optional[_AxisStats] = None
    for prior_policy_id, prior_stats in prior_candidates:
        if not _is_confirmed_window(prior_stats):
            continue
        if not _is_strictly_earlier_window(prior_stats, latest_stats):
            continue
        if not _are_disjoint(latest_stats, prior_stats):
            continue
        matched_prior_policy = prior_policy_id
        matched_prior_stats = prior_stats
        break

    if matched_prior_stats is None or matched_prior_policy is None:
        return (
            _axis_row(
                latest_stats,
                None,
                "baseline",
                axis_conditions_id,
                axis_policy_id,
                None,
            ),
            None,
            None,
            None,
        )

    assert latest_stats.score is not None and matched_prior_stats.score is not None
    assert latest_stats.ci_low_raw is not None and latest_stats.ci_high_raw is not None
    assert matched_prior_stats.ci_low_raw is not None and matched_prior_stats.ci_high_raw is not None
    assert matched_prior_stats.window_end_ts is not None

    delta = round(latest_stats.score - matched_prior_stats.score, 4)
    multi_session_ok = _has_independent_multi_sessions(latest_stats, matched_prior_stats)
    if multi_session_ok and latest_stats.ci_high_raw < matched_prior_stats.ci_low_raw:
        verdict = "regressed"
    elif multi_session_ok and latest_stats.ci_low_raw > matched_prior_stats.ci_high_raw:
        verdict = "improved"
    else:
        verdict = "inconclusive"

    prior_end_ts = matched_prior_stats.window_end_ts
    return (
        _axis_row(
            latest_stats,
            delta,
            verdict,
            axis_conditions_id,
            axis_policy_id,
            _ts_to_iso8601(prior_end_ts),
        ),
        _opaque_id("policy", matched_prior_policy),
        matched_prior_stats.window_fingerprints,
        prior_end_ts,
    )


def _compute_exam_id(
    conditions_id: str,
    policy_id: str,
    axes_payload: Dict[str, Dict[str, Any]],
    latest_fingerprints: Dict[str, Tuple[str, ...]],
    prior_policy_ids: Dict[str, Optional[str]],
    prior_fingerprints: Dict[str, Optional[Tuple[str, ...]]],
) -> str:
    canonical = json.dumps(
        {
            "version": SCHEMA_VERSION,
            "conditions_id": conditions_id,
            "policy_id": policy_id,
            "minimum_samples": MINIMUM_SAMPLES,
            "axes": axes_payload,
            "latest_fingerprints": {ax: list(latest_fingerprints[ax]) for ax in META_AXES},
            "prior_policy_ids": {ax: prior_policy_ids[ax] for ax in META_AXES},
            "prior_fingerprints": {
                ax: (list(prior_fingerprints[ax]) if prior_fingerprints[ax] is not None else None)
                for ax in META_AXES
            },
        },
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    )
    return _opaque_id("exam", canonical)


def _empty_axes_payload() -> Dict[str, Dict[str, Any]]:
    return {
        ax: {
            "samples": 0,
            "successes": 0,
            "failures": 0,
            "pending": 0,
            "unknown": 0,
            "score": None,
            "score_min": None,
            "score_max": None,
            "ci_low": None,
            "ci_high": None,
            "delta": None,
            "verdict": "insufficient",
            "conditions_id": None,
            "policy_id": None,
            "compared_at": None,
        }
        for ax in META_AXES
    }


def _empty_summary() -> Dict[str, Any]:
    empty_axis_values: Dict[str, Optional[str]] = {ax: None for ax in META_AXES}
    conditions_id = _combine_axis_id("condition", empty_axis_values)
    policy_id = _combine_axis_id("policy", empty_axis_values)
    axes_payload = _empty_axes_payload()
    empty_fp = {ax: () for ax in META_AXES}
    empty_prior = {ax: None for ax in META_AXES}
    exam_id = _compute_exam_id(
        conditions_id,
        policy_id,
        axes_payload,
        empty_fp,
        empty_prior,
        empty_prior,
    )
    return {
        "version": SCHEMA_VERSION,
        "exam_id": exam_id,
        "conditions_id": conditions_id,
        "policy_id": policy_id,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "compared_at": None,
        "minimum_samples": MINIMUM_SAMPLES,
        "axes": axes_payload,
    }


def _sanitize_axis_row(row: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(row, dict):
        return None
    counts: Dict[str, int] = {}
    for field in ("samples", "successes", "failures", "pending", "unknown"):
        val = row.get(field)
        if type(val) is not int or val < 0 or val > MINIMUM_SAMPLES:
            return None
        counts[field] = val
    if counts["samples"] != (
        counts["successes"] + counts["failures"] + counts["pending"] + counts["unknown"]
    ):
        return None
    confirmed = counts["successes"] + counts["failures"]
    verdict = row.get("verdict")
    if not isinstance(verdict, str) or verdict not in _VALID_VERDICTS:
        return None
    is_sufficient = (
        confirmed == MINIMUM_SAMPLES
        and counts["pending"] == 0
        and counts["unknown"] == 0
    )
    if not is_sufficient and verdict != "insufficient":
        return None
    if is_sufficient and verdict == "insufficient":
        return None

    if counts["samples"] == 0:
        if row.get("score_min") is not None or row.get("score_max") is not None:
            return None
        score_min_val: Optional[float] = None
        score_max_val: Optional[float] = None
    else:
        score_min_val = _parse_pct(row.get("score_min"))
        score_max_val = _parse_pct(row.get("score_max"))
        if score_min_val is None or score_max_val is None:
            return None
        expected_min = round((float(counts["successes"]) / float(counts["samples"])) * 100.0, 4)
        expected_max = round(
            (float(counts["successes"] + counts["pending"] + counts["unknown"]) / float(counts["samples"]))
            * 100.0,
            4,
        )
        if (
            score_min_val > score_max_val + 1e-3
            or abs(score_min_val - expected_min) > 1e-3
            or abs(score_max_val - expected_max) > 1e-3
        ):
            return None

    if confirmed == 0:
        if (
            row.get("score") is not None
            or row.get("ci_low") is not None
            or row.get("ci_high") is not None
        ):
            return None
        score_val: Optional[float] = None
        ci_low_val: Optional[float] = None
        ci_high_val: Optional[float] = None
    else:
        score_val = _parse_pct(row.get("score"))
        ci_low_val = _parse_pct(row.get("ci_low"))
        ci_high_val = _parse_pct(row.get("ci_high"))
        if score_val is None or ci_low_val is None or ci_high_val is None:
            return None
        expected_score = round((float(counts["successes"]) / float(confirmed)) * 100.0, 4)
        if (
            abs(score_val - expected_score) > 1e-3
            or ci_low_val > score_val + 1e-3
            or score_val > ci_high_val + 1e-3
        ):
            return None
        assert score_min_val is not None and score_max_val is not None
        if score_min_val > score_val + 1e-3 or score_val > score_max_val + 1e-3:
            return None

    axis_conditions_id = row.get("conditions_id")
    axis_policy_id = row.get("policy_id")
    axis_compared_at = row.get("compared_at")
    if counts["samples"] == 0:
        if (
            axis_conditions_id is not None
            or axis_policy_id is not None
            or axis_compared_at is not None
        ):
            return None
    else:
        if (
            not isinstance(axis_conditions_id, str)
            or _OPAQUE_HEX_RE.fullmatch(axis_conditions_id) is None
        ):
            return None
        if (
            not isinstance(axis_policy_id, str)
            or _OPAQUE_HEX_RE.fullmatch(axis_policy_id) is None
        ):
            return None

    delta_raw = row.get("delta")
    if verdict in ("insufficient", "baseline"):
        if delta_raw is not None or axis_compared_at is not None:
            return None
        delta_val: Optional[float] = None
    else:
        if not _is_valid_iso8601(axis_compared_at):
            return None
        if type(delta_raw) not in (int, float):
            return None
        fdelta = float(delta_raw)
        if not math.isfinite(fdelta) or fdelta < -100.0 or fdelta > 100.0:
            return None
        delta_val = round(fdelta, 4)

    return {
        "samples": counts["samples"],
        "successes": counts["successes"],
        "failures": counts["failures"],
        "pending": counts["pending"],
        "unknown": counts["unknown"],
        "score": score_val,
        "score_min": score_min_val,
        "score_max": score_max_val,
        "ci_low": ci_low_val,
        "ci_high": ci_high_val,
        "delta": delta_val,
        "verdict": verdict,
        "conditions_id": axis_conditions_id,
        "policy_id": axis_policy_id,
        "compared_at": axis_compared_at,
    }


def _sanitize_summary(data: Any) -> Optional[Dict[str, Any]]:
    if not isinstance(data, dict):
        return None
    version = data.get("version")
    if type(version) is not int or version != SCHEMA_VERSION:
        return None
    min_samples = data.get("minimum_samples")
    if type(min_samples) is not int or min_samples != MINIMUM_SAMPLES:
        return None
    exam_id = data.get("exam_id")
    conditions_id = data.get("conditions_id")
    policy_id = data.get("policy_id")
    for ident in (exam_id, conditions_id, policy_id):
        if not isinstance(ident, str) or _OPAQUE_HEX_RE.fullmatch(ident) is None:
            return None
    evaluated_at = data.get("evaluated_at")
    if not _is_valid_iso8601(evaluated_at):
        return None
    compared_at = data.get("compared_at")
    if compared_at is not None and not _is_valid_iso8601(compared_at):
        return None
    raw_axes = data.get("axes")
    if not isinstance(raw_axes, dict):
        return None
    clean_axes: Dict[str, Dict[str, Any]] = {}
    has_compared_axis = False
    for ax in META_AXES:
        if ax not in raw_axes:
            return None
        clean_row = _sanitize_axis_row(raw_axes[ax])
        if clean_row is None:
            return None
        if clean_row["verdict"] in ("improved", "regressed", "inconclusive"):
            has_compared_axis = True
        clean_axes[ax] = clean_row
    if has_compared_axis and compared_at is None:
        return None
    if not has_compared_axis and compared_at is not None:
        return None
    return {
        "version": SCHEMA_VERSION,
        "exam_id": exam_id,
        "conditions_id": conditions_id,
        "policy_id": policy_id,
        "evaluated_at": evaluated_at,
        "compared_at": compared_at,
        "minimum_samples": MINIMUM_SAMPLES,
        "axes": clean_axes,
    }


def _load_existing_results_by_exam_id(results_path: Path) -> Dict[str, Dict[str, Any]]:
    existing: Dict[str, Dict[str, Any]] = {}
    if not results_path.exists() or results_path.is_symlink() or not results_path.is_file():
        return existing
    try:
        raw_bytes = results_path.read_bytes()
    except OSError:
        return existing
    for raw_line in raw_bytes.splitlines():
        try:
            text = raw_line.decode("utf-8").strip()
        except UnicodeDecodeError:
            continue
        if not text:
            continue
        try:
            parsed = _parse_json_strict(text)
        except (ValueError, TypeError):
            continue
        clean = _sanitize_summary(parsed)
        if clean is not None and clean["exam_id"] not in existing:
            existing[clean["exam_id"]] = clean
    return existing


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(
        prefix=".latest_",
        suffix=".tmp",
        dir=str(path.parent),
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


def _append_result_line(results_path: Path, payload: Dict[str, Any]) -> None:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    needs_leading_newline = False
    if results_path.exists() and results_path.is_file() and not results_path.is_symlink():
        try:
            size = results_path.stat().st_size
            if size > 0:
                with results_path.open("rb") as reader:
                    reader.seek(-1, os.SEEK_END)
                    needs_leading_newline = reader.read(1) != b"\n"
        except OSError:
            needs_leading_newline = False
    line = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    prefix = b"\n" if needs_leading_newline else b""
    with results_path.open("ab") as handle:
        handle.write(prefix + line + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def evaluate(root: Path) -> Dict[str, Any]:
    root_path = Path(root)
    perf_dir = root_path / _PERF_DIR_NAME
    events_path = perf_dir / _EVENTS_FILE_NAME
    latest_path = perf_dir / _LATEST_FILE_NAME
    results_path = perf_dir / _RESULTS_FILE_NAME

    trials = _load_trials(events_path)
    trials_by_axis: Dict[str, List[_TrialRecord]] = {ax: [] for ax in META_AXES}
    for trial in trials:
        trials_by_axis[trial.axis].append(trial)

    axis_conditions: Dict[str, Optional[str]] = {ax: None for ax in META_AXES}
    axis_policies: Dict[str, Optional[str]] = {ax: None for ax in META_AXES}
    axes_payload: Dict[str, Dict[str, Any]] = {}
    latest_fps: Dict[str, Tuple[str, ...]] = {}
    prior_pids: Dict[str, Optional[str]] = {}
    prior_fps: Dict[str, Optional[Tuple[str, ...]]] = {}
    compared_prior_end_ts: List[float] = []

    for ax in META_AXES:
        ax_trials = trials_by_axis[ax]
        if not ax_trials:
            latest_stats = _compute_axis_stats(())
            latest_fps[ax] = latest_stats.window_fingerprints
            axes_payload[ax] = _axis_row(latest_stats, None, "insufficient")
            prior_pids[ax] = None
            prior_fps[ax] = None
            continue

        groups: Dict[Tuple[str, str], List[_TrialRecord]] = {}
        for trial in ax_trials:
            groups.setdefault((trial.policy_id, trial.condition), []).append(trial)

        latest_policy, latest_condition = max(
            groups.keys(),
            key=lambda key: max(
                (t.last_activity_ts, t.last_line_order) for t in groups[key]
            ),
        )
        axis_policies[ax] = latest_policy
        axis_conditions[ax] = latest_condition
        axis_cond_opaque = _opaque_id("condition", latest_condition)
        axis_pol_opaque = _opaque_id("policy", latest_policy)

        latest_stats = _compute_axis_stats(groups[(latest_policy, latest_condition)])
        latest_fps[ax] = latest_stats.window_fingerprints

        prior_candidates: List[Tuple[str, _AxisStats]] = [
            (prior_pol, _compute_axis_stats(groups[(prior_pol, prior_cond)]))
            for prior_pol, prior_cond in groups.keys()
            if prior_cond == latest_condition and prior_pol != latest_policy
        ]
        prior_candidates.sort(
            key=lambda item: (
                item[1].window_end_ts if item[1].window_end_ts is not None else -1.0,
                item[1].window_last_line_order,
            ),
            reverse=True,
        )

        axis_row, matched_prior_pid, matched_prior_fp, matched_prior_end_ts = _compare_axis(
            latest_stats,
            prior_candidates,
            axis_cond_opaque,
            axis_pol_opaque,
        )
        axes_payload[ax] = axis_row
        prior_pids[ax] = matched_prior_pid
        prior_fps[ax] = matched_prior_fp
        if matched_prior_end_ts is not None:
            compared_prior_end_ts.append(matched_prior_end_ts)

    conditions_id = _combine_axis_id("condition", axis_conditions)
    policy_id = _combine_axis_id("policy", axis_policies)

    exam_id = _compute_exam_id(
        conditions_id,
        policy_id,
        axes_payload,
        latest_fps,
        prior_pids,
        prior_fps,
    )

    existing_results = _load_existing_results_by_exam_id(results_path)
    already_recorded = exam_id in existing_results
    evaluated_at = (
        existing_results[exam_id]["evaluated_at"]
        if already_recorded
        else datetime.now(timezone.utc).isoformat()
    )
    compared_at = (
        _ts_to_iso8601(max(compared_prior_end_ts))
        if compared_prior_end_ts
        else None
    )

    summary = {
        "version": SCHEMA_VERSION,
        "exam_id": exam_id,
        "conditions_id": conditions_id,
        "policy_id": policy_id,
        "evaluated_at": evaluated_at,
        "compared_at": compared_at,
        "minimum_samples": MINIMUM_SAMPLES,
        "axes": axes_payload,
    }
    sanitized = _sanitize_summary(summary)
    assert sanitized is not None

    _atomic_write_json(latest_path, sanitized)
    if not already_recorded:
        _append_result_line(results_path, sanitized)

    return sanitized


def read_summary(root: Path) -> Dict[str, Any]:
    latest_path = Path(root) / _PERF_DIR_NAME / _LATEST_FILE_NAME
    if not latest_path.exists() or latest_path.is_symlink() or not latest_path.is_file():
        return _empty_summary()
    try:
        if latest_path.stat().st_size > _MAX_SUMMARY_BYTES:
            return _empty_summary()
        raw_text = latest_path.read_text(encoding="utf-8")
        parsed = _parse_json_strict(raw_text)
    except (OSError, UnicodeDecodeError, ValueError, TypeError):
        return _empty_summary()
    sanitized = _sanitize_summary(parsed)
    if sanitized is None:
        return _empty_summary()
    return sanitized
