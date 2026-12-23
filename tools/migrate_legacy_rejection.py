import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import stat
import sys
import tempfile

QUARANTINE_FILENAME = "vision_quarantine.json"
QUARANTINE_VERSION = 1
MAX_LATEST_MTIME_SKEW_SECONDS = 30.0
MAX_EXAM_TO_LATEST_SECONDS = 120.0
MAX_ATTEMPT_TO_LATEST_SECONDS = 30.0
CLOCK_SKEW_SECONDS = 2.0
ACCEPTED_EXAM_CLOCK_SKEW_SECONDS = 5.0
MAX_JSON_BYTES = 64 * 1024 * 1024


def _default_base() -> Path:
    local = os.environ.get("LOCALAPPDATA")
    if not local:
        raise ValueError("LOCALAPPDATA is not set")
    return Path(local) / "Poe2Guide"


def _is_reparse_point(info: os.stat_result) -> bool:
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 1024)
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & reparse_flag)


def _path_exists_any(path: Path) -> bool:
    try:
        path.lstat()
        return True
    except (FileNotFoundError, NotADirectoryError):
        return False


def _safe_dir(path: Path) -> bool:
    try:
        info = path.lstat()
        if _is_reparse_point(info) or not stat.S_ISDIR(info.st_mode):
            return False
        return path.resolve(strict=True) == path
    except (OSError, RuntimeError, ValueError):
        return False


def _safe_regular_file(path: Path, *, max_bytes: int | None = None) -> os.stat_result | None:
    try:
        info = path.lstat()
        if _is_reparse_point(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            return None
        if path.resolve(strict=True) != path:
            return None
        if max_bytes is not None and info.st_size > max_bytes:
            return None
        return info
    except (OSError, RuntimeError, ValueError):
        return None


def _read_json_file(path: Path, *, max_bytes: int = MAX_JSON_BYTES):
    info = _safe_regular_file(path, max_bytes=max_bytes)
    if info is None or info.st_size <= 0:
        return None, None
    try:
        data = json.loads(path.read_text(encoding="utf8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None, None
    return data, info


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_finite_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _is_positive_int(value) -> bool:
    return type(value) is int and value > 0


def _valid_name_list(value, *, allow_empty: bool = False) -> list[str] | None:
    if not isinstance(value, list):
        return None
    if not allow_empty and not value:
        return None
    seen = set()
    result = []
    for item in value:
        if not isinstance(item, str):
            return None
        stripped = item.strip()
        if not stripped:
            return None
        key = stripped.casefold()
        if key not in seen:
            seen.add(key)
            result.append(stripped)
    return result


def _is_reserved_name(name: str) -> bool:
    isreserved = getattr(os.path, "isreserved", None)
    if callable(isreserved):
        return bool(isreserved(name))
    return PureWindowsPath(name).is_reserved()


def _valid_folder_name(name: str) -> bool:
    if not isinstance(name, str) or not name or name in (".", ".."):
        return False
    if name.endswith((" ", ".")) or any(ch in name for ch in '/\\:<>"|?*\0'):
        return False
    if _is_reserved_name(name):
        return False
    return True


def _batch_id(sessions: list[str], feedback_sessions: list[str]) -> str:
    payload = json.dumps(
        [sorted({n.casefold() for n in sessions}), sorted({n.casefold() for n in feedback_sessions})],
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf8")
    return hashlib.sha256(payload).hexdigest()[:32]


def _empty_counts() -> dict[str, int]:
    return {
        "attempt_total": 0,
        "attempt_sessions": 0,
        "attempt_feedback_sessions": 0,
        "disk_sessions": 0,
        "disk_feedback_sessions": 0,
        "excluded_prior_train": 0,
        "excluded_prior_validation": 0,
        "excluded_fixed_exam": 0,
        "excluded_prior_feedback": 0,
        "excluded_newer_sessions": 0,
        "excluded_newer_feedback": 0,
        "excluded_changed_or_missing_sessions": 0,
        "excluded_changed_or_missing_feedback": 0,
        "proven_sessions": 0,
        "proven_feedback_sessions": 0,
    }


def _refusal(
    base_dir: Path,
    quarantine_path: Path,
    reason: str,
    detail: str,
    *,
    prior_sha256: str | None = None,
    accepted_model_mtime: float | None = None,
    latest_timestamp: float | None = None,
    exam_time: float | None = None,
    attempt_mtime: float | None = None,
    counts: dict[str, int] | None = None,
) -> dict:
    return {
        "proven": False,
        "applied": False,
        "status": "refused",
        "reason": reason,
        "detail": detail,
        "base_dir": str(base_dir),
        "quarantine_path": str(quarantine_path),
        "prior_sha256": prior_sha256,
        "accepted_model_mtime": accepted_model_mtime,
        "latest_timestamp": latest_timestamp,
        "exam_time": exam_time,
        "attempt_mtime": attempt_mtime,
        "counts": dict(counts) if counts is not None else _empty_counts(),
        "quarantine_payload": None,
    }


def _verify_prior_model(policy_dir: Path):
    ckpt_path = policy_dir / "candidate.pt"
    metrics_path = policy_dir / "metrics.json"
    ckpt_stat = _safe_regular_file(ckpt_path)
    if ckpt_stat is None or ckpt_stat.st_size <= 0:
        return None, ("invalid_prior_model", "Missing or unsafe candidate.pt")
    metrics, metrics_stat = _read_json_file(metrics_path)
    if not isinstance(metrics, dict) or metrics_stat is None:
        return None, ("invalid_prior_model", "Missing or invalid vision-policy/metrics.json")
    if "regressed" in metrics and type(metrics["regressed"]) is not bool:
        return None, ("invalid_prior_metrics", "Prior metrics regressed field is not boolean")
    if metrics.get("regressed") is True:
        return None, ("invalid_prior_metrics", "Prior metrics.json is marked regressed")
    declared_sha = metrics.get("sha256")
    if not isinstance(declared_sha, str) or not declared_sha.strip():
        return None, ("invalid_prior_metrics", "Prior metrics.json missing sha256")
    actual_sha = _sha256_file(ckpt_path)
    if declared_sha != actual_sha:
        return None, ("prior_sha_mismatch", "candidate.pt sha256 does not match metrics.json")
    train_sessions = _valid_name_list(metrics.get("train_sessions"), allow_empty=False)
    val_sessions = _valid_name_list(metrics.get("validation_sessions"), allow_empty=False)
    if train_sessions is None or val_sessions is None:
        return None, ("invalid_prior_metrics", "Prior train_sessions or validation_sessions invalid")
    prior_train_cf = {n.casefold() for n in train_sessions}
    prior_val_cf = {n.casefold() for n in val_sessions}
    if prior_train_cf & prior_val_cf:
        return None, ("invalid_prior_metrics", "Prior train_sessions and validation_sessions overlap")
    if "tuning_sessions" in metrics:
        tuning_sessions = _valid_name_list(metrics.get("tuning_sessions"), allow_empty=True)
        if tuning_sessions is None:
            return None, ("invalid_prior_metrics", "Prior tuning_sessions invalid")
        prior_train_cf.update(n.casefold() for n in tuning_sessions)
    has_fb_split = "feedback_train_sessions" in metrics or "feedback_eval_sessions" in metrics
    prior_fb_cf = set()
    if has_fb_split:
        fb_train = _valid_name_list(metrics.get("feedback_train_sessions", []), allow_empty=True)
        fb_eval = _valid_name_list(metrics.get("feedback_eval_sessions", []), allow_empty=True)
        if fb_train is None or fb_eval is None:
            return None, ("invalid_prior_metrics", "Prior feedback session lists invalid")
        fb_train_cf = {n.casefold() for n in fb_train}
        fb_eval_cf = {n.casefold() for n in fb_eval}
        if fb_train_cf & fb_eval_cf:
            return None, ("invalid_prior_metrics", "Prior feedback train and eval sessions overlap")
        prior_fb_cf = fb_train_cf | fb_eval_cf
    fb_frames = metrics.get("feedback_frames") or metrics.get("feedback_count") or 0
    unattributed_prior_feedback = (not has_fb_split) and _is_finite_number(fb_frames) and fb_frames > 0
    exam = metrics.get("exam")
    if not isinstance(exam, dict):
        return None, ("invalid_prior_metrics", "Prior metrics.json missing exam section")
    exam_id = exam.get("exam_id")
    exam_score = exam.get("score")
    if not isinstance(exam_id, str) or not exam_id.strip() or not _is_finite_number(exam_score):
        return None, ("invalid_prior_metrics", "Prior metrics.json exam_id or score invalid")
    accepted_model_mtime = max(ckpt_stat.st_mtime, metrics_stat.st_mtime)
    return {
        "sha256": actual_sha,
        "metrics": metrics,
        "prior_train_cf": prior_train_cf,
        "prior_val_cf": prior_val_cf,
        "prior_fb_cf": prior_fb_cf,
        "unattributed_prior_feedback": unattributed_prior_feedback,
        "exam_id": exam_id,
        "exam_score": float(exam_score),
        "accepted_model_mtime": accepted_model_mtime,
    }, None


def _verify_latest_rejection(training_dir: Path, accepted_model_mtime: float):
    latest_path = training_dir / "vision_latest.json"
    latest, latest_stat = _read_json_file(latest_path)
    if not isinstance(latest, dict) or latest_stat is None:
        return None, ("missing_latest_report", "Missing or invalid training/vision_latest.json")
    if latest.get("skipped") is True:
        return None, ("latest_was_skipped", "vision_latest.json records a skipped run, not a rejection")
    if latest.get("regressed") is not True:
        return None, ("latest_not_regressed", "vision_latest.json does not report regressed=true")
    ts = latest.get("timestamp")
    if not _is_finite_number(ts) or ts <= 0:
        return None, ("latest_timestamp_invalid", "vision_latest.json timestamp is missing or invalid")
    latest_ts = float(ts)
    if abs(latest_stat.st_mtime - latest_ts) > MAX_LATEST_MTIME_SKEW_SECONDS:
        return None, ("latest_timestamp_mismatch", "vision_latest.json mtime disagrees with timestamp")
    if latest_ts <= accepted_model_mtime:
        return None, ("rejection_not_after_accepted_model", "Latest rejection is not after accepted model")
    return latest_ts, None


def _verify_exam_history(training_dir: Path, prior_info: dict, latest_ts: float):
    exam_dir = training_dir / "vision_exam"
    if not _safe_dir(exam_dir):
        return None, ("missing_exam_dir", "Missing or unsafe training/vision_exam directory")
    index_data, _ = _read_json_file(exam_dir / "index.json")
    if not isinstance(index_data, dict):
        return None, ("invalid_exam_index", "Missing or invalid vision_exam/index.json")
    if index_data.get("exam_id") != prior_info["exam_id"]:
        return None, ("exam_id_mismatch", "vision_exam/index.json exam_id does not match prior metrics")
    index_val_sessions = _valid_name_list(index_data.get("validation_sessions"), allow_empty=False)
    if index_val_sessions is None:
        return None, ("invalid_exam_index", "vision_exam/index.json validation_sessions invalid")
    fixed_exam_cf = {n.casefold() for n in index_val_sessions}
    exam_sessions_dir = exam_dir / "sessions"
    if _path_exists_any(exam_sessions_dir):
        if not _safe_dir(exam_sessions_dir):
            return None, ("invalid_exam_dir", "Unsafe vision_exam/sessions directory")
        for child in exam_sessions_dir.iterdir():
            if child.is_dir():
                fixed_exam_cf.add(child.name.casefold())

    results_path = exam_dir / "results.jsonl"
    results_stat = _safe_regular_file(results_path, max_bytes=MAX_JSON_BYTES)
    if results_stat is None or results_stat.st_size <= 0:
        return None, ("missing_exam_history", "Missing or empty vision_exam/results.jsonl")
    raw_lines = results_path.read_bytes().splitlines(keepends=True)
    if not raw_lines:
        return None, ("missing_exam_history", "Empty vision_exam/results.jsonl")
    rows = []
    rows_by_offset = {}
    offset = 0
    for raw_line in raw_lines:
        if not raw_line.endswith(b"\n"):
            return None, ("invalid_exam_history", "Unterminated line in vision_exam/results.jsonl")
        try:
            row = json.loads(raw_line)
        except (UnicodeDecodeError, ValueError):
            return None, ("invalid_exam_history", "Invalid JSON line in vision_exam/results.jsonl")
        if not isinstance(row, dict) or row.get("exam_id") != prior_info["exam_id"]:
            return None, ("exam_id_mismatch", "Exam history line exam_id does not match prior model")
        row_time = row.get("time")
        if not _is_finite_number(row_time) or row_time <= 0:
            return None, ("invalid_exam_history", "Exam history line missing valid time")
        rows.append((offset, row))
        rows_by_offset[offset] = row
        offset += len(raw_line)

    latest_offset, latest_exam = rows[-1]
    exam_time = float(latest_exam["time"])
    if max(float(r["time"]) for _, r in rows) > exam_time:
        return None, ("invalid_exam_history", "Exam history timestamps are out of order")
    if latest_exam.get("regressed") is not True:
        return None, ("latest_exam_not_regressed", "Latest exam history row is not regressed=true")
    prev_score = latest_exam.get("previous_score")
    if not _is_finite_number(prev_score) or not math.isclose(
        float(prev_score), prior_info["exam_score"], rel_tol=0.0, abs_tol=1e-6
    ):
        return None, ("exam_baseline_score_mismatch", "Latest rejected exam previous_score disagrees with prior model")
    if exam_time <= prior_info["accepted_model_mtime"]:
        return None, ("exam_not_after_accepted_model", "Latest rejected exam time is not after accepted model")
    if latest_ts < exam_time - CLOCK_SKEW_SECONDS or latest_ts - exam_time > MAX_EXAM_TO_LATEST_SECONDS:
        return None, ("exam_latest_time_mismatch", "Latest exam history time does not match vision_latest.json")

    exam_adoptions = prior_info["metrics"].get("exam_adoptions")
    if isinstance(exam_adoptions, dict) and exam_adoptions:
        adoption_offsets = []
        for raw_key in exam_adoptions:
            if not isinstance(raw_key, str) or not raw_key.isdigit():
                return None, ("accepted_exam_mismatch", "Non-numeric offset in prior exam_adoptions")
            adoption_offsets.append(int(raw_key))
        adopted_offset = max(adoption_offsets)
        adopted_row = rows_by_offset.get(adopted_offset)
        if adopted_row is None or adopted_offset >= latest_offset:
            return None, ("accepted_exam_mismatch", "Prior exam_adoptions offset does not match an earlier exam row")
        adopted_score = adopted_row.get("score")
        adopted_time = float(adopted_row["time"])
        if (
            adopted_row.get("regressed") is True
            or not _is_finite_number(adopted_score)
            or not math.isclose(float(adopted_score), prior_info["exam_score"], rel_tol=0.0, abs_tol=1e-6)
            or adopted_time >= exam_time
            or adopted_time > prior_info["accepted_model_mtime"] + ACCEPTED_EXAM_CLOCK_SKEW_SECONDS
        ):
            return None, ("accepted_exam_mismatch", "Adopted exam history row disagrees with accepted prior model")
    else:
        matched_prior_row = any(
            row.get("regressed") is not True
            and _is_finite_number(row.get("score"))
            and math.isclose(float(row["score"]), prior_info["exam_score"], rel_tol=0.0, abs_tol=1e-6)
            and float(row["time"]) < exam_time
            and float(row["time"]) <= prior_info["accepted_model_mtime"] + ACCEPTED_EXAM_CLOCK_SKEW_SECONDS
            for _, row in rows[:-1]
        )
        if not matched_prior_row:
            return None, ("accepted_exam_not_found", "No prior non-regressed exam row matches accepted model")

    exam_v2_dir = training_dir / "vision_exam_v2"
    if _path_exists_any(exam_v2_dir):
        if not _safe_dir(exam_v2_dir):
            return None, ("invalid_exam_v2_dir", "Unsafe training/vision_exam_v2 directory")
        sel_path = exam_v2_dir / "selection.json"
        if _path_exists_any(sel_path):
            sel_record, _ = _read_json_file(sel_path)
            if not isinstance(sel_record, dict) or not isinstance(sel_record.get("state"), dict):
                return None, ("invalid_exam_v2_selection", "Invalid vision_exam_v2/selection.json")
            encoded_state = json.dumps(sel_record["state"], sort_keys=True, allow_nan=False).encode("utf8")
            expected_v2_sha = hashlib.sha256(encoded_state).hexdigest()
            if sel_record.get("sha256") != expected_v2_sha:
                return None, ("invalid_exam_v2_selection", "vision_exam_v2/selection.json checksum mismatch")
            parts = sel_record["state"].get("parts")
            if not isinstance(parts, list):
                return None, ("invalid_exam_v2_selection", "vision_exam_v2/selection.json parts invalid")
            for part in parts:
                if not isinstance(part, dict):
                    return None, ("invalid_exam_v2_selection", "Malformed part in vision_exam_v2/selection.json")
                for field in ("session", "name"):
                    val = part.get(field)
                    if isinstance(val, str) and val.strip():
                        fixed_exam_cf.add(val.strip().casefold())
        v2_results_path = exam_v2_dir / "results.jsonl"
        if _path_exists_any(v2_results_path):
            v2_stat = _safe_regular_file(v2_results_path, max_bytes=MAX_JSON_BYTES)
            if v2_stat is None:
                return None, ("invalid_exam_v2_history", "Unsafe vision_exam_v2/results.jsonl")
            for raw_line in v2_results_path.read_bytes().splitlines():
                if not raw_line.strip():
                    continue
                try:
                    v2_row = json.loads(raw_line)
                except (UnicodeDecodeError, ValueError):
                    return None, ("invalid_exam_v2_history", "Invalid JSON line in vision_exam_v2/results.jsonl")
                v2_time = v2_row.get("time") if isinstance(v2_row, dict) else None
                if _is_finite_number(v2_time) and float(v2_time) > latest_ts + MAX_EXAM_TO_LATEST_SECONDS:
                    return None, ("newer_exam_v2_result", "vision_exam_v2/results.jsonl has evaluation newer than rejection")

    return {"exam_time": exam_time, "fixed_exam_cf": fixed_exam_cf}, None


def _verify_attempt_snapshot(training_dir: Path, accepted_model_mtime: float, exam_time: float, latest_ts: float):
    attempt_path = training_dir / "vision_attempt.json"
    attempt_data, attempt_stat = _read_json_file(attempt_path)
    if attempt_stat is None:
        return None, ("missing_attempt_snapshot", "Missing or unsafe training/vision_attempt.json")
    if not isinstance(attempt_data, dict) or not attempt_data:
        return None, ("invalid_attempt_snapshot", "training/vision_attempt.json must be a non-empty JSON object")
    attempt_mtime = attempt_stat.st_mtime
    if attempt_mtime <= accepted_model_mtime:
        return None, ("attempt_not_after_accepted_model", "vision_attempt.json mtime is not after accepted model")
    if attempt_mtime < exam_time - CLOCK_SKEW_SECONDS:
        return None, ("attempt_before_exam", "vision_attempt.json mtime precedes latest rejected exam")
    if abs(attempt_mtime - latest_ts) > MAX_ATTEMPT_TO_LATEST_SECONDS:
        return None, ("attempt_time_mismatch", "vision_attempt.json mtime does not match vision_latest.json")

    max_allowed_mtime_ns = int((latest_ts + CLOCK_SKEW_SECONDS) * 1_000_000_000)
    attempt_sessions = {}
    attempt_feedback = {}
    for raw_key, raw_val in attempt_data.items():
        if not isinstance(raw_key, str):
            return None, ("invalid_attempt_entry", "Non-string key in vision_attempt.json")
        parts = raw_key.split("/")
        if len(parts) != 3 or parts[2] != "manifest.jsonl" or parts[0] not in ("sessions", "vision_feedback"):
            return None, ("invalid_attempt_entry", f"Unsupported key format in vision_attempt.json: {raw_key}")
        group, folder_name = parts[0], parts[1]
        if not _valid_folder_name(folder_name):
            return None, ("invalid_attempt_entry", f"Unsafe folder name in vision_attempt.json: {raw_key}")
        if group == "vision_feedback" and not folder_name.startswith("api_"):
            return None, ("invalid_attempt_entry", f"Non-api feedback key in vision_attempt.json: {raw_key}")
        if (
            not isinstance(raw_val, list)
            or len(raw_val) != 2
            or not _is_positive_int(raw_val[0])
            or not _is_positive_int(raw_val[1])
        ):
            return None, ("invalid_attempt_entry", f"Invalid [size, mtime_ns] in vision_attempt.json: {raw_key}")
        size, mtime_ns = raw_val[0], raw_val[1]
        if mtime_ns > max_allowed_mtime_ns:
            return None, ("attempt_manifest_after_rejection", f"Manifest mtime_ns exceeds rejection time: {raw_key}")
        cf = folder_name.casefold()
        target = attempt_sessions if group == "sessions" else attempt_feedback
        if cf in target:
            return None, ("duplicate_attempt_entry", f"Case-insensitive duplicate in vision_attempt.json: {raw_key}")
        target[cf] = (folder_name, size, mtime_ns)

    return {
        "attempt_mtime": attempt_mtime,
        "attempt_sessions": attempt_sessions,
        "attempt_feedback": attempt_feedback,
    }, None


def _scan_disk_manifests(group_dir: Path, *, feedback: bool) -> dict[str, tuple[str, int, int]] | None:
    if not _path_exists_any(group_dir):
        return {}
    if not _safe_dir(group_dir):
        return None
    found = {}
    for folder in group_dir.iterdir():
        if not _safe_dir(folder):
            continue
        if feedback and not folder.name.startswith("api_"):
            continue
        manifest = folder / "manifest.jsonl"
        st = _safe_regular_file(manifest)
        if st is None or st.st_size <= 0:
            continue
        found[folder.name.casefold()] = (folder.name, st.st_size, st.st_mtime_ns)
    return found


def plan_migration(base_dir: Path) -> dict:
    raw_base = Path(base_dir)
    try:
        base = raw_base.resolve(strict=True)
    except (OSError, RuntimeError):
        return _refusal(raw_base, raw_base / "vision-policy" / QUARANTINE_FILENAME, "missing_base_dir", "Base directory does not exist")
    if not _safe_dir(base):
        return _refusal(base, base / "vision-policy" / QUARANTINE_FILENAME, "missing_base_dir", "Base directory is not a safe directory")

    training_dir = base / "training"
    policy_dir = base / "vision-policy"
    quarantine_path = policy_dir / QUARANTINE_FILENAME
    if not _safe_dir(training_dir) or not _safe_dir(policy_dir):
        return _refusal(base, quarantine_path, "missing_directories", "Missing training or vision-policy directory")
    if _path_exists_any(quarantine_path):
        return _refusal(base, quarantine_path, "quarantine_already_exists", "vision_quarantine.json already exists")

    prior_info, err = _verify_prior_model(policy_dir)
    if err is not None:
        return _refusal(base, quarantine_path, err[0], err[1])

    latest_ts, err = _verify_latest_rejection(training_dir, prior_info["accepted_model_mtime"])
    if err is not None:
        return _refusal(
            base,
            quarantine_path,
            err[0],
            err[1],
            prior_sha256=prior_info["sha256"],
            accepted_model_mtime=prior_info["accepted_model_mtime"],
        )

    exam_info, err = _verify_exam_history(training_dir, prior_info, latest_ts)
    if err is not None:
        return _refusal(
            base,
            quarantine_path,
            err[0],
            err[1],
            prior_sha256=prior_info["sha256"],
            accepted_model_mtime=prior_info["accepted_model_mtime"],
            latest_timestamp=latest_ts,
        )

    attempt_info, err = _verify_attempt_snapshot(
        training_dir,
        prior_info["accepted_model_mtime"],
        exam_info["exam_time"],
        latest_ts,
    )
    if err is not None:
        return _refusal(
            base,
            quarantine_path,
            err[0],
            err[1],
            prior_sha256=prior_info["sha256"],
            accepted_model_mtime=prior_info["accepted_model_mtime"],
            latest_timestamp=latest_ts,
            exam_time=exam_info["exam_time"],
        )

    disk_sessions = _scan_disk_manifests(training_dir / "sessions", feedback=False)
    if disk_sessions is None:
        return _refusal(
            base,
            quarantine_path,
            "invalid_sessions_dir",
            "Unsafe training/sessions directory",
            prior_sha256=prior_info["sha256"],
            accepted_model_mtime=prior_info["accepted_model_mtime"],
            latest_timestamp=latest_ts,
            exam_time=exam_info["exam_time"],
            attempt_mtime=attempt_info["attempt_mtime"],
        )
    disk_feedback = _scan_disk_manifests(training_dir / "vision_feedback", feedback=True)
    if disk_feedback is None:
        return _refusal(
            base,
            quarantine_path,
            "invalid_feedback_dir",
            "Unsafe training/vision_feedback directory",
            prior_sha256=prior_info["sha256"],
            accepted_model_mtime=prior_info["accepted_model_mtime"],
            latest_timestamp=latest_ts,
            exam_time=exam_info["exam_time"],
            attempt_mtime=attempt_info["attempt_mtime"],
        )

    attempt_sessions = attempt_info["attempt_sessions"]
    attempt_feedback = attempt_info["attempt_feedback"]
    counts = _empty_counts()
    counts["attempt_sessions"] = len(attempt_sessions)
    counts["attempt_feedback_sessions"] = len(attempt_feedback)
    counts["attempt_total"] = len(attempt_sessions) + len(attempt_feedback)
    counts["disk_sessions"] = len(disk_sessions)
    counts["disk_feedback_sessions"] = len(disk_feedback)
    counts["excluded_newer_sessions"] = sum(1 for cf in disk_sessions if cf not in attempt_sessions)
    counts["excluded_newer_feedback"] = sum(1 for cf in disk_feedback if cf not in attempt_feedback)

    proven_human_items = []
    for cf, (_, expected_size, expected_mtime_ns) in attempt_sessions.items():
        if cf in prior_info["prior_train_cf"]:
            counts["excluded_prior_train"] += 1
            continue
        if cf in prior_info["prior_val_cf"]:
            counts["excluded_prior_validation"] += 1
            continue
        if cf in exam_info["fixed_exam_cf"]:
            counts["excluded_fixed_exam"] += 1
            continue
        disk_entry = disk_sessions.get(cf)
        if disk_entry is None or (disk_entry[1], disk_entry[2]) != (expected_size, expected_mtime_ns):
            counts["excluded_changed_or_missing_sessions"] += 1
            continue
        proven_human_items.append((expected_mtime_ns, disk_entry[0]))

    proven_fb_items = []
    for cf, (_, expected_size, expected_mtime_ns) in attempt_feedback.items():
        if cf in prior_info["prior_fb_cf"]:
            counts["excluded_prior_feedback"] += 1
            continue
        if prior_info["unattributed_prior_feedback"]:
            return _refusal(
                base,
                quarantine_path,
                "unattributed_prior_feedback",
                "Prior metrics had feedback frames without feedback session split lists",
                prior_sha256=prior_info["sha256"],
                accepted_model_mtime=prior_info["accepted_model_mtime"],
                latest_timestamp=latest_ts,
                exam_time=exam_info["exam_time"],
                attempt_mtime=attempt_info["attempt_mtime"],
                counts=counts,
            )
        disk_entry = disk_feedback.get(cf)
        if disk_entry is None or (disk_entry[1], disk_entry[2]) != (expected_size, expected_mtime_ns):
            counts["excluded_changed_or_missing_feedback"] += 1
            continue
        proven_fb_items.append((expected_mtime_ns, disk_entry[0]))

    proven_sessions = [name for _, name in sorted(proven_human_items, key=lambda item: (item[0], item[1].casefold()))]
    proven_feedback = [name for _, name in sorted(proven_fb_items, key=lambda item: (item[0], item[1].casefold()))]
    counts["proven_sessions"] = len(proven_sessions)
    counts["proven_feedback_sessions"] = len(proven_feedback)

    if not proven_sessions and not proven_feedback:
        return _refusal(
            base,
            quarantine_path,
            "no_proven_sessions",
            "No unchanged rejected sessions remain after exclusions",
            prior_sha256=prior_info["sha256"],
            accepted_model_mtime=prior_info["accepted_model_mtime"],
            latest_timestamp=latest_ts,
            exam_time=exam_info["exam_time"],
            attempt_mtime=attempt_info["attempt_mtime"],
            counts=counts,
        )

    batch = {
        "id": _batch_id(proven_sessions, proven_feedback),
        "sessions": proven_sessions,
        "feedback_sessions": proven_feedback,
        "rejected_baselines": [prior_info["sha256"]],
        "reason": "regressed",
        "rejected_at": latest_ts,
    }
    payload = {
        "version": QUARANTINE_VERSION,
        "batches": [batch],
    }
    return {
        "proven": True,
        "applied": False,
        "status": "ready",
        "reason": None,
        "detail": "Legacy rejection proven and ready for quarantine migration",
        "base_dir": str(base),
        "quarantine_path": str(quarantine_path),
        "prior_sha256": prior_info["sha256"],
        "accepted_model_mtime": prior_info["accepted_model_mtime"],
        "latest_timestamp": latest_ts,
        "exam_time": exam_info["exam_time"],
        "attempt_mtime": attempt_info["attempt_mtime"],
        "counts": counts,
        "quarantine_payload": payload,
    }


def _atomic_create_absent(path: Path, text: str) -> None:
    stream = tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=".vision_quarantine.",
        suffix=".tmp",
        delete=False,
        mode="w",
        encoding="utf8",
    )
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        if os.name == "nt":
            os.rename(temp, path)
        else:
            os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def apply_migration(base_dir: Path) -> dict:
    plan = plan_migration(base_dir)
    if not plan["proven"]:
        return plan
    quarantine_path = Path(plan["quarantine_path"])
    if _path_exists_any(quarantine_path):
        return _refusal(
            Path(plan["base_dir"]),
            quarantine_path,
            "quarantine_already_exists",
            "vision_quarantine.json already exists",
            prior_sha256=plan["prior_sha256"],
            accepted_model_mtime=plan["accepted_model_mtime"],
            latest_timestamp=plan["latest_timestamp"],
            exam_time=plan["exam_time"],
            attempt_mtime=plan["attempt_mtime"],
            counts=plan["counts"],
        )
    text = json.dumps(plan["quarantine_payload"], indent=2, allow_nan=False)
    try:
        _atomic_create_absent(quarantine_path, text)
    except FileExistsError:
        return _refusal(
            Path(plan["base_dir"]),
            quarantine_path,
            "quarantine_already_exists",
            "vision_quarantine.json appeared before atomic publish",
            prior_sha256=plan["prior_sha256"],
            accepted_model_mtime=plan["accepted_model_mtime"],
            latest_timestamp=plan["latest_timestamp"],
            exam_time=plan["exam_time"],
            attempt_mtime=plan["attempt_mtime"],
            counts=plan["counts"],
        )
    applied = dict(plan)
    applied["applied"] = True
    applied["status"] = "applied"
    applied["detail"] = "Atomically created vision-policy/vision_quarantine.json"
    return applied


def _format_summary(result: dict, *, apply: bool) -> str:
    mode = "APPLY" if apply else "DRY-RUN"
    lines = [
        f"Mode: {mode}",
        f"Status: {result['status']} (proven={result['proven']}, applied={result['applied']})",
        f"Detail: {result['detail']}",
        f"Base: {result['base_dir']}",
        f"Target: {result['quarantine_path']}",
    ]
    if result["reason"] is not None:
        lines.append(f"Reason: {result['reason']}")
    if result["prior_sha256"] is not None:
        lines.append(f"Prior SHA-256: {result['prior_sha256']}")
    if result["accepted_model_mtime"] is not None:
        lines.append(
            f"Times: accepted={result['accepted_model_mtime']:.3f} "
            f"exam={result['exam_time']} latest={result['latest_timestamp']} attempt={result['attempt_mtime']}"
        )
    counts = result["counts"]
    lines.append(
        f"Manifests: attempt={counts['attempt_total']} "
        f"(sessions={counts['attempt_sessions']}, feedback={counts['attempt_feedback_sessions']}) "
        f"disk=(sessions={counts['disk_sessions']}, feedback={counts['disk_feedback_sessions']})"
    )
    lines.append(
        f"Excluded: prior_train={counts['excluded_prior_train']} "
        f"prior_val={counts['excluded_prior_validation']} "
        f"fixed_exam={counts['excluded_fixed_exam']} "
        f"prior_fb={counts['excluded_prior_feedback']} "
        f"newer_sessions={counts['excluded_newer_sessions']} "
        f"newer_fb={counts['excluded_newer_feedback']} "
        f"changed_or_missing_sessions={counts['excluded_changed_or_missing_sessions']} "
        f"changed_or_missing_fb={counts['excluded_changed_or_missing_feedback']}"
    )
    lines.append(
        f"Proven: sessions={counts['proven_sessions']} feedback_sessions={counts['proven_feedback_sessions']}"
    )
    payload = result.get("quarantine_payload")
    if isinstance(payload, dict) and payload.get("batches"):
        batch = payload["batches"][0]
        lines.append(
            f"Batch: id={batch['id']} reason={batch['reason']} "
            f"rejected_at={batch['rejected_at']} baselines={len(batch['rejected_baselines'])}"
        )
    if not apply:
        lines.append("Dry-run only: no files were created or modified.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Guarded offline migration of a proven legacy vision rejection into vision_quarantine.json."
    )
    parser.add_argument("--base", type=Path, default=None)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    try:
        base_dir = args.base if args.base is not None else _default_base()
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    result = apply_migration(base_dir) if args.apply else plan_migration(base_dir)
    if args.as_json:
        print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(_format_summary(result, apply=args.apply))
    return 0 if result["proven"] and (not args.apply or result["applied"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
