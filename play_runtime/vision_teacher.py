"""Manual opt-in grading for neural training. No model or classifier imports."""
from bisect import bisect_left
import hashlib
import inspect
import json
import math
from pathlib import Path
import re
import runpy
from tempfile import NamedTemporaryFile
import threading
import time
from typing import Callable

from . import demo_teacher, exalted_rewards
from .vision_exam import _child


_ACTION = re.compile(r"move_(up|down|left|right)|mouse_(left|right|middle|x1|x2)|dodge|skill_[0-9]{1,2}")
_QUARANTINE_FILE = "vision_quarantine.json"
_PROGRESS_INTERVAL = 0.25


class _Stopped(Exception):
    pass


def _unique_names(items):
    seen, result = set(), []
    if not isinstance(items, list):
        return result
    for item in items:
        if isinstance(item, str):
            name = item.strip()
            if name and name.casefold() not in seen:
                seen.add(name.casefold())
                result.append(name)
    return result


def _feedback_folders(root):
    base = _child(root, "vision_feedback")
    if not base.exists():
        return []
    ordered = []
    for folder in base.iterdir():
        if not folder.name.startswith("api_"):
            continue
        manifest = folder / "manifest.jsonl"
        if (manifest.is_file() and manifest.resolve() == manifest
                and manifest.stat().st_nlink == 1):
            ordered.append((manifest.stat().st_mtime_ns, folder))
    return [p for _, p in sorted(ordered)]


def _load_quarantine(root):
    path = _child(_child(root.parent, "vision-policy"), _QUARANTINE_FILE)
    if not path.exists():
        return []
    if not path.is_file():
        raise ValueError("Invalid quarantine store")
    raw = json.loads(path.read_bytes())
    if not isinstance(raw, dict) or not isinstance(raw.get("batches"), list):
        raise ValueError("Invalid quarantine store")
    batches = []
    for entry in raw["batches"]:
        if not isinstance(entry, dict):
            continue
        batch_id = entry.get("id")
        if not isinstance(batch_id, str) or not batch_id.strip():
            continue
        sessions = _unique_names(entry.get("sessions", []))
        feedback_sessions = _unique_names(entry.get("feedback_sessions", []))
        if not sessions and not feedback_sessions:
            continue
        rejected_raw = entry.get("rejected_baselines", [])
        if not isinstance(rejected_raw, list):
            raise ValueError("Invalid quarantine store")
        rejected = [
            b for b in rejected_raw
            if isinstance(b, str) and b.strip()
        ]
        batches.append(dict(
            id=batch_id,
            sessions=sessions,
            feedback_sessions=feedback_sessions,
            rejected_baselines=rejected,
        ))
    return batches


def _plan_active_human(root, training, heldout, prior):
    if prior is None:
        return list(training)
    accepted_human_cf = {n.casefold() for n in _unique_names(prior.get("train_sessions", []))}
    accepted_human_cf.update(n.casefold() for n in _unique_names(prior.get("tuning_sessions", [])))
    accepted_fb_cf = {n.casefold() for n in _unique_names(prior.get("feedback_train_sessions", []))}
    accepted_fb_cf.update(n.casefold() for n in _unique_names(prior.get("feedback_eval_sessions", [])))
    heldout_cf = {p.name.casefold() for p in heldout} | {
        n.casefold() for n in _unique_names(prior.get("validation_sessions", []))
    }
    quarantined = _load_quarantine(root)
    quarantined_human_cf = {n.casefold() for b in quarantined for n in b["sessions"]}
    quarantined_fb_cf = {n.casefold() for b in quarantined for n in b["feedback_sessions"]}
    fresh_human = [
        p for p in training
        if p.name.casefold() not in accepted_human_cf
        and p.name.casefold() not in heldout_cf
        and p.name.casefold() not in quarantined_human_cf
    ]
    feedback_folders = _feedback_folders(root)
    fresh_fb = [
        p for p in feedback_folders
        if p.name.casefold() not in accepted_fb_cf
        and p.name.casefold() not in quarantined_fb_cf
    ]
    if fresh_human or fresh_fb:
        return fresh_human
    human_by_cf = {
        p.name.casefold(): p for p in training
        if p.name.casefold() not in accepted_human_cf and p.name.casefold() not in heldout_cf
    }
    fb_by_cf = {
        p.name.casefold(): p for p in feedback_folders
        if p.name.casefold() not in accepted_fb_cf
    }
    baseline_sha = prior.get("sha256")
    if isinstance(baseline_sha, str) and baseline_sha:
        for batch in quarantined:
            b_human = [human_by_cf[n.casefold()] for n in batch["sessions"] if n.casefold() in human_by_cf]
            b_fb = [fb_by_cf[n.casefold()] for n in batch["feedback_sessions"] if n.casefold() in fb_by_cf]
            if (b_human or b_fb) and baseline_sha not in batch["rejected_baselines"]:
                return b_human
    return []


def _split(root):
    """Read-only mirror of vision_policy._exam_split, without loading torch."""
    base = _child(root, "sessions")
    ordered = []
    for folder in base.iterdir():
        manifest = folder / "manifest.jsonl"
        if (manifest.is_file() and manifest.resolve() == manifest
                and manifest.stat().st_nlink == 1):
            ordered.append((manifest.stat().st_mtime_ns, folder))
    folders = [p for _, p in sorted(ordered)]
    metrics = _child(_child(root.parent, "vision-policy"), "metrics.json")
    prior = json.loads(metrics.read_bytes()) if metrics.exists() else None
    if prior is not None and not isinstance(prior, dict):
        raise ValueError
    exam = _child(root, "vision_exam")
    excluded = set()
    if exam.exists():
        index = json.loads(_child(exam, "index.json").read_bytes())
        frozen = index["validation_sessions"]
        excluded.update(v for k, v in index["files"].items() if k.lower().endswith(".jpg"))
    elif prior is not None:
        if "exam" in prior:
            raise ValueError
        frozen = prior["validation_sessions"]
    else:
        frozen = [p.name for p in folders[len(folders)*4//5:]]
    if not isinstance(frozen, list) or not frozen:
        raise ValueError
    pinned = {name.casefold() for name in frozen}
    available = [p for p in folders if p.name.casefold() not in pinned]
    if prior is None:
        cut = 1 if len(available) == 1 else len(available)*4//5
        training = available[:cut]
    else:
        train, val = ([n.casefold() for n in prior[field]]
                      for field in ("train_sessions", "validation_sessions"))
        known = set(train + val)
        if not train or not val or len(known) != len(train + val) or pinned.intersection(train):
            raise ValueError
        fresh = [p for p in available if p.name.casefold() not in known]
        training = [p for p in available if p.name.casefold() in train] + fresh
    heldout = set(folders).difference(training)
    active = _plan_active_human(root, training, heldout, prior)
    return reversed(active), heldout, excluded


def _rows(folder, check, heldout=False):
    frames = _child(folder, "frames")
    with _child(folder, "manifest.jsonl").open("rb") as stream:
        for line in stream:
            check()
            try:
                row = json.loads(line)
                rel = Path(row["frame"])
                if rel.parent != Path("frames") or rel.suffix.lower() != ".jpg":
                    continue
                path = _child(frames, rel.name)
                if heldout:
                    yield hashlib.sha256(path.read_bytes()).hexdigest()
                    continue
                t, actions = float(row["t"]), row["actions"]
                if ("reward" in row or not math.isfinite(t)
                        or not re.fullmatch(r"frame_[0-9]{8}\.jpg", rel.name)
                        or not isinstance(actions, list)
                        or not all(_ACTION.fullmatch(a) for a in actions)):
                    continue
                cursor = row.get("cursor")
                if not (isinstance(cursor, list) and len(cursor) == 2 and all(
                        type(v) in (int, float) and 0 <= v <= 1 for v in cursor)):
                    cursor = None
                yield row.get("segment"), (t, path, "+".join(sorted(set(actions))), cursor)
            except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
                continue


def _timelines(root, check, report, weights, v2_excluded=()):
    training, heldout, excluded = _split(root)
    excluded.update(v2_excluded)
    for folder in heldout:
        excluded.update(_rows(folder, check, heldout=True))
    for digest in excluded:
        weights.pop(digest, None)
    for folder in training:
        segments = []
        for segment, row in _rows(folder, check):
            if not segments or segment != segments[-1][0]:
                segments.append((segment, []))
            segments[-1][1].append(row)
        candidates = []
        for _, rows in segments:
            rows.sort(key=lambda r: r[0])
            times = [r[0] for r in rows]
            for k, (t, _, label, _) in enumerate(rows):
                if not demo_teacher._category(label):
                    continue
                i, j = bisect_left(times, t-.4), bisect_left(times, t+.35)
                if j < len(rows) and times[i] <= t-.15 and times[j] <= t+.65:
                    candidates.append((rows[i], rows[k], rows[j]))
        # Spread each batch across the recording. Retry skipped/masked windows
        # only while the shared teacher still has budget.
        while candidates:
            check()
            budget = 100 - report["graded"] - report["cached"]
            if budget <= 0 or report.get("failed"):
                return
            count = min(budget, len(candidates))
            indices = {(2*k+1)*len(candidates)//(2*count) for k in range(count)}
            for index in sorted(indices):
                check()
                timeline = []
                for t, path, label, cursor in candidates[index]:
                    try:
                        digest = hashlib.sha256(_child(path.parent, path.name).read_bytes()).digest()
                    except (OSError, ValueError):
                        break
                    if digest.hex() in excluded:
                        break
                    timeline.append((t, path, digest, label, digest.hex(), cursor))
                if len(timeline) == 3:
                    yield timeline
            candidates = [c for i, c in enumerate(candidates) if i not in indices]


def _call_prepare(prepare_fn, root, on_status, check):
    try:
        params = inspect.signature(prepare_fn).parameters
    except (TypeError, ValueError):
        return prepare_fn(root)
    kwargs = {}
    if "on_status" in params:
        kwargs["on_status"] = on_status
    if "check" in params:
        kwargs["check"] = check
    if kwargs:
        return prepare_fn(root, **kwargs)
    return prepare_fn(root)


def _format_api_status(graded, cached, failed_count):
    text = f"API 채점 {graded}/100 (상한)"
    if cached > 0:
        text = f"{text} 캐시 {cached}"
    if failed_count > 0:
        text = f"{text} 실패 {failed_count}"
    return text


def grade(root: Path, cancel: threading.Event | None = None,
          status: Callable[[str], None] | None = None) -> dict:
    """Called only by the explicitly enabled manual training action."""
    result = {"teacher": demo_teacher.Run(None).report}
    weights = {}
    last_message = None
    in_api_stage = False
    last_api_state = (0, 0, 0)
    last_cache_emit_at = 0.0

    def emit(text):
        nonlocal last_message
        if status is None or not text or text == last_message:
            return
        last_message = text
        status(text)

    def sync_api_progress(force=False):
        nonlocal last_api_state, last_cache_emit_at
        if not in_api_stage:
            return
        report = result.get("teacher")
        if not isinstance(report, dict):
            return
        graded = int(report.get("graded", 0) or 0)
        cached = int(report.get("cached", 0) or 0)
        failed = bool(report.get("failed"))
        attempts = int(report.get("attempts", 0) or 0)
        failed_count = max(1, attempts - graded) if failed else 0
        state = (graded, cached, failed_count)
        if state == last_api_state:
            return
        if graded == 0 and cached == 0 and failed_count == 0:
            return
        changed_primary = (graded != last_api_state[0]) or (failed_count != last_api_state[2])
        now = time.monotonic()
        if not force and not changed_primary and now - last_cache_emit_at < _PROGRESS_INTERVAL:
            return
        last_api_state = state
        last_cache_emit_at = now
        emit(_format_api_status(graded, cached, failed_count))

    def check():
        if cancel is not None and cancel.is_set():
            raise _Stopped
        sync_api_progress()

    def progress(_message):
        sync_api_progress()

    def timelines():
        yield from _timelines(root, check, result["teacher"], weights, v2_excluded)

    try:
        check()
        root = Path(root).absolute()
        if root.resolve(strict=True) != root:
            raise ValueError
        emit("학습 자료 확인 중")
        target = _child(root, "vision_teacher_weights.json")
        _child(root, "demo_teacher_v1.json")
        if target.exists():
            try:
                saved = json.loads(target.read_bytes())
            except (ValueError, RecursionError):
                saved = {}
            if isinstance(saved, dict):
                weights.update((k, float(v)) for k, v in saved.items()
                               if re.fullmatch("[0-9a-f]{64}", k)
                               and type(v) in (int, float) and .25 <= v <= 6)
        check()
        emit("시험 분리 준비 중")
        exam_v2 = runpy.run_path(Path(__file__).with_name("vision_exam_v2.py"),
                                 run_name="play_runtime.vision_exam_v2")
        v2_excluded = _call_prepare(exam_v2["prepare"], root, emit, check)
        for digest in v2_excluded:
            weights.pop(digest, None)
        check()
        emit("API 채점 준비 중")
        in_api_stage = True
        last_cache_emit_at = time.monotonic()
        try:
            for _, digest, weight in demo_teacher.weights(root, timelines(), result, check, progress):
                sync_api_progress()
                if not result["teacher"].get("failed") and math.isfinite(weight):
                    weights[digest] = max(.25, min(6., float(weight)))
            sync_api_progress(force=True)
        finally:
            in_api_stage = False
        if (not result["teacher"].get("failed")
                and "API 키" in str(result["teacher"].get("status", ""))):
            emit("API 키 없음 로컬 학습만 진행")
        check()
        emit("채점 가중치 저장 중")
        tmp = NamedTemporaryFile(dir=root, delete=False, mode="w", encoding="ascii")
        temp = Path(tmp.name)
        try:
            with tmp:
                json.dump(weights, tmp)
            check()
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
        check()
        emit("경제 보상 반영 중")
        economy = exalted_rewards.evaluate_evidence(root)
        result["teacher"]["economy_points"] = economy["total_points"]
        result["teacher"]["economy_digests"] = len(economy["points_by_digest"])
    except _Stopped:
        result["teacher"]["cancelled"] = True
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, OverflowError):
        result["teacher"]["failed"] = True
    report = result["teacher"]
    if "status" in report:
        report["status"] = report["status"].replace(" · ", " ")
    return report
