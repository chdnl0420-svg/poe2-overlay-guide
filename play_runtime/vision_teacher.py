"""Manual opt-in grading for neural training. No model or classifier imports."""
from bisect import bisect_left
import hashlib
import json
import math
from pathlib import Path
import re
import runpy
from tempfile import NamedTemporaryFile
import threading
from typing import Callable

from . import demo_teacher
from .vision_exam import _child


_ACTION = re.compile(r"move_(up|down|left|right)|mouse_(left|right|middle|x1|x2)|dodge|skill_[0-9]{1,2}")


class _Stopped(Exception):
    pass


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
        # _exam_split always has a frozen fallback at this point.
        training = [p for p in available if p.name.casefold() in train] + fresh
    return reversed(training), set(folders).difference(training), excluded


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


def grade(root: Path, cancel: threading.Event, status: Callable[[str], None]) -> dict:
    """Called only by the explicitly enabled manual training action."""
    result = {"teacher": demo_teacher.Run(None).report}
    weights = {}

    def check():
        if cancel.is_set():
            raise _Stopped

    def progress(message):
        status("API 채점 " + message.split()[-1])

    def timelines():
        yield from _timelines(root, check, result["teacher"], weights, v2_excluded)

    try:
        check()
        root = root.absolute()
        if root.resolve(strict=True) != root:
            raise ValueError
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
        exam_v2 = runpy.run_path(Path(__file__).with_name("vision_exam_v2.py"),
                                 run_name="play_runtime.vision_exam_v2")
        v2_excluded = exam_v2["prepare"](root)
        for digest in v2_excluded:
            weights.pop(digest, None)
        check()
        for _, digest, weight in demo_teacher.weights(root, timelines(), result, check, progress):
            if not result["teacher"].get("failed") and math.isfinite(weight):
                weights[digest] = max(.25, min(6., float(weight)))
        check()
        tmp = NamedTemporaryFile(dir=root, delete=False, mode="w", encoding="ascii")
        temp = Path(tmp.name)
        try:
            with tmp:
                json.dump(weights, tmp)
            check()
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)
    except _Stopped:
        result["teacher"]["cancelled"] = True
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError, OverflowError):
        result["teacher"]["failed"] = True
    report = result["teacher"]
    if "status" in report:
        report["status"] = report["status"].replace(" · ", " ")
    return report
