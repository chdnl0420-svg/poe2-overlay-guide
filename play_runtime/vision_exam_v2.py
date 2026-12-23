"""Future-only human holdout. Call prepare serially between recordings, before training."""
import json
import math
import os
import re
import runpy
import tempfile
import time
from pathlib import Path

_exam = runpy.run_path(Path(__file__).with_name("vision_exam.py"))
_child = _exam["_child"]
_digest = _exam["_digest"]
_fixed_inference = _exam["_fixed_inference"]
_scan = _exam["_scan"]
_score = _exam["_score"]

_ACTION = re.compile(r"move_(up|down|left|right)|mouse_(left|right|middle|x1|x2)|dodge|skill_[0-9]{1,2}")

REQUIRED = 20
METHODS = ("roll", "walk", "escape_shot")


def _encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def _write(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(_encode(value))
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)


def _base(root):
    return _child(Path(root).resolve(), "vision_exam_v2")


def _load(base):
    path = _child(base, "selection.json")
    if not path.exists():
        if base.exists() and any(base.iterdir()):
            raise ValueError("Missing exam selection")
        return None
    record = json.loads(path.read_bytes())
    state = record["state"]
    if record["sha256"] != _digest(_encode(state)):
        raise ValueError("Changed selection")
    for part in state["parts"]:
        if _scan(base, [part["name"]]) != part["index"]:
            raise ValueError("Changed exam sample")
    return state


def _held(state):
    return {h for part in state["parts"] for h in part["excluded"]}


def excluded(root):
    """Read-only for teachers, including the pre-context gap."""
    state = _load(_base(root))
    return _held(state) if state else set()


def _status(state):
    parts = state["parts"]
    n = sum(p["events"] for p in parts)
    methods = {k: dict(expected=0, matched=0) for k in METHODS}
    for part in parts:
        counts = part.get("methods", {"roll": part["events"]})
        if sum(counts.values()) != part["events"]:
            raise ValueError("Invalid method counts")
        for k, count in counts.items():
            methods[k]["expected"] += count
    return dict(ready=n >= REQUIRED, expected=n, required=REQUIRED, methods=methods,
                score=None, action=0., attack=0., aim=0., dodge=0.,
                matched=0, predicted=0, precision=0., recall=0.,
                exam_id=_digest(_encode(parts)))


def display(status):
    return dict(title="새 시험" if status["ready"] else "새 시험 준비 중",
                progress=f"회피 {status['expected']}/{status.get('required', REQUIRED)}회",
                dodge="표본 부족" if not status["ready"] else
                ("평가 대기" if status["score"] is None else f"{status['dodge']:.2f}"),
                history="기존 시험", collapsed=True, history_path="vision_exam/results.jsonl")


def _annotation(value, actions, previous):
    if not isinstance(value, dict):
        return None
    kind, key = value.get("kind"), value.get("action")
    if not isinstance(key, str) or key not in actions or key in previous:
        return None
    if ((kind == "walk" and key.startswith("move_")) or
            (kind == "escape_shot" and key.startswith("skill_"))) and _ACTION.fullmatch(key):
        return dict(kind=kind, action=key)


def _rows(folder, *, annotated=False):
    """Mirror policy human rows, including idle frames, without loading ML dependencies."""
    rows = []
    with _child(folder, "manifest.jsonl").open("rb") as stream:
        for line in stream:
            try:
                row = json.loads(line)
                t, keys = float(row["t"]), row["actions"]
                if ("reward" in row or not math.isfinite(t) or not isinstance(keys, list)
                        or not all(isinstance(k, str) and _ACTION.fullmatch(k) for k in keys)):
                    continue
                frame = row["frame"]
                if not isinstance(frame, str):
                    continue
                parts = frame.replace("\\", "/").split("/")
                if len(parts) != 2 or parts[0] != "frames":
                    continue
                path = _child(_child(folder, "frames"), parts[1])
                if path.suffix.lower() != ".jpg" or not path.is_file():
                    continue
                xy = row.get("cursor")
                if not (isinstance(xy, list) and len(xy) == 2 and all(
                        type(x) in (int, float) and 0 <= x <= 1 for x in xy)):
                    xy = [math.nan, math.nan]
                item = (t, path, sorted(set(keys)), xy, row.get("segment"))
                rows.append(item + (row.get("evasion"),) if annotated else item)
            except (KeyError, TypeError, ValueError, OverflowError, OSError, RuntimeError):
                continue
    rows.sort(key=lambda row: row[0])
    if annotated:
        for offset, span in _spans(rows):
            previous = ()
            for i, row in enumerate(span, offset):
                rows[i] = row[:5] + (_annotation(row[5], row[2], previous),)
                previous = row[2]
    return rows


def _spans(rows):
    start = 0
    for i in range(1, len(rows)):
        if rows[i][4] != rows[i-1][4] or rows[i][0] - rows[i-1][0] > .5:
            yield start, rows[start:i]
            start = i
    yield start, rows[start:]


def _reserve(base, folder, offset, rows, hashes, prior):
    flags = ["dodge" in row[2] for row in rows]
    rolls = [i for i, down in enumerate(flags) if down and (not i or not flags[i-1])]
    attempts = {i: row[5] for i, row in enumerate(rows) if row[5]}
    edges = sorted(rolls + list(attempts))
    limit = len(edges) // 4
    if not limit:
        return
    # Start on a neutral frame. Keep five preceding frames out of motion context.
    start = max(len(rows) - len(rows)//4, edges[-limit-1] + 6)
    while start < len(rows) and (flags[start] or start in attempts):
        start += 1
    count = sum(i >= start for i in edges)
    if not count:
        return
    held = set(hashes[start-5:])
    if held & (prior | set(hashes[:start-5])) or len(held) != len(rows)-start+5:
        return
    name = _digest(_encode([folder.name, offset, hashes]))
    with tempfile.TemporaryDirectory(dir=base) as tmp:
        stage = Path(tmp)
        target = stage / name
        (target / "frames").mkdir(parents=True)
        with (target / "manifest.jsonl").open("wb") as stream:
            for i in range(start, len(rows)):
                t, path, actions, xy, _, annotation = rows[i]
                raw = path.read_bytes()
                if _digest(raw) != hashes[i]:
                    raise ValueError("Recording changed")
                frame = f"frames/{i}.jpg"
                (target / frame).write_bytes(raw)
                row = dict(t=t, frame=frame, actions=actions)
                if annotation:
                    row["evasion"] = annotation
                if all(0 <= x <= 1 for x in xy):
                    row["cursor"] = xy
                stream.write(_encode(row) + b"\n")
        index = _scan(stage, [name])
        dest = _child(base, name)
        if dest.exists():
            if _scan(base, [name]) != index:
                raise ValueError("Conflicting snapshot")
        else:
            target.rename(dest)
    part = dict(name=name, index=index, events=count, excluded=sorted(held),
                session=folder.name, offset=offset+start)
    counts = dict.fromkeys(METHODS, 0)
    counts["roll"] = sum(i >= start for i in rolls)
    for i, annotation in attempts.items():
        if i >= start:
            counts[annotation["kind"]] += 1
    if counts["roll"] != count:
        part["methods"] = counts
    return part


def prepare(root: Path) -> set:
    base = _base(root)
    base.mkdir(parents=True, exist_ok=True)
    state = _load(base)
    sessions = _child(base.parent, "sessions")
    folders = sorted((p for p in sessions.iterdir() if p.is_dir()),
                     key=lambda p: p.name.casefold()) if sessions.exists() else []
    first = state is None
    if first:
        state = dict(seen=[], hashes=[], parts=[])
    seen, prior = set(state["seen"]), set(state["hashes"])
    changed = first
    for folder in folders:
        if _status(state)["ready"]:
            break
        key = folder.name.casefold()
        if key in seen:
            continue
        seen.add(key)
        changed = True
        manifest = _child(_child(sessions, folder.name), "manifest.jsonl")
        if not manifest.is_file():
            continue
        rows = _rows(folder, annotated=True)
        for offset, span in _spans(rows):
            hashes = [_digest(row[1].read_bytes()) for row in span]
            if not first and not _status(state)["ready"]:
                part = _reserve(base, folder, offset, span, hashes, prior)
                if part:
                    state["parts"].append(part)
            prior.update(hashes)
    if changed:
        state.update(seen=sorted(seen), hashes=sorted(prior))
        _write(base / "selection.json", dict(state=state, sha256=_digest(_encode(state))))
    status = _status(state)
    path = _child(base, "status.json")
    old = json.loads(path.read_bytes()) if path.exists() else {}
    if old.get("exam_id") != status["exam_id"]:
        _write(path, status)
    elif "methods" not in old:
        status["methods"]["roll"]["matched"] = old.get("matched", 0)
        _write(path, dict(old, methods=status["methods"]))
    return _held(state)


def _matches(events, times, predictions):
    from collections import deque
    pending = {}
    for t, kind, key in events:
        pending.setdefault(key, deque()).append((t, kind))
    hits = dict(walk=0, escape_shot=0)
    previous = set()
    for t, actions in zip(times, predictions):
        current = set(actions)
        for key in current - previous:
            queue = pending.get(key)
            while queue and queue[0][0] < t - .25:
                queue.popleft()
            if queue and queue[0][0] <= t + .25:
                hits[queue.popleft()[1]] += 1
        previous = current
    return hits


def _grade_attempts(folders, predictions, methods):
    offset = 0
    counts = dict(walk=0, escape_shot=0)
    for folder in folders:
        for _, rows in _spans(_rows(folder, annotated=True)):
            events = [(r[0], r[5]["kind"], r[5]["action"]) for r in rows if r[5]]
            for _, kind, _ in events:
                counts[kind] += 1
            end = offset + len(rows)
            hits = _matches(events, [r[0] for r in rows], predictions[offset:end])
            for kind, count in hits.items():
                methods[kind]["matched"] += count
            offset = end
    if offset != len(predictions) or any(counts[k] != methods[k]["expected"] for k in counts):
        raise ValueError("Invalid evasion sample")


def evaluate(root, model, keys, net, policy):
    base = _base(root)
    state = _load(base)
    if state is None:
        prepare(root)
        state = _load(base)
    status = _status(state)
    if not status["ready"]:
        return status
    folders = [base / part["name"] for part in state["parts"]]
    with _fixed_inference(net) as isolate:
        encoder = isolate(net)
        data = policy["_extract"](folders, encoder, next(encoder.parameters()).device)
        if sum(len(x) for x, _, _ in data) != sum(p["index"]["frames"] for p in state["parts"]):
            raise ValueError("Incomplete exam extraction")
        methods = status["methods"]
        mixed = methods["roll"]["expected"] != status["expected"]
        predictions = []
        options = dict(predictions=predictions) if mixed else {}
        metrics = policy["_evaluate"](isolate(model), keys, data, (), **options)
    events = metrics["dodge_events"]
    n, m, p = (events[k] for k in ("expected", "matched", "predicted"))
    if n != methods["roll"]["expected"] or not 0 <= m <= min(n, p):
        raise ValueError("Invalid event counts")
    methods["roll"]["matched"] = m
    if mixed:
        _grade_attempts(folders, predictions, methods)
        # Only rolls have identifiable false positives outside demonstrated attempts.
        extra = methods["walk"]["matched"] + methods["escape_shot"]["matched"]
        n, m, p = status["expected"], m + extra, p + extra
    status.update(_score(dict(metrics, dodge_recall=2*m/(n+p))),
                  matched=m, predicted=p, precision=100*m/max(1, p), recall=100*m/n)
    history = _child(base, "results.jsonl")
    previous = None
    if history.exists():
        for line in reversed(history.read_bytes().splitlines()):
            row = json.loads(line)
            if row["exam_id"] == status["exam_id"]:
                previous = row["score"]
                break
    status.update(previous_score=previous, new_score=status["score"])
    with history.open("ab") as stream:
        stream.write(_encode(dict(status, time=time.time())) + b"\n")
    _write(_child(base, "status.json"), status)
    return status
