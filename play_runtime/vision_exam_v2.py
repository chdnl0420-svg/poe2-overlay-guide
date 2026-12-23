"""Future-only human holdout. Call prepare serially between recordings, before training."""
from contextlib import contextmanager
import json
import math
import os
import re
import runpy
import shutil
import stat
import time
import uuid
from pathlib import Path, PureWindowsPath

_exam = runpy.run_path(Path(__file__).with_name("vision_exam.py"))
_child = _exam["_child"]
_digest = _exam["_digest"]
_fixed_inference = _exam["_fixed_inference"]
_scan = _exam["_scan"]
_score = _exam["_score"]

_ACTION = re.compile(r"move_(up|down|left|right)|mouse_(left|right|middle|x1|x2)|dodge|skill_[0-9]{1,2}")
_SHA256 = re.compile(r"[0-9a-f]{64}")

REQUIRED = 20
METHODS = ("roll", "walk", "escape_shot")
_PROGRESS_INTERVAL = 0.25
_RECOVERY_DIR = "recovered"
_RECOVERY_STATUS = "검증 자료 복구 중"


def _encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode()


def _write(path, value):
    tmp = _child(path.parent, f".tmp-{uuid.uuid4().hex}")
    try:
        with tmp.open("xb") as stream:
            stream.write(_encode(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


@contextmanager
def _stage_dir(parent):
    stage = _child(parent, f".stage-{uuid.uuid4().hex}")
    stage.mkdir()
    try:
        yield stage
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def _base(root):
    return _child(Path(root).resolve(), "vision_exam_v2")


def _is_reserved(name):
    if hasattr(os.path, "isreserved"):
        return os.path.isreserved(name)
    return PureWindowsPath(name).is_reserved()


def _safe_name(name):
    if (not isinstance(name, str) or not name or name.endswith((" ", "."))
            or any(c in name for c in '/\\:<>"|?*\0') or _is_reserved(name)):
        raise ValueError("Unsafe exam path")
    return name


def _verify_inaccessible_original(base, name):
    _safe_name(name)
    if name == _RECOVERY_DIR:
        raise ValueError("Unsafe exam path")
    target = base / name
    try:
        info = target.lstat()
    except PermissionError:
        return
    if (stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024
            or not stat.S_ISDIR(info.st_mode)):
        raise ValueError("Redirected or shared exam path")


def _validate_recovery_part(part):
    if not isinstance(part, dict):
        raise ValueError("Invalid exam part")
    name = _safe_name(part.get("name"))
    if name == _RECOVERY_DIR:
        raise ValueError("Unsafe exam path")
    session = _safe_name(part.get("session"))
    offset = part.get("offset")
    if type(offset) is not int or offset < 5:
        raise ValueError("Invalid exam offset")
    events = part.get("events")
    if type(events) is not int or events <= 0:
        raise ValueError("Invalid event counts")
    methods = part.get("methods", {"roll": events})
    if (not isinstance(methods, dict) or set(methods) - set(METHODS)
            or any(type(v) is not int or v < 0 for v in methods.values())
            or sum(methods.values()) != events):
        raise ValueError("Invalid method counts")
    index = part.get("index")
    if (not isinstance(index, dict)
            or set(index) != {"version", "validation_sessions", "frames", "files", "exam_id"}
            or type(index["version"]) is not int or index["version"] != 1
            or index["validation_sessions"] != [name]
            or type(index["frames"]) is not int or index["frames"] <= 0
            or not isinstance(index["files"], dict)
            or len(index["files"]) != index["frames"] + 1
            or not isinstance(index["exam_id"], str)):
        raise ValueError("Invalid exam index")
    if any(not isinstance(k, str) or not isinstance(v, str) or not _SHA256.fullmatch(v)
           for k, v in index["files"].items()):
        raise ValueError("Invalid exam index")
    index_body = {k: v for k, v in index.items() if k != "exam_id"}
    if _digest(json.dumps(index_body, sort_keys=True).encode()) != index["exam_id"]:
        raise ValueError("Invalid exam index")
    excluded_list = part.get("excluded")
    if (not isinstance(excluded_list, list)
            or len(excluded_list) != index["frames"] + 5
            or any(not isinstance(h, str) or not _SHA256.fullmatch(h) for h in excluded_list)
            or len(set(excluded_list)) != len(excluded_list)):
        raise ValueError("Invalid excluded hashes")
    return name, session, offset, events, methods, index, excluded_list


def _reconstruct_part(base, part, *, keep_bytes, check, rows_cache):
    name, session, part_offset, events, expected_methods, expected_index, expected_excluded = _validate_recovery_part(part)
    sessions = _child(base.parent, "sessions")
    if not sessions.is_dir():
        raise ValueError("Missing exam source")
    source = _child(sessions, session)
    if not source.is_dir():
        raise ValueError("Missing exam source")
    source_manifest = _child(source, "manifest.jsonl")
    if not source_manifest.is_file():
        raise ValueError("Missing exam source")
    source_frames = _child(source, "frames")
    if not source_frames.is_dir():
        raise ValueError("Missing exam source")
    if session not in rows_cache:
        rows_cache[session] = _rows(source, annotated=True, check=check)
    all_rows = rows_cache[session]
    matched = None
    for span_offset, span in _spans(all_rows):
        if span_offset <= part_offset < span_offset + len(span):
            matched = (span_offset, span)
            break
    if matched is None:
        raise ValueError("Missing exam span")
    span_offset, span = matched
    start = part_offset - span_offset
    if start < 5 or len(span) - start != expected_index["frames"]:
        raise ValueError("Changed exam sample")
    expected_files = expected_index["files"]
    span_hashes = []
    manifest_lines = []
    exam_frames = []
    files = {}
    for i, item in enumerate(span):
        if check is not None:
            check()
        frame_path = _child(source_frames, item[1].name)
        if frame_path != item[1] or not frame_path.is_file():
            raise ValueError("Redirected or shared exam path")
        raw = frame_path.read_bytes()
        digest = _digest(raw)
        span_hashes.append(digest)
        if i >= start:
            t, _, actions, xy, _, annotation = item
            frame = f"frames/{i}.jpg"
            rel = f"{name}/{frame}"
            if expected_files.get(rel) != digest:
                raise ValueError("Changed exam sample")
            files[rel] = digest
            row = dict(t=t, frame=frame, actions=actions)
            if annotation:
                row["evasion"] = annotation
            if all(0 <= x <= 1 for x in xy):
                row["cursor"] = xy
            manifest_lines.append(_encode(row) + b"\n")
            if keep_bytes:
                exam_frames.append((f"{i}.jpg", raw))
    if _digest(_encode([session, span_offset, span_hashes])) != name:
        raise ValueError("Changed exam sample")
    lookback_hashes = span_hashes[start - 5:start]
    exam_hashes = span_hashes[start:]
    held = set(lookback_hashes) | set(exam_hashes)
    if (len(lookback_hashes) != 5 or len(held) != len(exam_hashes) + 5
            or (held & set(span_hashes[:start - 5]))
            or held != set(expected_excluded)):
        raise ValueError("Changed exam sample")
    manifest_bytes = b"".join(manifest_lines)
    files[f"{name}/manifest.jsonl"] = _digest(manifest_bytes)
    rebuilt_index = dict(
        version=1,
        validation_sessions=[name],
        frames=len(exam_hashes),
        files=files,
    )
    rebuilt_index["exam_id"] = _digest(json.dumps(rebuilt_index, sort_keys=True).encode())
    if rebuilt_index != expected_index:
        raise ValueError("Changed exam sample")
    flags = ["dodge" in row[2] for row in span]
    rolls = [i for i, down in enumerate(flags) if down and (not i or not flags[i - 1])]
    attempts = {i: row[5] for i, row in enumerate(span) if row[5]}
    counts = dict.fromkeys(METHODS, 0)
    counts["roll"] = sum(i >= start for i in rolls)
    for i, annotation in attempts.items():
        if i >= start:
            counts[annotation["kind"]] += 1
    normalized_expected = {k: expected_methods.get(k, 0) for k in METHODS}
    if sum(counts.values()) != events or counts != normalized_expected:
        raise ValueError("Invalid event counts")
    return manifest_bytes, exam_frames


def _materialize_recovered_part(base, part, manifest_bytes, exam_frames):
    name = part["name"]
    expected_index = part["index"]
    recovery_root = _child(base, _RECOVERY_DIR)
    recovery_root.mkdir(exist_ok=True)
    recovery_root = _child(base, _RECOVERY_DIR)
    if not recovery_root.is_dir():
        raise ValueError("Redirected or shared exam path")
    with _stage_dir(recovery_root) as stage:
        target = _child(stage, name)
        frames_dir = _child(target, "frames")
        frames_dir.mkdir(parents=True)
        _child(target, "manifest.jsonl").write_bytes(manifest_bytes)
        for frame_name, raw in exam_frames:
            _child(frames_dir, frame_name).write_bytes(raw)
        if _scan(stage, [name]) != expected_index:
            raise ValueError("Changed exam sample")
        dest = _child(recovery_root, name)
        if dest.exists():
            if _scan(recovery_root, [name]) != expected_index:
                raise ValueError("Conflicting snapshot")
        else:
            target.rename(dest)
    return _child(recovery_root, name)


def _resolve_part(base, part, *, materialize, on_status, check, rows_cache, flags):
    if not isinstance(part, dict):
        raise ValueError("Invalid exam part")
    name = _safe_name(part.get("name"))
    if name == _RECOVERY_DIR:
        raise ValueError("Unsafe exam path")
    try:
        if _scan(base, [name]) != part["index"]:
            raise ValueError("Changed exam sample")
        return _child(base, name)
    except PermissionError:
        _verify_inaccessible_original(base, name)
        _validate_recovery_part(part)
        recovery_root = _child(base, _RECOVERY_DIR)
        if recovery_root.exists():
            if not recovery_root.is_dir():
                raise ValueError("Redirected or shared exam path")
            recovered_dest = _child(recovery_root, name)
            if recovered_dest.exists():
                try:
                    if _scan(recovery_root, [name]) == part["index"]:
                        return recovered_dest
                except (ValueError, OSError) as exc:
                    raise ValueError("Changed exam sample") from exc
                raise ValueError("Changed exam sample")
        if materialize and not flags["notified"] and on_status is not None:
            on_status(_RECOVERY_STATUS)
            flags["notified"] = True
        manifest_bytes, exam_frames = _reconstruct_part(
            base, part, keep_bytes=materialize, check=check, rows_cache=rows_cache,
        )
        if not materialize:
            return None
        return _materialize_recovered_part(base, part, manifest_bytes, exam_frames)


def _load_parts(base, *, materialize=False, on_status=None, check=None):
    path = _child(base, "selection.json")
    if not path.exists():
        if base.exists() and any(base.iterdir()):
            raise ValueError("Missing exam selection")
        return None, []
    record = json.loads(path.read_bytes())
    if not isinstance(record, dict) or not isinstance(record.get("state"), dict):
        raise ValueError("Invalid selection")
    state = record["state"]
    if record.get("sha256") != _digest(_encode(state)):
        raise ValueError("Changed selection")
    if not isinstance(state.get("parts"), list):
        raise ValueError("Invalid selection")
    rows_cache = {}
    flags = dict(notified=False)
    folders = []
    for part in state["parts"]:
        if check is not None:
            check()
        folders.append(
            _resolve_part(
                base,
                part,
                materialize=materialize,
                on_status=on_status,
                check=check,
                rows_cache=rows_cache,
                flags=flags,
            )
        )
    return state, folders


def _load(base, *, materialize=False, on_status=None, check=None):
    state, _ = _load_parts(base, materialize=materialize, on_status=on_status, check=check)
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


def _rows(folder, *, annotated=False, check=None):
    """Mirror policy human rows, including idle frames, without loading ML dependencies."""
    rows = []
    with _child(folder, "manifest.jsonl").open("rb") as stream:
        for line in stream:
            if check is not None:
                check()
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
    with _stage_dir(base) as stage:
        target = _child(stage, name)
        _child(target, "frames").mkdir(parents=True)
        with _child(target, "manifest.jsonl").open("wb") as stream:
            for i in range(start, len(rows)):
                t, path, actions, xy, _, annotation = rows[i]
                raw = path.read_bytes()
                if _digest(raw) != hashes[i]:
                    raise ValueError("Recording changed")
                frame = f"frames/{i}.jpg"
                _child(_child(target, "frames"), f"{i}.jpg").write_bytes(raw)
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


def prepare(root: Path, on_status=None, check=None) -> set:
    if check is not None:
        check()
    base = _base(root)
    base.mkdir(parents=True, exist_ok=True)
    state = _load(base, materialize=True, on_status=on_status, check=check)
    sessions = _child(base.parent, "sessions")
    folders = sorted((p for p in sessions.iterdir() if p.is_dir()),
                     key=lambda p: p.name.casefold()) if sessions.exists() else []
    first = state is None
    if first:
        state = dict(seen=[], hashes=[], parts=[])
    seen, prior = set(state["seen"]), set(state["hashes"])
    changed = first
    pending = []
    planned = set(seen)
    for folder in folders:
        key = folder.name.casefold()
        if key not in planned:
            planned.add(key)
            pending.append(folder)
    total = len(pending)
    if total > 0 and not _status(state)["ready"]:
        processed = 0
        last_emitted = 0
        last_emit_at = time.monotonic()
        if on_status is not None:
            on_status(f"시험 분리 0/{total}세션")
        for folder in pending:
            if check is not None:
                check()
            if _status(state)["ready"]:
                break
            key = folder.name.casefold()
            seen.add(key)
            changed = True
            manifest = _child(_child(sessions, folder.name), "manifest.jsonl")
            if manifest.is_file():
                rows = _rows(folder, annotated=True, check=check)
                for offset, span in _spans(rows):
                    if check is not None:
                        check()
                    hashes = []
                    for row in span:
                        if check is not None:
                            check()
                        hashes.append(_digest(row[1].read_bytes()))
                    if not first and not _status(state)["ready"]:
                        part = _reserve(base, folder, offset, span, hashes, prior)
                        if part:
                            state["parts"].append(part)
                    prior.update(hashes)
            processed += 1
            if on_status is not None:
                now = time.monotonic()
                if now - last_emit_at >= _PROGRESS_INTERVAL:
                    on_status(f"시험 분리 {processed}/{total}세션")
                    last_emitted = processed
                    last_emit_at = now
        if on_status is not None and processed != last_emitted:
            on_status(f"시험 분리 {processed}/{total}세션")
    if check is not None:
        check()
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


def evaluate(root, model, keys, net, policy, on_status=None, check=None):
    base = _base(root)
    state, folders = _load_parts(base, materialize=True, on_status=on_status, check=check)
    if state is None:
        prepare(root, on_status=on_status, check=check)
        state, folders = _load_parts(base, materialize=True, on_status=on_status, check=check)
    status = _status(state)
    if not status["ready"]:
        return status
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
