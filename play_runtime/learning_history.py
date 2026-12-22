"""Read-only segment summaries and local, allowlisted training outcomes."""
from datetime import datetime
import hashlib
import json
import os

FIELDS = ("new_samples", "train_samples", "validation_samples", "accuracy",
          "promoted", "checkpoint_saved")
OUTCOMES = {"promoted": "완료", "validation_failed": "검증 미달",
            "insufficient": "자료 부족", "cancelled": "취소", "failed": "실패",
            "completed": "완료"}
HISTORY = "training_history.jsonl"


def _lines(path):
    with path.open("rb") as stream:
        for line in stream:
            try:
                row = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if isinstance(row, dict):
                yield row


def _date(timestamp):
    return datetime.fromtimestamp(timestamp).strftime("%Y-%m-%d %H:%M:%S")


def _segment(folder):
    counts = []
    low, high = float("inf"), -1
    partial = False
    for name in ("manifest", "events"):
        count = 0
        try:
            for row in _lines(folder / (name + ".jsonl")):
                t = row.get("t")
                if type(t) in (int, float) and 0 <= t < 1e12:
                    count += 1
                    low, high = min(low, t), max(high, t)
            counts.append(f"{count:,}")
        except OSError:
            partial = True
            counts.append("—")
    duration = "—"
    if high >= low:
        hours, rest = divmod(int(high - low), 3600)
        duration = f"{hours:02}:{rest // 60:02}:{rest % 60:02}"
    return duration, *counts, "일부 누락" if partial else "기록 없음" if high < 0 else "저장 구간"


def recordings(root, cache=None):
    rows = []
    if cache is None:
        cache = {}
    for folder in (root / "sessions").glob("*"):
        try:
            if not folder.is_dir() or folder.is_symlink():
                continue
            stamp = folder.stat().st_mtime
            signature = []
            for name in ("manifest.jsonl", "events.jsonl"):
                try:
                    stat = (folder / name).stat()
                    signature.append((stat.st_size, stat.st_mtime_ns))
                except FileNotFoundError:
                    signature.append(None)
            if folder not in cache or cache[folder][0] != signature:
                cache[folder] = signature, _segment(folder)
            rows.append((stamp, (_date(stamp), *cache[folder][1], folder)))
        except (OSError, ValueError, OverflowError):
            continue
    return [row for _, row in sorted(rows, key=lambda pair: pair[0], reverse=True)]


def _safe(data):
    values = {}
    for key in FIELDS:
        value = data.get(key)
        if key == "accuracy":
            valid = type(value) in (int, float) and 0 <= value <= 1
        elif key in ("promoted", "checkpoint_saved"):
            valid = type(value) is bool
        else:
            valid = type(value) is int and 0 <= value < 10**18
        if valid:
            values[key] = value
    return values


def save_run(root, result, *, failed=False, cancelled=False):
    data = result or {}
    reason = data.get("reason") or "completed"
    if failed or reason not in OUTCOMES:
        reason = "failed"
    elif cancelled:
        reason = "cancelled"
    values = _safe(data)
    if reason in ("insufficient", "cancelled", "failed"):
        values.pop("accuracy", None)
    entry = dict(timestamp=datetime.now().timestamp(), outcome=reason, **values)
    root.mkdir(parents=True, exist_ok=True)
    with (root / HISTORY).open("ab") as stream:
        # Isolate a torn final line from the next complete entry.
        stream.write(b"\n" + json.dumps(entry).encode() + b"\n")
        stream.flush()
        os.fsync(stream.fileno())


def _row(timestamp, title, data):
    values = _safe(data)
    cells = []
    for key in FIELDS:
        value = values.get(key)
        if value is None:
            cells.append("—")
        elif type(value) is bool:
            cells.append("예" if value else "아니요")
        elif key == "accuracy":
            cells.append(f"{value:.1%}")
        else:
            cells.append(f"{value:,}")
    return (_date(timestamp), title, *cells)


def _legacy(root):
    for path in (root / "models" / "metrics.json", root / "demo_checkpoint.json"):
        try:
            raw = path.read_bytes()
            title = "기존 모델"
            if path.name == "demo_checkpoint.json":
                title = "기존 저장본"
                digest, _, payload = raw.partition(b"\n")
                if digest == hashlib.sha256(payload).hexdigest().encode():
                    state = json.loads(payload)
                    if state[0] != "gray16x12-v1":
                        continue
                    data = dict(train_samples=sum(state[2].values()),
                                validation_samples=len(state[4]), checkpoint_saved=True)
                else:
                    data = json.loads(raw)
            else:
                data = json.loads(raw)
            if isinstance(data, dict) and _safe(data):
                return [_row(path.stat().st_mtime, title, data)]
        except (OSError, ValueError, TypeError, IndexError, KeyError, AttributeError,
                OverflowError, RecursionError):
            continue
    return []


def training(root):
    rows = []
    try:
        for entry in _lines(root / HISTORY):
            try:
                rows.append(_row(entry["timestamp"], OUTCOMES[entry["outcome"]], entry))
            except (KeyError, TypeError, ValueError, OverflowError, OSError):
                continue
    except FileNotFoundError:
        pass
    return rows[::-1] or _legacy(root)
