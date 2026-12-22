"""Offline CPU cloning. Pick the nearest centroid by squared L2 distance
to a flattened 16x12 INTER_AREA grayscale image / 255. Labels joined by
'+' represent simultaneous actions. This module never executes predictions.
"""

import hashlib
import json
import math
import os
import stat
import re
from bisect import bisect_left
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


class _Cancelled(Exception):
    pass


_ACTION = re.compile(r"move|attack|dodge|move_(up|down|left|right)|mouse_(left|middle|right|x1|x2)|skill_[0-9]{1,2}")


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _load(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return {}, {}, {}, [], set(), set(), {}
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or path.resolve() != path:
        raise ValueError
    checksum, payload = path.read_bytes().split(b"\n", 1)
    if checksum != _digest(payload).encode():
        raise ValueError
    version, sums, counts, masses, validation, seen, frames, splits = json.loads(payload)
    if (version != "gray16x12-v1" or not seen or len(seen) != len(set(seen))
            or len(seen) != sum(counts.values()) + len(validation)
            or len(frames) != len(set(frames)) or len(frames) < len(seen)
            or not splits or sums.keys() != counts.keys() or masses.keys() != counts.keys()
            or any(type(n) is not int or n <= 0 for n in counts.values())
            or any(not math.isfinite(m) or m <= 0 for m in masses.values())
            or any(not math.isfinite(t) for t in splits.values())
            or any(not re.fullmatch("[a-f0-9]{64}", h) for h in (*seen, *frames, *splits))):
        raise ValueError

    def vector(label, values, limit):
        x = np.asarray(values, dtype=np.float64)
        if (not all(_ACTION.fullmatch(a) for a in label.split("+"))
                or x.shape != (192,) or not np.all((0 <= x) & (x <= limit + 1e-6))):
            raise ValueError
        return x

    sums = {k: vector(k, v, masses[k]) for k, v in sums.items()}
    validation = [(k, vector(k, v, 255) / 255) for k, v in validation]
    return sums, counts, masses, validation, set(seen), set(frames), splits


def _checkpoint(path, check, sums, counts, masses, validation, seen, frames, splits):
    state = ["gray16x12-v1", {k: v.tolist() for k, v in sums.items()}, counts, masses,
             [(k, np.rint(v * 255).astype(int).tolist()) for k, v in validation],
             sorted(seen), sorted(frames), splits]
    payload = json.dumps(state, allow_nan=False, separators=(",", ":")).encode()
    with TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        with tmp.open("wb") as stream:
            stream.write(_digest(payload).encode() + b"\n" + payload)
            stream.flush()
            os.fsync(stream.fileno())
        check()
        tmp.replace(path)


def _rows(session, check):
    manifest = session / "manifest.jsonl"
    rows = {}
    try:
        if manifest.resolve().parent != session:
            return []
        with manifest.open("rb") as stream:
            for line in stream:
                check()
                try:
                    row = json.loads(line)
                    t = float(row["t"])
                    actions = row["actions"]
                    if not math.isfinite(t) or not isinstance(actions, list):
                        continue
                    if not actions or not all(isinstance(a, str) and _ACTION.fullmatch(a.strip())
                                              for a in actions):
                        continue
                    rel = Path(row["frame"])
                    if (rel.anchor or ".." in rel.parts or ":" in str(rel)
                            or rel.suffix.lower() != ".jpg"):
                        continue
                    path = (session / rel).resolve(strict=True)
                    if path.parent != session / "frames" or not path.is_file():
                        continue
                    label = "+".join(sorted({a.strip() for a in actions}))
                    rows.setdefault(t, (path, label, row.get("cursor")))
                except (ValueError, TypeError, KeyError, OverflowError, OSError, RuntimeError):
                    continue
    except OSError:
        return []
    return sorted(rows.items())


def _examples(root, check, status_fn, timelines, seen, frames, splits):
    sessions = root / "sessions"
    if not sessions.is_dir() or sessions.resolve() != sessions:
        return
    for session in sorted(sessions.iterdir()):
        check()
        if not session.is_dir() or session.resolve() != session:
            continue
        rows = _rows(session, check)
        if not rows:
            continue
        # Never move the holdout boundary when a recording grows or shrinks.
        sid = _digest(os.fsencode(session.name))
        split = splits.setdefault(sid, rows[len(rows) * 4 // 5][0])
        timeline = []
        if timelines is not None:
            timelines.append(timeline)
        for i, (t, (path, label, cursor)) in enumerate(rows):
            if i % 100 == 0:
                status_fn(f"CPU 학습 자료 읽는 중 · {session.name} {i}/{len(rows)}")
            check()
            if split - 5 <= t < split:
                continue
            identity = _digest(os.fsencode(sid + "/" + path.name))
            if identity in frames:
                continue
            try:
                raw = path.read_bytes()
                data = np.frombuffer(raw, dtype=np.uint8)
                gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
                if gray is None:
                    continue
                key = _digest(str(gray.shape).encode() + hashlib.sha256(gray).digest())
                if key in seen:
                    frames.add(identity)
                    continue
                small = cv2.resize(gray, (16, 12), interpolation=cv2.INTER_AREA)
            except (OSError, cv2.error):
                continue
            seen.add(key)
            frames.add(identity)
            x = small.ravel().astype(np.float64) / 255
            if timelines is not None and t < split:
                timeline.append((t, path, hashlib.sha256(raw).digest(), label, x, cursor))
            yield t >= split, label, x


def _teacher_timelines(timelines):
    if sum(map(len, timelines)) <= 100:
        return timelines
    from .demo_teacher import _category

    pickups, clicks, others = [], [], []
    for session, rows in enumerate(timelines):
        times = [row[0] for row in rows]
        combat = None
        held = False
        for k, (t, _, _, label, *_) in enumerate(rows):
            actions = label.split("+")
            left = "mouse_left" in actions
            onset, held = left and not held, left
            i = bisect_left(times, t - .4)
            j = bisect_left(times, t + .35)
            if (j < len(rows) and times[i] <= t - .15 and times[j] <= t + .65
                    and _category(label)):
                indices = [i, k, j]
                group = others
                if onset:
                    group = clicks
                    if combat is not None and t - times[combat[1]] <= 2:
                        group = pickups
                        indices = sorted({*combat, i, k, j})
                group.append((session, indices))
                if not left and _category(label) in ("attack", "skill"):
                    combat = (i, k, j)

    # Only interior frames can consume the teacher's 100-window budget.
    selected = []
    occupied = set()

    def take(group, limit):
        used = 0
        for n in np.linspace(0, len(group) - 1, min(limit, len(group)), dtype=int):
            session, indices = group[n]
            span = range(indices[0], indices[-1] + 1)
            if any((session, k) in occupied for k in span):
                continue
            selected.append((session, indices))
            occupied.update((session, k) for k in span)
            used += len(indices) - 2
        return used

    used = take(pickups, 15)  # Two triples have at most four interior frames.
    used += take(clicks, 60 - used)
    take(others, 100 - used)
    return [[timelines[s][k] for k in indices] for s, indices in sorted(selected)]


def _save(root, labels, centers, result, check):
    models = root / "models"
    models.mkdir(exist_ok=True)
    if models.resolve() != models:
        raise ValueError("잘못된 모델 폴더")
    with TemporaryDirectory(dir=models) as folder:
        policy = Path(folder) / "demo_policy.npz"
        metrics = Path(folder) / "metrics.json"
        np.savez(policy, labels=np.asarray(labels), centroids=centers)
        metrics.write_text(json.dumps(result, indent=2), encoding="utf8")
        check()
        target = models / metrics.name
        backup = Path(folder) / "previous.json"
        if target.exists():
            target.replace(backup)
        try:
            metrics.replace(target)
            policy.replace(models / policy.name)
        except OSError:
            if backup.exists():
                backup.replace(target)
            else:
                target.unlink(missing_ok=True)
            raise


def train(root: Path, stop, status_fn, *, api_teacher=False) -> dict:
    """stop is a threading.Event or a zero-argument cancellation predicate."""
    root = Path(root).resolve()
    result = dict(device="cpu", train_samples=0, validation_samples=0,
                  classes=0, accuracy=0.0, baseline_accuracy=0.0,
                  new_samples=0, new_train_samples=0, new_validation_samples=0,
                  checkpoint_saved=False, legacy_only=False,
                  promoted=False, reason="insufficient")

    def check():
        if stop is not None and (stop() if callable(stop) else stop.is_set()):
            raise _Cancelled

    path = root / "demo_checkpoint.json"
    try:
        check()
        status_fn("로컬 CPU 학습 준비 중")
        check()
        try:
            sums, counts, masses, validation, seen, frames, splits = _load(path)
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
            result.update(reason="checkpoint_error")
            status_fn("누적 학습 기록이 손상되었거나 호환되지 않아 덮어쓰지 않았습니다")
            return result
        if not seen and (root / "models" / "demo_policy.npz").exists():
            result["legacy_only"] = True
            status_fn("기존 모델에 표본 수가 없어 이전 학습 복원 불가 · 남은 녹화부터 누적")
        result.update(train_samples=sum(counts.values()), validation_samples=len(validation),
                      classes=len(counts))
        previous_frames = len(frames)
        timelines = [] if api_teacher else None
        for held_out, label, x in _examples(root, check, status_fn, timelines, seen, frames, splits):
            result["new_samples"] += 1
            if held_out:
                validation.append((label, x))
                result["validation_samples"] += 1
                result["new_validation_samples"] += 1
            else:
                sums[label] = sums.get(label, 0) + x
                counts[label] = counts.get(label, 0) + 1
                masses[label] = masses.get(label, 0.) + 1
                result["train_samples"] += 1
                result["new_train_samples"] += 1
        check()
        result["classes"] = len(counts)
        if api_teacher and result["new_train_samples"]:
            from .demo_teacher import weights
            for label, x, weight in weights(root, _teacher_timelines(timelines), result, check, status_fn):
                sums[label] += (weight - 1) * x
                masses[label] += weight - 1
            check()
        if len(frames) > previous_frames:
            try:
                _checkpoint(path, check, sums, counts, masses, validation, seen, frames, splits)
            except (OSError, ValueError):
                result.update(reason="checkpoint_error")
                status_fn("누적 기록 저장 실패 · 기존 모델 유지")
                return result
            result["checkpoint_saved"] = True
        status_fn(f"누적 학습 {result['train_samples']} · 검증 {len(validation)} · "
                  f"신규 {result['new_samples']} · 기록 {'저장 완료' if result['checkpoint_saved'] else '변경 없음'}")
        check()
        if result["train_samples"] < 20 or len(validation) < 5:
            status_fn("자료 부족 · 학습 20개와 검증 5개 이상 필요 (시간 간격 5초 제외)")
            return result

        labels = sorted(counts)
        majority = max(labels, key=counts.get)
        centers = np.stack([sums[k] / masses[k] for k in labels])
        correct = baseline = 0
        status_fn("CPU 모델 검증 중")
        for label, x in validation:
            check()
            distances = np.sum((centers - x) ** 2, axis=1)
            correct += int(labels[distances.argmin()] == label)
            baseline += int(majority == label)
        accuracy = correct / len(validation)
        result.update(accuracy=accuracy, baseline_accuracy=baseline / len(validation))
        # Require a majority of correct predictions and multiple held-out classes.
        win = (correct > baseline and accuracy > .5
               and len({label for label, _ in validation}) >= 2)
        check()
        if win:
            result.update(promoted=True, reason="promoted")
            _save(root, labels, centers, result, check)
        else:
            result["reason"] = "validation_failed"
        outcome = "모델 저장 완료" if win else "검증 기준 미달 · 기존 모델 유지"
        status_fn(f"{outcome} · 정확도 {accuracy:.1%} / 최빈 행동 {baseline/len(validation):.1%}")
    except _Cancelled:
        result.update(promoted=False, reason="cancelled")
        status_fn("학습 취소됨")
    return result
