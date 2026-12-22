"""Offline CPU cloning. Pick the nearest centroid by squared L2 distance
to a flattened 16x12 INTER_AREA grayscale image / 255. Labels joined by
'+' represent simultaneous actions. This module never executes predictions.
"""

import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


class _Cancelled(Exception):
    pass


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
                    if not actions or not all(isinstance(a, str) and a.strip() and
                                              "+" not in a for a in actions):
                        continue
                    rel = Path(row["frame"])
                    if (rel.anchor or ".." in rel.parts or ":" in str(rel)
                            or rel.suffix.lower() != ".jpg"):
                        continue
                    path = (session / rel).resolve(strict=True)
                    if path.parent != session / "frames" or not path.is_file():
                        continue
                    label = "+".join(sorted({a.strip() for a in actions}))
                    rows.setdefault(t, (path, label))
                except (ValueError, TypeError, KeyError, OverflowError, OSError, RuntimeError):
                    continue
    except OSError:
        return []
    return sorted(rows.items())


def _examples(root, check, status_fn, timelines=None):
    sessions = root / "sessions"
    if not sessions.is_dir() or sessions.resolve() != sessions:
        return
    seen = set()
    for session in sorted(sessions.iterdir()):
        check()
        if not session.is_dir() or session.resolve() != session:
            continue
        rows = _rows(session, check)
        if not rows:
            continue
        split = rows[len(rows) * 4 // 5][0]
        timeline = []
        if timelines is not None:
            timelines.append(timeline)
        for i, (t, (path, label)) in enumerate(rows):
            if i % 100 == 0:
                status_fn(f"CPU 학습 자료 읽는 중 · {session.name} {i}/{len(rows)}")
            check()
            if split - 5 <= t < split:
                continue
            try:
                raw = path.read_bytes()
                data = np.frombuffer(raw, dtype=np.uint8)
                gray = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
                if gray is None:
                    continue
                key = (gray.shape, hashlib.sha256(gray).digest())
                if key in seen:
                    continue
                small = cv2.resize(gray, (16, 12), interpolation=cv2.INTER_AREA)
            except (OSError, cv2.error):
                continue
            seen.add(key)
            x = small.ravel().astype(np.float32) / 255
            if timelines is not None and t < split:
                timeline.append((t, path, hashlib.sha256(raw).digest(), label, x))
            yield t >= split, label, x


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
                  promoted=False, reason="insufficient")

    def check():
        if stop is not None and (stop() if callable(stop) else stop.is_set()):
            raise _Cancelled

    sums, counts, validation = {}, {}, []
    try:
        check()
        status_fn("로컬 CPU 학습 준비 중")
        check()
        timelines = [] if api_teacher else None
        for held_out, label, x in _examples(root, check, status_fn, timelines):
            if held_out:
                validation.append((label, x))
                result["validation_samples"] += 1
            else:
                sums[label] = sums.get(label, 0) + x
                counts[label] = counts.get(label, 0) + 1
                result["train_samples"] += 1
        check()
        result["classes"] = len(counts)
        if result["train_samples"] < 20 or len(validation) < 5:
            status_fn("자료 부족 · 학습 20개와 검증 5개 이상 필요 (시간 간격 5초 제외)")
            return result

        labels = sorted(counts)
        majority = max(labels, key=counts.get)
        if api_teacher:
            from .demo_teacher import weights
            for label, x, weight in weights(root, timelines, result, check, status_fn):
                sums[label] += (weight - 1) * x
                counts[label] += weight - 1
            check()
        centers = np.stack([sums[k] / counts[k] for k in labels])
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
        outcome = "저장 완료" if win else "검증 기준 미달 · 저장 안 함"
        status_fn(f"{outcome} · 정확도 {accuracy:.1%} / 최빈 행동 {baseline/len(validation):.1%}")
    except _Cancelled:
        result.update(promoted=False, reason="cancelled")
        status_fn("학습 취소됨")
    return result
