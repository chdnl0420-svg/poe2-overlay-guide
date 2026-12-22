"""Optional screen veto. Only API scene labels participate in training."""
import json
import os
from pathlib import Path
import re
import zipfile

import cv2
import numpy as np


def _root():
    return Path(os.environ["LOCALAPPDATA"]) / "Poe2Guide/training/legacy_auto"


def features(frame):
    if frame.shape != (576, 960, 3) or frame.dtype != np.uint8:
        raise ValueError("Expected 960x576 BGR")
    gray = cv2.cvtColor(frame[26:460, :731], cv2.COLOR_BGR2GRAY)
    gray[174:, :450] = 0
    small = cv2.resize(gray, (96, 60), interpolation=cv2.INTER_AREA)
    edges = cv2.Canny(small, 40, 100)
    return np.concatenate([cv2.resize(a, (16, 10), interpolation=cv2.INTER_AREA).ravel()
                           for a in (small, edges)]) / 255.


def _samples(root):
    # Drop all copies of conflicting examples, including across clip boundaries.
    unique = {}
    labels = root / "labels.jsonl"
    if not labels.exists():
        return []
    with labels.open(encoding="utf-8-sig", errors="replace") as lines:
        for line in lines:
            try:
                row = json.loads(line)
                key, scene, group = row["id"], row["scene"], row["group"]
                if (not isinstance(group, str) or not group.strip()
                        or scene not in ("panel", "combat", "field")
                        or not re.fullmatch(r"[\w.-]+", key)):
                    continue
                data = (root / "images" / (key + ".jpg")).read_bytes()
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    continue
                x = features(image)
            except (OSError, ValueError, TypeError, KeyError, cv2.error):
                continue
            label = (group.strip().casefold(), int(scene == "panel"))
            token = x.tobytes()
            unique[token] = label if unique.get(token, label) == label else None
    return [(np.frombuffer(token, np.float64), *label)
            for token, label in unique.items() if label is not None]


def _fit(x, y):
    # Class-balanced ridge regression with an unpenalized intercept.
    weight = .5 / np.bincount(y)[y]
    center = weight @ x
    z = x - center
    gram = (z.T * weight) @ z
    coef = np.linalg.solve(gram + .05 * np.eye(x.shape[1]), z.T @ (weight * (2*y - 1)))
    return np.r_[coef, -center @ coef]


def _qualified(stats):
    # Each class must occur in at least three independent clips.
    counts, clips, correct = stats.reshape(3, 2)
    return bool(np.all(counts >= 50) and np.all(clips >= 3)
                and np.all(clips <= counts) and np.all(correct <= counts)
                and np.all(correct / counts >= [.95, .98]))


def train(root):
    root.mkdir(parents=True, exist_ok=True)
    rows = _samples(root)
    x = np.asarray([r[0] for r in rows])
    groups = np.asarray([r[1] for r in rows])
    y = np.asarray([r[2] for r in rows], dtype=int)
    counts = np.bincount(y, minlength=2)
    clips = [len(set(groups[y == c])) for c in range(2)]
    report = dict(enabled=False, classes=["nonpanel", "panel"], counts=counts.tolist(),
                  clips=clips, folds=[], reason="insufficient independent labels")
    model = root / "safety.npz"
    if min(clips) >= 2:
        predicted = np.empty_like(y)
        for group in np.unique(groups):
            test = groups == group
            w = _fit(x[~test], y[~test])
            predicted[test] = x[test] @ w[:-1] + w[-1] >= 0
            report["folds"].append(dict(group=str(group), size=int(test.sum()),
                                        errors=int((predicted[test] != y[test]).sum())))
        correct = np.bincount(y[predicted == y], minlength=2)
        stats = np.r_[counts, clips, correct].astype(np.float64)
        report.update(zip(("specificity", "sensitivity"), (correct / counts).tolist()))
        if min(counts) >= 50 and min(clips) >= 3:
            report["reason"] = "held-out performance below threshold"
        if _qualified(stats):
            temp = root / "safety.tmp.npz"
            np.savez(temp, ridge_v1=_fit(x, y), stats=stats)
            temp.replace(model)
            report.update(enabled=True, reason="passed leave-one-clip-out validation")
    if not report["enabled"]:
        model.unlink(missing_ok=True)
    (root / "safety_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_veto(root=None):
    try:
        with ((root or _root()) / "safety.npz").open("rb") as stream:
            if os.fstat(stream.fileno()).st_size > 8192:
                return None
            with zipfile.ZipFile(stream) as archive:
                if (sorted(archive.namelist()) != ["ridge_v1.npy", "stats.npy"]
                        or any(i.compress_type != zipfile.ZIP_STORED or i.file_size > 4096
                               for i in archive.infolist())):
                    return None
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as data:
                w, stats = data["ridge_v1"], data["stats"]
            for a, size in ((w, 321), (stats, 6)):
                if a.shape != (size,) or a.dtype != np.float64 or not np.isfinite(a).all():
                    return None
            if not _qualified(stats) or np.max(np.abs(w)) > 1000:
                return None
    except (OSError, KeyError, ValueError, TypeError, EOFError, zipfile.BadZipFile):
        return None
    return lambda frame: bool(features(frame) @ w[:-1] + w[-1] >= 0)


if __name__ == "__main__":
    print(json.dumps(train(_root())))
