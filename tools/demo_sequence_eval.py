"""Offline action evaluation. --out writes a new JSON report only."""

import argparse
import json
import os
import sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from play_runtime.demo_training import _digest, _held_out, _load, _rows


def samples(root, splits):
    window = cv2.createHanningWindow((96, 64), cv2.CV_32F)
    cv2.circle(window, (48, 32), 6, 0, -1)
    hog = cv2.HOGDescriptor((48, 32), (16, 16), (16, 16), (16, 16), 8)
    seen = set()
    for session in sorted((root / "sessions").iterdir()):
        if not session.is_dir() or session.resolve() != session:
            continue
        sid = _digest(os.fsencode(session.name))
        split = splits.get(sid)
        history = deque(maxlen=3)
        previous = None
        for t, (path, label, _) in _rows(session, lambda: None):
            side = _held_out(t, split) if split is not None else None
            if side != previous or (history and t - history[0][0] > 1):
                history.clear()
            previous = side
            try:
                data = np.frombuffer(path.read_bytes(), np.uint8)
                gray = cv2.imdecode(data, cv2.IMREAD_REDUCED_GRAYSCALE_4)
            except (OSError, cv2.error):
                continue
            if gray is None:
                continue
            key = _digest(gray.tobytes())
            if key in seen:
                history.clear()
                continue
            seen.add(key)
            h, w = gray.shape
            crop = gray[h // 8:7*h // 8, w // 6:5*w // 6]
            small = cv2.resize(crop, (96, 64), interpolation=cv2.INTER_AREA)
            field = (small.astype(np.float32) - small.mean(dtype=np.float32)) * window
            motion = np.zeros((3, 3), np.float32)
            for i, (_, old) in enumerate(history):
                (dx, dy), score = cv2.phaseCorrelate(old, field)
                motion[i] = dx, dy, score
            history.appendleft((t, field))
            appearance = cv2.resize(small, (48, 32), interpolation=cv2.INTER_AREA)
            grid = cv2.resize(appearance, (8, 6), interpolation=cv2.INTER_AREA)
            x = np.concatenate((motion.ravel(), grid.ravel(), hog.compute(appearance).ravel()))
            yield session, side, label, x


def metrics(actual, predicted):
    def ratio(a, b):
        return round(a / b, 4) if b else None

    def moves(actions):
        return {a for a in actions if a == "move" or a.startswith("move_")}

    pairs = [(a.split("+"), p.split("+")) for a, p in zip(actual, predicted)]
    moving = [(moves(a), moves(p)) for a, p in pairs if moves(a)]
    result = dict(exact=ratio(sum(actual == predicted), len(actual)),
                  movement_n=len(moving),
                  movement_accuracy=ratio(sum(a == p for a, p in moving), len(moving)))
    for action, labels in (("attack", {"attack", "mouse_right"}), ("dodge", {"dodge"})):
        hits = sum(not labels.isdisjoint(a) and not labels.isdisjoint(p) for a, p in pairs)
        n = sum(not labels.isdisjoint(a) for a, p in pairs)
        result[action + "_n"] = n
        result[action + "_recall"] = ratio(hits, n)
        if action == "attack":
            result["attack_precision"] = ratio(hits, sum(not labels.isdisjoint(p) for a, p in pairs))
    return result


def evaluate(x, y, sides):
    train = np.flatnonzero([s is False for s in sides])
    test = np.flatnonzero([s is True for s in sides])
    report = dict(train=len(train), test=len(test), excluded=len(y)-len(train)-len(test))
    if not len(train) or not len(test):
        return dict(report, unavailable="Empty train or holdout")
    labels, ids, counts = np.unique(y[train], return_inverse=True, return_counts=True)
    majority = labels[counts.argmax()]
    report["majority_label"] = str(majority)
    report["majority"] = metrics(y[test], np.repeat(majority, len(test)))
    if len(labels) < 2:
        return dict(report, unavailable="Single training class")
    cv2.setRNGSeed(42)
    forest = cv2.ml.RTrees_create()
    forest.setMaxDepth(13)
    forest.setMinSampleCount(5)
    forest.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 40, 0))
    forest.train(x[train], cv2.ml.ROW_SAMPLE, ids.astype(np.int32))
    pred = forest.predict(x[test])[1].ravel().astype(int)
    report["rtrees"] = metrics(y[test], labels[pred])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    root = args.root.resolve()
    splits = _load(root / "demo_checkpoint.json")[-1]
    rows = list(samples(root, splits))
    if not rows:
        parser.error("No usable non-idle frames")
    sessions, sides, labels, features = zip(*rows)
    ordered = sorted(set(sessions), key=lambda p: (p.stat().st_mtime_ns, p.name))
    unseen = set(ordered[len(ordered)*4//5:])
    x, y = np.stack(features), np.asarray(labels)
    report = {
        "scope": "Non-idle action combinations only. No aiming or cursor prediction. "
                 "Movement accuracy requires exact movement keys on moving frames.",
        "checkpoint": evaluate(x, y, sides),
        "unseen_last_20pct": evaluate(x, y, [s in unseen for s in sessions]),
        "held_out_sessions": sorted(p.name for p in unseen),
    }
    output = json.dumps(report, indent=2, ensure_ascii=False)
    print(output)
    if args.out:
        with args.out.open("x", encoding="utf-8") as stream:
            stream.write(output + "\n")


if __name__ == "__main__":
    main()
