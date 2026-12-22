"""Measure held-out label coverage using repeated static frames."""

import argparse
import json
import math
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

from play_runtime.hybrid_detector import HybridDetector
from play_runtime.poe2_local_reflex_bot import detect_monsters_with_boxes_bgr


def aims(boxes):
    return [(box["aimX"], box["aimY"]) for box in boxes]


def covered(points, candidates):
    return sum(any(math.dist(p, q) <= 36 for q in candidates) for p in points)


def replay(d, im, path):
    d.reset()
    boxes = detect_monsters_with_boxes_bgr(
        im, None, hsv=cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    )[1]
    target = d.stats()["aiFrames"] + 3
    deadline = time.monotonic() + 20
    next_submit = time.monotonic()
    while d.stats()["aiFrames"] < target:
        now = time.monotonic()
        if now >= deadline:
            raise TimeoutError(f"AI replay timed out for {path}: {d.stats()}")
        if now >= next_submit:
            d.submit(im, [], "offline-test")
            next_submit = now + 0.210
        time.sleep(min(0.01, next_submit - now))
    _, probes = d.fuse(boxes, np.zeros((576, 960), np.uint8))
    return aims(boxes), probes


def evaluate(root):
    metrics = json.loads((root / "trial3/metrics.json").read_text(encoding="utf-8"))
    recordings = metrics["heldout"]["recordings"]
    report = dict(recordings=recordings, frames=0, labels=0, radiusPx=36,
                  baselineHits=0, unionHits=0, extraAIProbes=0, unmatchedProbes=0,
                  note="Static frame repeats do not prove temporal consistency.")
    d = HybridDetector()
    try:
        for name in recordings:
            directory = root / "strict" / name
            with (directory / "frames.jsonl").open(encoding="utf-8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    path = directory / row["rawFile"]
                    im = cv2.imread(str(path))
                    if im is None or im.shape != (576, 960, 3):
                        raise ValueError(f"Expected a readable 960x576 image at {path}")
                    labels = aims(row["boxes"])
                    baseline, probes = replay(d, im, path)
                    report["frames"] += 1
                    report["labels"] += len(labels)
                    report["baselineHits"] += covered(labels, baseline)
                    report["unionHits"] += covered(labels, baseline + probes)
                    report["extraAIProbes"] += len(probes)
                    report["unmatchedProbes"] += len(probes) - covered(probes, labels)
        report["stats"] = d.stats()
        return report
    finally:
        d.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    print(json.dumps(evaluate(parser.parse_args().root), indent=2))
