"""Build masked field recordings with weak labels from ordinary monster HP bars."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np


def detect(image):
    b, g, r = cv2.split(image.astype(np.int16))
    red = ((r >= 75) & (r > 1.65 * g) & (r > 1.55 * b)).astype(np.uint8)
    segments = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((1, 4), np.uint8))
    dark = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) < 55
    mask = np.zeros(red.shape, np.uint8)
    boxes = []
    stats = cv2.connectedComponentsWithStats(segments, connectivity=8)[2][1:]
    for x, y, w, h, area in sorted(stats.tolist(), key=lambda s: -s[4]):
        if not (75 <= x <= 840 and 100 <= y <= 352):
            continue
        if not (11 <= w <= 32 and 2 <= h <= 4 and area >= .62 * w * h):
            continue
        inset = round(.15 * w)
        inner = slice(x + inset, x + w - inset)
        levels = np.median(r[y:y+h, inner], axis=1)
        peak = y + int(levels.argmax())
        stripe = r[peak, inner]
        green = g[peak, inner]
        if (levels.max() < 112 or np.median(green) > 60
                or np.median(stripe - green) < 68 or stripe.std() >= 27):
            continue
        if any(levels.max() - np.median(r[row, inner]) < 30
               for row in (peak - 2, peak + 2)):
            continue
        # The filled portion starts at the left edge of a fixed 30px rail.
        if w < 30 and dark[y:y+h, x+w:x+30].mean() < .78:
            continue
        span = slice(x, x + 30)
        above = dark[y-3:y, span].mean(axis=1).max()
        below = dark[y+h:y+h+4, span].mean(axis=1).max()
        rail = (dark[y:y+h, span] | red[y:y+h, span]).mean()
        if min(above, below) < .65 or rail < .78:
            continue
        # Mask before deduplication so even suppressed rails disappear.
        mask[y-4:y+max(4, h)+4, x-4:x+37] = 255
        ax, ay = x + 15, y + 27
        if any(abs(ax - p["aimX"]) <= 12 and abs(ay - p["aimY"]) <= 8
               for p in boxes):
            continue
        boxes.append(dict(aimX=ax, aimY=ay, kind="hp_bar", confirmed=True, misses=0))
    return boxes, mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screens", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.screens.is_dir():
        parser.error("--screens must be a directory")
    files = sorted((int(m[1]), p) for p in args.screens.glob("screen_*.jpg")
                   if (m := re.fullmatch(r"screen_([0-9]+)\.jpg", p.name))
                   and not p.is_symlink() and p.is_file())
    args.out.mkdir(parents=True, exist_ok=False)
    counts = Counter(inputs=len(files), invalid=0, rejected=0, frames=0, boxes=0, recordings=0)
    for ms, path in files:
        image = cv2.imread(str(path))
        if image is None or image.shape[:2] != (576, 960):
            counts["invalid"] += 1
            continue
        boxes, mask = detect(image)
        if len(boxes) < 3:
            counts["rejected"] += 1
            continue
        folder = args.out / f"recording_{ms // 90000}"
        if not folder.exists():
            folder.mkdir()
            counts["recordings"] += 1
        clean = cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA)
        if not cv2.imwrite(str(folder / path.name), clean):
            raise OSError(f"Failed to save {path.name}")
        row = dict(frame_ts=ms / 1000, rawFile=path.name, boxes=boxes)
        with (folder / "frames.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        counts.update(frames=1, boxes=len(boxes))
    print(json.dumps(dict(counts)))
    print("960x576 world only, HUD and death popup excluded; >=3 distinct thin red "
          "fills with dark rails; aim (+15,+27); all detected rails inpainted; "
          "90s Unix buckets. HP bars are proxy labels, monster rarity unverified.")


if __name__ == "__main__":
    main()
