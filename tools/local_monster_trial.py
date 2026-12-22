"""Offline weak-label trial. frame_ts is seconds on a shared recorder clock."""
import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


W, H, STEP = 960, 576, 8
KINDS = ("hp", "outline")
GRID_Y, GRID_X = np.mgrid[:H//STEP, :W//STEP]
HUD = np.zeros((H, W), dtype=bool)
HUD[:18] = HUD[510:] = True
HUD[440:, :155] = HUD[440:, -155:] = True
HUD[480:, :320] = HUD[480:, -320:] = True
HUD[:125, -155:] = True


def labels(boxes):
    points = {}
    for b in boxes:
        if not isinstance(b, dict) or b.get("misses", 0) != 0:
            continue
        hp = b.get("kind") == "hp_bar" and b.get("confirmed") is True
        if not hp and b.get("outlineVerified") is not True:
            continue
        try:
            x, y = float(b["aimX"]), float(b["aimY"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= x < W and 0 <= y < H and not HUD[int(y), int(x)]:
            if hp or (x, y) not in points:
                points[x, y] = "hp" if hp else "outline"
    return [(x, y, k) for (x, y), k in points.items()]


def read(path):
    im = cv2.imread(str(path)) if path.is_file() else None
    return im if im is not None and im.shape[:2] == (H, W) else None


def split(root):
    runs = []
    skipped = dict(invalid=0, missing_or_bad_image=0, duplicate=0, unlabeled=0)
    for file in sorted(root.glob("*/frames.jsonl")):
        rows = []
        with file.open(encoding="utf-8-sig") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                    ts = float(row["frame_ts"])
                    path = (file.parent / row["rawFile"]).resolve()
                    if not math.isfinite(ts) or file.parent.resolve() not in path.parents:
                        raise ValueError
                    rows.append((ts, path, labels(row["boxes"])))
                except (ValueError, TypeError, KeyError, OSError):
                    skipped["invalid"] += 1
        if rows:
            runs.append((min(r[0] for r in rows), max(r[0] for r in rows),
                         file.parent.name, rows))

    # Overlapping recording intervals must stay on the same side of the split.
    groups = []
    end = -math.inf
    for start, stop, name, rows in sorted(runs):
        if start - end >= 3:
            groups.append([])
        groups[-1].extend((t, p, pts, name) for t, p, pts in rows)
        end = max(end, stop)

    seen, samples = set(), []
    for group in groups:
        batch = []
        for t, path, pts, name in sorted(group, key=lambda r: r[0]):
            if not pts:
                skipped["unlabeled"] += 1
                continue
            im = read(path)
            if im is None:
                skipped["missing_or_bad_image"] += 1
                continue
            digest = hashlib.sha256(im).digest()
            if digest in seen:
                skipped["duplicate"] += 1
                continue
            seen.add(digest)
            batch.append((t, path, pts, name))
        if batch:
            samples.append(batch)
    if len(samples) < 2:
        raise SystemExit("Need two independent usable recordings separated by >=3 seconds.")
    cut = max(1, round(.8 * len(samples)))
    cut = min(cut, len(samples) - 1)
    return sum(samples[:cut], []), sum(samples[cut:], []), skipped


def prepare(im, augment=False):
    # Fixed HUD mask and thin horizontal red strip suppression use pixels only.
    im = im.copy()
    im[HUD] = 0
    # Remove narrow blue/lavender map strokes while retaining broad blue areas.
    b, g, r = cv2.split(im)
    blue = ((b >= 85) & (cv2.subtract(b, g) >= 12)
            & (cv2.subtract(b, r) >= 8)).astype(np.uint8)
    broad = cv2.morphologyEx(blue, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    thin = cv2.subtract(blue, broad)
    if thin.any():
        cv2.copyTo(cv2.medianBlur(im, 9), thin, im)
    b, g, r = cv2.split(im)
    red = (cv2.subtract(r, cv2.max(b, g)) > 40).astype(np.uint8)
    bars = cv2.morphologyEx(red, cv2.MORPH_OPEN, np.ones((1, 15), np.uint8))
    if bars.any():
        mask = cv2.dilate(bars, np.ones((11, 29), np.uint8))
        smooth = cv2.blur(im, (5, 35))
        cv2.copyTo(smooth, mask, im)
    small = cv2.resize(im, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(small).permute(2, 0, 1).float() / 255
    x = x.unsqueeze(0)
    return jitter(x) if augment else x


def jitter(x):
    return (x * torch.empty(3, 1, 1).uniform_(.72, 1.28)
            + random.uniform(-.08, .08)).clamp(0, 1)


def detector():
    layers = []
    channels = 3
    # Local body-scale receptive field, no temporal or proposal inputs.
    for width, stride in ((16, 2), (24, 2), (32, 1), (32, 1), (24, 1)):
        layers.extend([nn.Conv2d(channels, width, 3, stride, 1),
                       nn.GroupNorm(4, width), nn.SiLU()])
        channels = width
    return nn.Sequential(*layers, nn.Conv2d(channels, 1, 1))


def target(points):
    y, x = GRID_Y * STEP + 4, GRID_X * STEP + 4
    heat = np.zeros(x.shape, np.float32)
    for u, v, _ in points:
        np.maximum(heat, np.exp(-((x-u)**2 + (y-v)**2) / 200), out=heat)
    return torch.from_numpy(heat)[None, None]


def train(model, rows, epochs, device):
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    order = []
    for _, path, points, _ in rows:
        if not points:
            continue
        im = read(path)
        if im is None:
            raise SystemExit("Training image disappeared during preparation.")
        order.append((prepare(im), target(points)))
    for _ in range(epochs):
        random.shuffle(order)
        for base, y in order:
            x = jitter(base)
            if random.random() < .5:
                x, y = x.flip(-1), y.flip(-1)
            opt.zero_grad(set_to_none=True)
            z, y = model(x.to(device)), y.to(device)
            pos = (F.softplus(-z) * y).sum() / y.sum().clamp_min(1)
            neg = F.softplus(z) * (1 - y)**4
            loss = pos + neg.mean() + .25 * neg.flatten().topk(128).values.mean()
            loss.backward()
            opt.step()


def peaks(scores):
    scores = scores.copy()
    result = []
    for _ in range(5):
        y, x = map(int, np.unravel_index(scores.argmax(), scores.shape))
        result.append((x * STEP + 4, y * STEP + 4))
        scores[(GRID_X-x)**2 + (GRID_Y-y)**2 <= (36/STEP)**2] = -math.inf
    return result


def counts(rows):
    return dict(frames=len(rows), recordings=sorted({r[3] for r in rows}),
                background_frames=sum(not r[2] for r in rows),
                **{k: sum(kind == k for _, _, pts, _ in rows for _, _, kind in pts)
                   for k in KINDS})


@torch.no_grad()
def evaluate(model, rows, device, out):
    model.eval()
    center = [(480, 288), (408, 288), (552, 288), (480, 216), (480, 360)]
    hits = {m: dict(hp=0, outline=0) for m in ("model", "center", "shifted")}
    sheet = np.zeros((3*288, 2*480, 3), np.uint8)
    chosen = [i for i, r in enumerate(rows) if r[2]]
    chosen.extend(i for i, r in enumerate(rows) if not r[2])
    chosen = chosen[:6]
    for i, (_, path, pts, _) in enumerate(rows):
        im = read(path)
        if im is None:
            raise SystemExit("Held-out image disappeared during evaluation.")
        pred = peaks(model(prepare(im).to(device))[0, 0].cpu().numpy())
        shifted = [((x + W//4) % W, y) for x, y in pred]
        for method, guesses in zip(hits, (pred, center, shifted)):
            for x, y, kind in pts:
                hits[method][kind] += int(any(
                    (x-u)**2 + (y-v)**2 <= 36**2 for u, v in guesses))
        if i in chosen:
            for p in pred:
                cv2.circle(im, p, 36, (0, 210, 255), 3)
            for x, y, kind in pts:
                color = (0, 255, 0) if kind == "hp" else (255, 255, 0)
                cv2.drawMarker(im, (round(x), round(y)), color, cv2.MARKER_CROSS, 26, 4)
            a, b = divmod(chosen.index(i), 2)
            sheet[a*288:(a+1)*288, b*480:(b+1)*480] = cv2.resize(im, (480, 288))
    if not cv2.imwrite(str(out / "contact.jpg"), sheet):
        raise OSError("Cannot save contact sheet")
    totals = counts(rows)
    return {m: {k: h[k] / totals[k] if totals[k] else None for k in KINDS}
            for m, h in hits.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    if args.device == "cuda":
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1., 384 * 1024**2 / total))
    if args.epochs < 1:
        parser.error("epochs must be positive")
    training, held, skipped = split(args.data)
    report = dict(train=counts(training), heldout=counts(held), skipped=skipped,
                  epochs=args.epochs, seed=42, gap_seconds=held[0][0]-training[-1][0],
                  warning="Noisy weak-label recall, not true accuracy. HP takes precedence.",
                  baseline="Center cross +/-72px, model shifted right 240px with wrap.",
                  sheet="Gold predictions, green HP, cyan outline. Up to six held-out frames.")
    if not all(any(r[2] for r in part) for part in (training, held)):
        raise SystemExit("Need weak positives in both partitions. " + json.dumps(report))
    args.out.mkdir(parents=True, exist_ok=True)
    model = detector().to(args.device)
    train(model, training, args.epochs, args.device)
    report["recall_at_5_36px"] = evaluate(model, held, args.device, args.out)
    torch.save(model.cpu().state_dict(), args.out / "weights.pt")
    result = json.dumps(report, indent=2)
    (args.out / "metrics.json").write_text(result, encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
