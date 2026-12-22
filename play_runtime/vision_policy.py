"""Screen-only behavior cloning. Produces a candidate, never installs it."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

DIM = 576 * 6
ACTION = re.compile(r"move_(up|down|left|right)|mouse_(left|right|middle|x1|x2)|dodge|skill_[0-9]{1,2}")


def _split(root):
    base = root.resolve() / "sessions"
    if base.resolve() != base:
        raise ValueError("Redirected sessions")
    sessions = []
    for folder in base.iterdir():
        manifest = folder / "manifest.jsonl"
        if (manifest.resolve() == manifest and manifest.is_file()
                and manifest.stat().st_nlink == 1):
            sessions.append((manifest.stat().st_mtime_ns, folder))
    ordered = [p for _, p in sorted(sessions)]
    if len(ordered) < 2:
        raise ValueError("Need separate training and validation sessions")
    cut = len(ordered) * 4 // 5
    return ordered[:cut], ordered[cut:]


def _rows(folder):
    rows = []
    with (folder / "manifest.jsonl").open("rb") as stream:
        for line in stream:
            try:
                row = json.loads(line)
                t, keys = float(row["t"]), row["actions"]
                if not math.isfinite(t) or not isinstance(keys, list) or not all(
                        isinstance(k, str) and ACTION.fullmatch(k) for k in keys):
                    continue
                rel = Path(row["frame"])
                path = folder / rel
                if (rel.anchor or ":" in str(rel) or rel.parent != Path("frames")
                        or rel.suffix.lower() != ".jpg" or path.resolve(strict=True) != path
                        or not path.is_file() or path.stat().st_nlink != 1):
                    continue
                xy = row.get("cursor")
                if not (isinstance(xy, list) and len(xy) == 2 and all(
                        type(x) in (int, float) and 0 <= x <= 1 for x in xy)):
                    xy = [math.nan, math.nan]
                rows.append((t, path, sorted(set(keys)), xy, row.get("segment")))
            except (KeyError, TypeError, ValueError, OverflowError, OSError, RuntimeError):
                continue
    return sorted(rows, key=lambda r: r[0])


def _pixels(frame):
    if frame.shape != (576, 960, 3) or frame.dtype != np.uint8:
        raise ValueError("Expected 960x576 BGR uint8")
    image = frame.copy()
    image[245:, :435] = 0
    image = cv2.resize(image, (256, 160), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)


def _encoder(pretrained):
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    return nn.Sequential(mobilenet_v3_small(weights=weights).features,
                         nn.AdaptiveAvgPool2d((2, 3)), nn.Flatten()).eval().requires_grad_(False)


def _device(request):
    device = torch.device(request)
    if device.type == "cuda" and (not torch.cuda.is_available()
                                  or torch.cuda.mem_get_info(device)[0] < 400 * 2**20):
        return torch.device("cpu")
    return device


@torch.no_grad()
def _features(net, frames, device):
    x = torch.stack([_pixels(f) for f in frames]).to(device).float() / 255
    x = (x - x.new_tensor([.485, .456, .406])[:, None, None]) / x.new_tensor(
        [.229, .224, .225])[:, None, None]
    with torch.autocast("cuda", enabled=device.type == "cuda", dtype=torch.float16):
        return net(x).float().cpu()


_REGIONS = [(448, 160), (608, 160), (448, 320), (608, 320), (272, 80)]
_FLOW = 3 * len(_REGIONS)


def _motion(frame, previous):
    current, values = [], []
    for i, (x, y) in enumerate(_REGIONS):
        gray = cv2.cvtColor(frame[y:y+160, x:x+160], cv2.COLOR_BGR2GRAY).astype(np.float32)
        high = gray - cv2.GaussianBlur(gray, (0, 0), 3)
        patch = high / max(float(high.std()), 1.)
        current.append(patch)
        shift = (0., 0., 0.)
        if previous is not None:
            (dx, dy), score = cv2.phaseCorrelate(previous[i], patch)
            if score > 0 and math.isfinite(dx + dy):
                shift = (dx / 16, dy / 16, score)
        values.append(shift)
    return torch.tensor(values, dtype=torch.float32).flatten().clamp(-1, 1), current


def _decode(keys, logits):
    selected = logits >= 0
    for a, b in (("move_left", "move_right"), ("move_up", "move_down")):
        if a in keys and b in keys:
            i, j = keys.index(a), keys.index(b)
            selected[..., i] &= logits[..., i] > logits[..., j]
            selected[..., j] &= logits[..., j] > logits[..., i]
    return selected


class _Head(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, 96), nn.ReLU())
        self.gru = nn.GRU(96, 96, batch_first=True)
        self.out = nn.Linear(96, n + 2)

    def forward(self, x, state=None):
        y, state = self.gru(self.project(x), state)
        return self.out(y), state


class _MotionHead(nn.Module):
    def __init__(self, keys):
        super().__init__()
        # Share the channel reduction across all six spatial cells.
        self.reduce = nn.Sequential(nn.LayerNorm(576), nn.Linear(576, 16), nn.SiLU())
        self.motion = nn.Sequential(nn.Linear(_FLOW, 32), nn.SiLU())
        self.gru = nn.GRU(128, 64, batch_first=True)
        self.out = nn.Linear(64 + 128, len(keys) + 2)
        self.skip = nn.Linear(_FLOW, len(keys) + 2, bias=False)
        self.register_buffer("movement", torch.tensor(
            [k.startswith("move_") for k in keys] + [False, False]))

    def forward(self, x, state=None):
        cells = x[..., :DIM].unflatten(-1, (576, 6)).transpose(-1, -2)
        visual = self.reduce(cells).flatten(-2)
        flow = x[..., DIM:]
        features = torch.cat((visual, self.motion(flow)), -1)
        y, state = self.gru(features, state)
        logits = self.out(torch.cat((features, y), -1))
        return logits + self.skip(flow) * self.movement, state


class VisionPolicy:
    def __init__(self, checkpoint: Path, device: str):
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.keys = data["keys"]
        if not self.keys or not all(ACTION.fullmatch(k) for k in self.keys):
            raise ValueError("Invalid action vocabulary")
        self.net = _encoder(False)
        self.net.load_state_dict(data["encoder"])
        self.motion = "movement" in data["head"]
        self.head = (_MotionHead(self.keys) if self.motion else _Head(len(self.keys))).eval()
        self.head.load_state_dict(data["head"])
        self.device = _device(device)
        try:
            self.net.to(self.device)
        except torch.cuda.OutOfMemoryError:
            self.net.cpu()
            self.device = torch.device("cpu")
        self.reset()

    def reset(self):
        self.state = None
        self.previous = None

    @torch.inference_mode()
    def predict(self, frame_bgr):
        try:
            x = _features(self.net, [frame_bgr], self.device)
        except torch.cuda.OutOfMemoryError:
            self.device = torch.device("cpu")
            x = _features(self.net.cpu(), [frame_bgr], self.device)
        if self.motion:
            flow, self.previous = _motion(frame_bgr, self.previous)
            x = torch.cat((x, flow[None]), 1)
        y, self.state = self.head(x.unsqueeze(0), self.state)
        probs = y[0, 0].sigmoid()
        p = probs[:-2]
        selected = _decode(self.keys, y[0, 0, :-2])
        return dict(keys=[k for k, v in zip(self.keys, selected) if v],
                    cursor=probs[-2:].tolist(), confidence=float(torch.maximum(p, 1-p).min()))


def _extract(folders, net, device):
    sequences = []
    for folder in folders:
        group = []
        last = object()
        for _, path, keys, xy, segment in _rows(folder):
            if group and segment != last:
                sequences.append(group)
                group = []
            last = segment
            group.append((path, keys, xy))
        if group:
            sequences.append(group)
    result = []
    for seq in sequences:
        previous = None
        flows = []
        chunks, labels, cursors = [], [], []
        for start in range(0, len(seq), 8):
            frames = []
            for path, keys, xy in seq[start:start+8]:
                try:
                    frame = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
                except (OSError, cv2.error):
                    continue
                if frame is not None and frame.shape == (576, 960, 3):
                    frames.append(frame)
                    flow, previous = _motion(frame, previous)
                    flows.append(flow)
                    labels.append(keys)
                    cursors.append(xy)
            if frames:
                try:
                    chunks.append(_features(net, frames, device))
                except torch.cuda.OutOfMemoryError:
                    device = torch.device("cpu")
                    chunks.append(_features(net.cpu(), frames, device))
        if chunks:
            features = torch.cat((torch.cat(chunks), torch.stack(flows)), 1)
            result.append((features, labels, torch.tensor(cursors, dtype=torch.float32)))
    if not result:
        raise ValueError("No valid frames in split")
    return result


def _mouse(keys, y):
    return y[:, [i for i, k in enumerate(keys) if k.startswith("mouse_")]].bool().any(1)


def _metrics(keys, truth, pred, xy, aim, baseline):
    active = truth.bool().any(1)
    accuracy = float((truth == pred).all(1)[active].float().mean()) if active.any() else 0.
    base = truth.new_tensor([k in baseline for k in keys])
    score = float((truth == base).all(1)[active].float().mean()) if active.any() else 0.

    def counts(key):
        if key not in keys:
            return 0, 0, 0
        i = keys.index(key)
        return int((truth[:, i] * pred[:, i]).sum()), int(truth[:, i].sum()), int(pred[:, i].sum())

    hits, attacks, attempts = counts("mouse_right")
    dodged, dodges, _ = counts("dodge")
    precision, recall, dodge = hits/max(1, attempts), hits/max(1, attacks), dodged/max(1, dodges)
    mask = _mouse(keys, truth) & torch.isfinite(xy).all(1)

    def error(target):
        return float((xy[mask] - target).norm(dim=1).mean()) if mask.any() else None

    err, center = error(aim[mask]), error(.5)
    passed = (int(active.sum()) >= 100 and accuracy >= .85 and accuracy > score
              and attacks >= 30 and min(precision, recall) >= .85 and dodges >= 10
              and dodge >= .7 and int(mask.sum()) >= 30 and err <= .12 and err < .8 * center)
    return dict(active_accuracy=accuracy, baseline=score, attack_precision=precision,
                attack_recall=recall, dodge_recall=dodge, cursor_error=err,
                center_error=center, active_frames=int(active.sum()), mouse_frames=int(mask.sum()),
                predicted_active=int(pred.bool().any(1).sum()), predicted_attacks=attempts,
                attacks=attacks, dodges=dodges, promoted=passed, approved=False)


def _targets(keys, labels):
    return torch.tensor([[k in row for k in keys] for row in labels], dtype=torch.float32)


def _chunks(data, keys):
    size = 32
    batches = []
    for features, labels, xy in data:
        n = len(features)
        pad = (-n) % size

        def blocks(t):
            return nn.functional.pad(t, (0, 0, 0, pad)).reshape(-1, size, t.size(1))

        valid = torch.arange(n + pad).reshape(-1, size) < n
        batches.append((blocks(features), blocks(_targets(keys, labels)), blocks(xy), valid))
    return tuple(torch.cat(column) for column in zip(*batches))


def _fit(data, keys):
    model = _MotionHead(keys)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    features, actions, coords, valid = _chunks(data, keys)
    importance = torch.where(actions.any(-1), 1., .2) * valid
    positives = (actions * importance[..., None]).sum((0, 1))
    negatives = importance.sum() - positives
    ratio = (negatives / positives.clamp_min(1)).clamp(.25, 100)
    classify = nn.BCEWithLogitsLoss(pos_weight=ratio, reduction="none")
    # Normalize over the epoch so short tails contribute in proportion to their length.
    batch_size = 8
    batches = math.ceil(len(features) / batch_size)
    mass = (negatives + ratio * positives).clamp_min(1) / batches
    aim_valid = valid & torch.isfinite(coords).all(-1)
    mouse = _mouse(keys, actions.flatten(0, 1)).reshape_as(valid)
    aim_weight = importance * aim_valid * (1 + 5 * mouse.float())
    aim_mass = aim_weight.sum().clamp_min(1) / batches
    for _ in range(20):
        for idx in torch.randperm(len(features)).split(batch_size):
            output, _ = model(features[idx])
            bce = classify(output[..., :-2], actions[idx])
            loss = ((bce * importance[idx, :, None]).sum((0, 1)) / mass).mean()
            mask = aim_valid[idx]
            if mask.any():
                delta = output[..., -2:][mask].sigmoid() - coords[idx][mask]
                loss = loss + 2 * (aim_weight[idx][mask] * delta.norm(dim=-1)).sum() / aim_mass
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
    return model.eval()


@torch.no_grad()
def _evaluate(model, keys, data, baseline):
    labels = [row for _, rows, _ in data for row in rows]
    # Validation-only actions are always missed. They cannot change the trained head.
    extra = sorted({k for row in labels for k in row} - set(keys))
    truth = _targets(keys + extra, labels)
    outputs = []
    for features, _, _ in data:
        state = None
        for x in features.split(64):
            out, state = model(x[None], state)
            outputs.append(out[0])
    out = torch.cat(outputs)
    pred = torch.zeros_like(truth)
    pred[:, :len(keys)] = _decode(keys, out[:, :-2])
    return _metrics(keys + extra, truth, pred, torch.cat([xy for _, _, xy in data]),
                    out[:, -2:].sigmoid(), baseline)


def train(root: Path, out: Path, device: str):
    training, heldout = _split(root)
    torch.manual_seed(42)
    torch.set_num_threads(4)
    net = _encoder(True)
    target = _device(device)
    try:
        net.to(target)
    except torch.cuda.OutOfMemoryError:
        target = torch.device("cpu")
        net.cpu()
    data = _extract(training, net, target)
    counts = Counter(tuple(row) for _, rows, _ in data for row in rows if row)
    keys = sorted({"mouse_right", "dodge"} | {k for row in counts for k in row})
    model = _fit(data, keys)
    baseline = counts.most_common(1)[0][0] if counts else ()
    validation = _extract(heldout, net, next(net.parameters()).device)
    metrics = _evaluate(model, keys, validation, baseline)
    metrics.update(device=str(next(model.parameters()).device),
                   encoder_device=str(next(net.parameters()).device),
                   train_frames=sum(len(x) for x, _, _ in data),
                   validation_frames=sum(len(x) for x, _, _ in validation),
                   train_sessions=[p.name for p in training],
                   validation_sessions=[p.name for p in heldout], baseline_keys=baseline)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        candidate = Path(tmp) / "candidate.pt"
        report = Path(tmp) / "metrics.json"
        torch.save(dict(keys=keys, encoder=net.cpu().state_dict(), head=model.state_dict()), candidate)
        report.write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf8")
        candidate.replace(out / candidate.name)
        report.replace(out / report.name)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    print(json.dumps(train(**vars(parser.parse_args()))))
