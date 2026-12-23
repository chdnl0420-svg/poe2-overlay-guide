"""Screen-only behavior cloning. Produces a candidate, never installs it."""
import argparse
import hashlib
import io
from collections import Counter
import json
import math
from pathlib import Path
import re
import runpy
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

DIM = 576 * 6
ACTION = re.compile(r"move_(up|down|left|right)|mouse_(left|right|middle|x1|x2)|dodge|skill_[0-9]{1,2}")


def _folders(root, name):
    base = root.resolve() / name
    if base.resolve() != base:
        raise ValueError("Redirected sessions")
    if not base.exists():
        return []
    sessions = []
    for folder in base.iterdir():
        if name == "vision_feedback" and not folder.name.startswith("api_"):
            continue
        manifest = folder / "manifest.jsonl"
        if (manifest.resolve() == manifest and manifest.is_file()
                and manifest.stat().st_nlink == 1):
            sessions.append((manifest.stat().st_mtime_ns, folder))
    return [p for _, p in sorted(sessions)]


def _split(root, prior=None, frozen=()):
    pinned = {p.name.casefold() for p in frozen}
    ordered = [p for p in _folders(root, "sessions") if p.name.casefold() not in pinned]
    if prior is not None:
        train, val = ([name.casefold() for name in prior[field]]
                      for field in ("train_sessions", "validation_sessions"))
        known = set(train + val)
        if not train or not val or len(known) != len(train + val):
            raise ValueError("Invalid previous split")
        fresh = [p for p in ordered if p.name.casefold() not in known]
        cut = len(fresh)
        if not frozen and len(fresh) >= 2:
            cut -= max(1, len(fresh)//5)
        training = [p for p in ordered if p.name.casefold() in train] + fresh[:cut]
        heldout = [p for p in ordered if p.name.casefold() in val] + fresh[cut:]
        if not training or not (heldout or frozen):
            raise ValueError("Missing human training or validation data")
        return training, heldout or frozen
    if frozen and len(ordered) == 1:
        return ordered, frozen
    if len(ordered) < 2:
        raise ValueError("Need separate training and validation sessions")
    cut = len(ordered) * 4 // 5
    return ordered[:cut], ordered[cut:]


def _rows(folder, feedback=False):
    rows = []
    with (folder / "manifest.jsonl").open("rb") as stream:
        for line in stream:
            try:
                row = json.loads(line)
                t, keys = float(row["t"]), row["actions"]
                if not math.isfinite(t) or not isinstance(keys, list) or not all(
                        isinstance(k, str) and ACTION.fullmatch(k) for k in keys):
                    continue
                if feedback:
                    reward = row.get("reward")
                    if type(reward) not in (int, float) or not -1 <= reward <= 1:
                        continue
                elif "reward" in row:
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
                if feedback:
                    xy = [reward, 0.]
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


class _Labels(list):
    def __init__(self):
        super().__init__()
        self.timestamps = []
        self.weights = []


def _teacher_weights(root):
    path = root.resolve() / "vision_teacher_weights.json"
    try:
        if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_nlink != 1:
            return {}
        saved = json.loads(path.read_bytes())
        if isinstance(saved, dict):
            return {k: float(v) for k, v in saved.items()
                    if re.fullmatch("[0-9a-f]{64}", k)
                    and type(v) in (int, float) and .25 <= v <= 6}
    except (OSError, ValueError, RuntimeError):
        pass
    return {}


def _extract(folders, net, device, feedback=False, excluded=(), on_frames=None, *, weights=None):
    if feedback:
        weights = None
    sequences = []
    for folder in folders:
        group = []
        last = object()
        for t, path, keys, xy, segment in _rows(folder, feedback):
            if group and segment != last:
                sequences.append(group)
                group = []
            last = segment
            group.append((t, path, keys, xy))
        if group:
            sequences.append(group)
    total = sum(map(len, sequences))
    processed = 0
    if total and on_frames is not None:
        on_frames(0, total)
    result = []
    for seq in sequences:
        previous = None
        flows = []
        chunks, labels, cursors = [], _Labels(), []
        for start in range(0, len(seq), 8):
            frames = []
            for t, path, keys, xy in seq[start:start+8]:
                try:
                    raw = np.fromfile(path, np.uint8)
                    digest = hashlib.sha256(raw).hexdigest() if excluded or weights else None
                    if excluded and digest in excluded:
                        continue
                    frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                except (OSError, cv2.error):
                    continue
                if frame is not None and frame.shape == (576, 960, 3):
                    frames.append(frame)
                    flow, previous = _motion(frame, previous)
                    flows.append(flow)
                    labels.append(keys)
                    labels.timestamps.append(t)
                    if weights:
                        labels.weights.append(weights.get(digest, 1.))
                    cursors.append(xy)
            if frames:
                try:
                    chunks.append(_features(net, frames, device))
                except torch.cuda.OutOfMemoryError:
                    device = torch.device("cpu")
                    chunks.append(_features(net.cpu(), frames, device))
            # Count examined inputs, including excluded or unreadable frames.
            processed += min(8, len(seq) - start)
            if on_frames is not None:
                on_frames(processed, total)
        if chunks:
            features = torch.cat((torch.cat(chunks), torch.stack(flows)), 1)
            result.append((features, labels, torch.tensor(cursors, dtype=torch.float32)))
    if not result and not feedback:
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


def _chunks(data, keys, *, weighted=False):
    size = 32
    batches = []
    for features, labels, xy in data:
        n = len(features)
        pad = (-n) % size

        def blocks(t):
            return nn.functional.pad(t, (0, 0, 0, pad)).reshape(-1, size, t.size(1))

        valid = torch.arange(n + pad).reshape(-1, size) < n
        batch = (blocks(features), blocks(_targets(keys, labels)), blocks(xy), valid)
        if weighted:
            values = getattr(labels, "weights", None)
            scale = torch.tensor(values, dtype=torch.float32) if values else torch.ones(n)
            batch += (blocks(scale.reshape(n, 1)).squeeze(-1),)
        batches.append(batch)
    return tuple(torch.cat(column) for column in zip(*batches))


def _expand(old, previous, keys):
    model = _MotionHead(keys) if isinstance(old, _MotionHead) else _Head(len(keys))
    state = model.state_dict()
    indices = [keys.index(k) for k in previous] + [len(keys), len(keys)+1]
    for name, tensor in old.state_dict().items():
        if name in ("out.weight", "out.bias", "skip.weight"):
            state[name][indices] = tensor
        elif name != "movement":
            state[name] = tensor
    model.load_state_dict(state)
    return model


def _reward_loss(logits, chosen, rewards):
    # Bernoulli likelihood only for keys actually pressed.
    penalty = nn.functional.softplus(-logits * rewards.sign().unsqueeze(-1))
    per_frame = (penalty * chosen).sum(-1) / chosen.sum(-1).clamp_min(1)
    return (per_frame * rewards.abs()).sum() / rewards.ne(0).sum().clamp_min(1)


def _auxiliary(data, keys):
    sequences = []
    known = set(keys)
    for features, labels, values in data:
        values = values.clone()
        for i, row in enumerate(labels):
            if not row or not known.issuperset(row):
                values[i, 0] = 0
        sequences.append((features, labels, values))
    if not sequences:
        return None
    x, chosen, values, valid = _chunks(sequences, keys)
    rewards = values[..., 0] * valid
    keep = rewards.ne(0).any(1)
    return (x[keep], chosen[keep], rewards[keep]) if keep.any() else None


def _forward(model, features, state=None):
    if isinstance(model, _Head):
        features = features[..., :DIM]
    return model(features, state)


def _fit(data, keys, model=None, auxiliary=None, on_epoch=None):
    if model is None:
        model = _MotionHead(keys)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    features, actions, coords, valid, scale = _chunks(data, keys, weighted=True)
    importance = torch.where(actions.any(-1), 1., .2) * valid
    positives = (actions * importance[..., None]).sum((0, 1))
    negatives = importance.sum() - positives
    ratio = (negatives / positives.clamp_min(1)).clamp(.25, 100)
    # Keep class balancing independent of grading so it cannot cancel a rare action's grade.
    importance = importance * scale
    positives = (actions * importance[..., None]).sum((0, 1))
    negatives = importance.sum() - positives
    classify = nn.BCEWithLogitsLoss(pos_weight=ratio, reduction="none")
    # Normalize over the epoch so short tails contribute in proportion to their length.
    batch_size = 8
    batches = math.ceil(len(features) / batch_size)
    mass = (negatives + ratio * positives).clamp_min(1) / batches
    aim_valid = valid & torch.isfinite(coords).all(-1)
    mouse = _mouse(keys, actions.flatten(0, 1)).reshape_as(valid)
    aim_weight = importance * aim_valid * (1 + 5 * mouse.float())
    aim_mass = aim_weight.sum().clamp_min(1) / batches
    if auxiliary is not None:
        ax, chosen, rewards = auxiliary
        # Bound the auxiliary share by both sample count and loss coefficient.
        weight = min(.1, int(rewards.ne(0).sum()) / int(valid.sum()))
    for epoch in range(1, 21):
        for idx in torch.randperm(len(features)).split(batch_size):
            output, _ = _forward(model, features[idx])
            bce = classify(output[..., :-2], actions[idx])
            loss = ((bce * importance[idx, :, None]).sum((0, 1)) / mass).mean()
            mask = aim_valid[idx]
            if mask.any():
                delta = output[..., -2:][mask].sigmoid() - coords[idx][mask]
                loss = loss + 2 * (aim_weight[idx][mask] * delta.norm(dim=-1)).sum() / aim_mass
            if auxiliary is not None:
                sample = torch.randint(len(ax), (len(idx),))
                logits, _ = _forward(model, ax[sample])
                aux = _reward_loss(logits[..., :-2], chosen[sample], rewards[sample])
                loss = (1 - weight) * loss + weight * aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
        if on_epoch is not None:
            on_epoch(epoch)
    return model.eval()


def _dodge_edges(rows, flags):
    # Legacy lists have no clock, so only same-frame matches are reliable.
    times = getattr(rows, "timestamps", None)
    previous = None
    span = 0
    held = False
    for i, flag in enumerate(flags):
        t = times[i] if times is not None else i
        if times is not None and previous is not None and not 0 <= t - previous <= .5:
            span += 1
            held = False
        if flag and not held:
            yield span, t
        held, previous = flag, t


def _train_dodge_counts(data):
    frames = events = 0
    for _, rows, _ in data:
        flags = ["dodge" in row for row in rows]
        frames += sum(flags)
        events += sum(1 for _ in _dodge_edges(rows, flags))
    return frames, events


def _dodge_events(data, predictions):
    expected = predicted = matched = offset = 0
    for _, rows, _ in data:
        actual = list(_dodge_edges(rows, ("dodge" in row for row in rows)))
        expected += len(actual)
        i = 0
        for span, t in _dodge_edges(rows, predictions[offset:offset + len(rows)]):
            predicted += 1
            while i < len(actual) and actual[i] < (span, t - .25):
                i += 1
            if i < len(actual) and actual[i] <= (span, t + .25):
                matched += 1
                i += 1
        offset += len(rows)
    return dict(expected=expected, predicted=predicted, matched=matched,
                misses=expected - matched, false_positives=predicted - matched,
                precision=matched / max(1, predicted), recall=matched / max(1, expected),
                f1=2 * matched / max(1, expected + predicted), insufficient=expected < 20)


@torch.no_grad()
def _evaluate(model, keys, data, baseline, *, predictions=None):
    labels = [row for _, rows, _ in data for row in rows]
    # Validation-only actions are always missed. They cannot change the trained head.
    extra = sorted({k for row in labels for k in row} - set(keys))
    truth = _targets(keys + extra, labels)
    outputs = []
    for features, _, _ in data:
        state = None
        for x in features.split(64):
            out, state = _forward(model, x[None], state)
            outputs.append(out[0])
    out = torch.cat(outputs)
    pred = torch.zeros_like(truth)
    pred[:, :len(keys)] = _decode(keys, out[:, :-2])
    actions = keys + extra
    metrics = _metrics(actions, truth, pred, torch.cat([xy for _, _, xy in data]),
                       out[:, -2:].sigmoid(), baseline)
    flags = pred[:, actions.index("dodge")].tolist() if "dodge" in actions else [False] * len(labels)
    metrics["dodge_events"] = _dodge_events(data, flags)
    if predictions is not None:
        predictions.extend([key for key, down in zip(actions, row) if down]
                           for row in pred.tolist())
    return metrics


def _prior(root):
    folder = root.resolve().parent / "vision-policy"
    checkpoint, report = folder / "candidate.pt", folder / "metrics.json"
    if not checkpoint.exists() and not report.exists():
        return None, None
    for path in (checkpoint, report):
        if path.resolve() != path or not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError("Invalid prior pair")
    metrics = json.loads(report.read_text(encoding="utf8"))
    raw = checkpoint.read_bytes()
    if metrics.get("sha256") != hashlib.sha256(raw).hexdigest():
        raise ValueError("Prior checkpoint digest mismatch")
    for field in ("train_sessions", "validation_sessions"):
        if not isinstance(metrics.get(field), list):
            raise ValueError("Missing previous split")
    policy = VisionPolicy(io.BytesIO(raw), "cpu")
    if len(set(policy.keys)) != len(policy.keys):
        raise ValueError("Duplicate prior actions")
    return policy, metrics


def _regressed(old, new):
    return (any(new[k] < old[k] for k in ("active_accuracy", "attack_precision",
                                          "attack_recall", "dodge_recall"))
            or (old["cursor_error"] is not None and
                (new["cursor_error"] is None or new["cursor_error"] > old["cursor_error"])))


def _exam_split(root, prior):
    exam = runpy.run_path(Path(__file__).with_name("vision_exam.py"))
    snapshot = exam["_snapshot"](root, prior)
    if snapshot is None:
        training, heldout = _split(root)
        snapshot = exam["_snapshot"](root, dict(
            train_sessions=[p.name for p in training],
            validation_sessions=[p.name for p in heldout]))
    index, frozen, history = snapshot
    if prior and "exam" in prior and (not history.is_file() or not history.stat().st_size):
        raise ValueError("Missing exam history")
    training, heldout = _split(root, prior, frozen)
    hashes = {v for k, v in index["files"].items() if k.lower().endswith(".jpg")}
    return exam, training, heldout, hashes


def _v2_regressed(prior, current):
    # History may include rejected candidates. Compare with the installed model.
    old = (prior or {}).get("exam_v2") or {}
    return bool(current.get("ready") and current.get("exam_id")
                and current["exam_id"] == old.get("exam_id")
                and old.get("score") is not None and current.get("score") is not None
                and current["score"] < old["score"])


def train(root: Path, out: Path, device: str, progress=None, *, teacher=False):
    last = -1

    def emit(percent, detail):
        nonlocal last
        if progress is not None and percent > last:
            progress(percent, detail)
            last = percent

    def frames(label, start, end):
        def update(done, total):
            emit(start + (end - start) * done // total, f"{label} {done}/{total} 프레임")
        return update

    emit(0, "학습 준비")
    background = (root / "vision_background.flag").is_file()
    if background:
        device = "cpu"
        cv2.setNumThreads(1)
        torch.set_num_threads(1)
    previous, prior = _prior(root)
    exam, training, heldout, v1_excluded = _exam_split(root, prior)
    # The isolated worker (-I) does not put the bundled package on sys.path.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    try:
        exam_v2 = runpy.run_path(Path(__file__).with_name("vision_exam_v2.py"),
                                 run_name="play_runtime.vision_exam_v2")
        excluded = v1_excluded | exam_v2["prepare"](root)
    finally:
        sys.path.pop(0)
    emit(1, "화면 분석 모델 준비")
    torch.manual_seed(42)
    torch.set_num_threads(1 if background else 4)
    net = previous.net if previous else _encoder(True)
    target = _device(device)
    try:
        net.to(target)
    except torch.cuda.OutOfMemoryError:
        target = torch.device("cpu")
        net.cpu()
    options = {"weights": _teacher_weights(root)} if teacher is True else {}
    data = _extract(training, net, target, excluded=excluded,
                    on_frames=frames("학습", 2, 40), **options)
    counts = Counter(tuple(row) for _, rows, _ in data for row in rows if row)
    keys = sorted({"mouse_right", "dodge"} | {k for row in counts for k in row})
    initial = None
    if previous:
        keys = sorted(set(keys).union(previous.keys))
        initial = _expand(previous.head, previous.keys, keys)
    emit(41, "피드백 확인")
    feedback = _extract(_folders(root, "vision_feedback"), net,
                        next(net.parameters()).device, feedback=True, excluded=excluded,
                        on_frames=frames("피드백", 42, 45))
    auxiliary = _auxiliary(feedback, keys)
    emit(46, "반복 학습 준비")
    model = _fit(data, keys, initial, auxiliary,
                 on_epoch=lambda n: emit(46 + 30 * n // 20, f"반복 학습 {n}/20"))
    baseline = counts.most_common(1)[0][0] if counts else ()
    independent = heldout[0].parent == root.resolve() / "sessions"
    validation = _extract(heldout, net, next(net.parameters()).device,
                          excluded=v1_excluded if independent else (),
                          on_frames=frames("검증", 77, 86))
    emit(87, "별도 세션 검증")
    metrics = _evaluate(model, keys, validation, baseline)
    old = _evaluate(previous.head, previous.keys, validation, baseline) if previous else None
    regressed = old is not None and _regressed(old, metrics)
    if regressed:
        metrics["promoted"] = False
    feedback_count = int(auxiliary[2].ne(0).sum()) if auxiliary is not None else 0
    metrics.update(resumed=previous is not None, regressed=regressed,
                   previous_accuracy=old["active_accuracy"] if old else None,
                   previous_active_accuracy=old["active_accuracy"] if old else None,
                   feedback_frames=feedback_count, feedback_count=feedback_count)
    dodge_frames, dodge_events = _train_dodge_counts(data)
    metrics.update(train_dodge_frames=dodge_frames, train_dodge_events=dodge_events,
                   device=str(next(model.parameters()).device),
                   encoder_device=str(next(net.parameters()).device),
                   train_frames=sum(len(x) for x, _, _ in data),
                   validation_frames=sum(len(x) for x, _, _ in validation),
                   train_sessions=[p.name for p in training],
                   validation_sessions=[p.name for p in heldout], baseline_keys=baseline)
    # Remember unavailable recordings too, in case they are restored later.
    if prior:
        for field in ("train_sessions", "validation_sessions"):
            present = {name.casefold() for name in metrics[field]}
            metrics[field].extend(n for n in prior[field] if n.casefold() not in present)
    if prior and "exam" in prior:
        metrics["exam"] = prior["exam"]
    history = root / "vision_exam" / "results.jsonl"
    offset = history.stat().st_size if history.exists() else 0
    emit(89, "고정 시험")

    def exam_extract(*args, **kwargs):
        return _extract(*args, **kwargs, on_frames=frames("고정 시험", 90, 95))

    metrics["exam"] = exam["evaluate"](root, metrics, model, previous, keys, net,
                                       dict(globals(), _extract=exam_extract))
    metrics["exam_v2"] = exam_v2["evaluate"](root, model, keys, net, globals())
    if metrics["exam"]["regressed"] or _v2_regressed(prior, metrics["exam_v2"]):
        metrics.update(regressed=True, promoted=False)
    # Only published reports survive the bridge's final acceptance decision.
    adopted = dict((prior or {}).get("exam_adoptions", {}))
    if not metrics["regressed"]:
        adopted[str(offset)] = "검증 통과" if metrics["promoted"] else "예측 전용"
    metrics["exam_adoptions"] = dict(list(adopted.items())[-5:])
    emit(96, "후보 모델 저장")
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        candidate = Path(tmp) / "candidate.pt"
        report = Path(tmp) / "metrics.json"
        torch.save(dict(keys=keys, encoder=net.cpu().state_dict(), head=model.state_dict()), candidate)
        metrics["sha256"] = hashlib.sha256(candidate.read_bytes()).hexdigest()
        report.write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf8")
        candidate.replace(out / candidate.name)
        report.replace(out / report.name)
    if metrics["regressed"]:
        events = metrics["dodge_events"]
        emit(97, f"성능 하락 학습 회피 {dodge_frames}프레임 {dodge_events}회 "
                 f"검증 실제 {events['expected']}회 예측 {events['predicted']}회 "
                 f"일치 {events['matched']}회 누락 {events['misses']}회 오탐 {events['false_positives']}회")
    emit(98, "검증 보고서 저장 완료")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    print(json.dumps(train(**vars(parser.parse_args()))))
