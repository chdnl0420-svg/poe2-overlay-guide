"""Map-local weak supervision. Only completed comparisons reach disk."""
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import json
from math import dist
from pathlib import Path
from time import monotonic, time

import cv2
import numpy as np
import torch

if __package__:
    from . import local_monster_trial as trial
else:
    import local_monster_trial as trial


def near(p, points):
    return any(dist(p, q) <= 36 for q in points)


def improved(old, new):
    return new[0] > old[0] and new[1] <= old[1]


@dataclass
class Sample:
    at: float
    image: np.ndarray
    ordinary: list
    positive: list
    negative: list


def diverse(rows, minimum):
    return (sum(bool(r.ordinary) for r in rows) >= minimum
            and len({(x // 96, y // 96) for r in rows for x, y in r.ordinary}) >= 4
            and rows[-1].at - rows[0].at >= 15)


def heat(points):
    return trial.target([(x, y, None) for x, y in points])


class Learner:
    def __init__(self, root):
        self.root = Path(root)
        self.cooldown = 0
        self._reset(None)

    def _reset(self, zone):
        self.zone = zone
        self.rows = deque(maxlen=48)
        self.seen = deque(maxlen=256)
        self.failures = deque(maxlen=64)
        self.support = deque(maxlen=256)
        self.candidate = self.optimizer = None
        self.training = []
        self.validation = []
        self.after = 0

    def observe(self, image, metadata, predictions):
        # Predictions alone never supply evidence.
        zone = metadata.get("zone")
        if zone != self.zone:
            self._reset(zone)
        now = monotonic()
        if not zone or self.candidate is not None or now < self.after:
            return
        ordinary, positive, negative = [], [], []
        for x, y in metadata.get("points", [])[:64]:
            if not near((x, y), ordinary):
                ordinary.append((x, y))
        positive.extend(ordinary)
        feedback = metadata.get("feedback", [])[:64]
        for x, y, ok in feedback:
            if ok is True and not near((x, y), positive):
                positive.append((x, y))
        self.support.extend((now, p) for p in positive)
        trusted = [p for t, p in self.support if now - t <= 4]
        self.failures = deque(((t, p) for t, p in self.failures
                               if now - t <= 4 and not near(p, trusted)), maxlen=64)
        previous = [p for _, p in self.failures]
        for x, y, ok in feedback:
            p = (x, y)
            if ok is False and not near(p, trusted):
                if near(p, previous) and not near(p, negative):
                    negative.append(p)
                elif not near(p, negative):
                    self.failures.append((now, p))
        if not (positive or negative) or (self.rows and now - self.rows[-1].at < 2):
            return
        thumb = cv2.resize(image, (32, 18), interpolation=cv2.INTER_AREA)
        if any(cv2.absdiff(thumb, old).mean() < 5 for old in self.seen):
            return
        self.seen.append(thumb)
        self.rows.append(Sample(now, image.copy(), ordinary, positive, negative))
        self.failures.clear()

    def _split(self):
        if len(self.rows) < 28:
            return False
        check = list(self.rows)[-12:]
        train = [r for r in self.rows if r.at <= check[0].at - 10]
        if (len(train) < 16 or not diverse(train, 12) or not diverse(check, 8)
                or sum(bool(r.negative) for r in check) < 3):
            return False
        self.training, self.validation = train, check
        self.rows.clear()
        self.failures.clear()
        self.support.clear()
        self.total = sum(len(r.positive) for r in check)
        self.negatives = sum(len(r.negative) for r in check)
        self.scores = [[0, 0], [0, 0]]
        return True

    @torch.inference_mode(False)
    @torch.enable_grad()
    def tick(self, model):
        now = monotonic()
        if self.candidate is None:
            if now < self.cooldown or not self._split():
                return
            self.cooldown = now + 300
            self.candidate = deepcopy(model).train().requires_grad_(True)
            self.optimizer = torch.optim.Adam(self.candidate.parameters(), lr=1e-5)
        device = next(model.parameters()).device
        batch = self.training or self.validation
        rows = batch[:2]
        x = torch.cat([trial.prepare(r.image) for r in rows]).to(device)
        if self.training:
            pos = torch.cat([heat(r.positive) for r in rows]).to(device)
            neg = torch.cat([heat(r.negative) for r in rows]).to(device)
            logits = self.candidate(x)
            # Unlabelled pixels carry zero weight.
            softplus = torch.nn.functional.softplus
            loss = (pos * softplus(-logits) + .1 * neg * softplus(logits)).sum()
            self.optimizer.zero_grad()
            (loss / (pos + neg).sum().clamp_min(1)).backward()
            self.optimizer.step()
            del batch[:2]
            return
        with torch.no_grad():
            for net, score in zip((model, self.candidate.eval()), self.scores):
                maps = net(x)[:, 0].float().cpu().numpy()
                if not np.isfinite(maps).all():
                    self._reset(self.zone)
                    return
                for row, grid in zip(rows, maps):
                    top = trial.peaks(grid)
                    score[0] += sum(near(p, top) for p in row.positive)
                    score[1] += sum(near(p, top) for p in row.negative)
        del batch[:2]
        if not batch:
            return self._finish()

    def _finish(self):
        won = improved(*self.scores)
        winner = self.candidate if won else None
        self.candidate = self.optimizer = None
        now = monotonic()
        self.after = now + 10
        self.cooldown = now + 300
        metrics = dict(timestamp=time(), promoted=won, positives=self.total,
                       negatives=self.negatives)
        for name, (hits, bad) in zip(("current", "candidate"), self.scores):
            metrics[name] = dict(recall5_at36=hits / self.total, negative_matches=bad)
        if won:
            tmp = self.root / "hybrid_best.pt.tmp"
            torch.save(winner.state_dict(), tmp)
            tmp.replace(self.root / "hybrid_best.pt")
        audit = self.root / "hybrid_metrics.json.tmp"
        audit.write_text(json.dumps(metrics), encoding="utf8")
        audit.replace(self.root / "hybrid_metrics.json")
        return winner
