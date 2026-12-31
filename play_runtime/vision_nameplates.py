import json
import re
from pathlib import Path

import cv2
import numpy as np

from .vision_policy_evidence import open_shared


def _normalize(patches):
    matrix = patches.reshape(len(patches), -1).astype(np.float32)
    matrix -= matrix.mean(axis=1, keepdims=True)
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1.e-5)


class LabelBank:
    SHAPE = (11, 36)
    MAX_SAMPLES = 64

    def __init__(self, groups, features):
        self.groups = groups
        self.features = features
        self.mean = features.mean(axis=0).reshape(self.SHAPE)

    @classmethod
    def fit(cls, examples):
        seen = set()
        sources = {}
        groups = []
        patches = []
        for session, patch in examples:
            if patch.shape != cls.SHAPE or patch.dtype != np.uint8 or patch.std() < 15:
                raise ValueError("invalid nameplate patch")
            low, high = np.percentile(patch, (40, 95))
            if high - low < 25:
                raise ValueError("insufficient nameplate contrast")
            patch = np.clip((patch.astype(np.float32) - low) * (185 / (high - low)), 0, 255).astype(np.uint8)
            if patch.tobytes() in seen:
                continue
            seen.add(patch.tobytes())
            groups.append(sources.setdefault(session, len(sources)))
            patches.append(patch)
        if len(sources) < 2 or len(patches) > cls.MAX_SAMPLES:
            raise ValueError("independent nameplate samples required")
        return cls(np.array(groups), _normalize(np.stack(patches)))

    @classmethod
    def load(cls, folder):
        root = Path(folder) / "reward_ai"
        index = root / "audited_transitions.jsonl"
        if not index.is_file() or index.is_symlink():
            return None
        examples = []
        seen = set()
        try:
            with open_shared(index) as stream:
                limit = 32 * 1024 * 1024
                size = stream.seek(0, 2)
                stream.seek(max(0, size - limit))
                snapshot = stream.read(limit)
            for line in reversed(snapshot.splitlines()):
                if b"click/device" not in line or len(line) > 65536:
                    continue
                try:
                    example = cls._evidence(root, json.loads(line))
                except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError, cv2.error):
                    continue
                if example is None or example[1].tobytes() in seen:
                    continue
                examples.append(example)
                seen.add(example[1].tobytes())
                if len(examples) == cls.MAX_SAMPLES:
                    break
            return cls.fit(examples)
        except (OSError, ValueError):
            return None

    @classmethod
    def _evidence(cls, root, row):
        from .vision_atlas_mapping import _detect_atlas_top_chrome
        if (not isinstance(row, dict) or row.get("source_kind") != "online_audit"
                or row.get("kind") != "hideout" or row.get("actions") != ["click/device"]
                or row.get("api_category") != "device" or row.get("is_hard_negative")
                or not 0 < row["api_score"] < float("inf") or row["api_confidence"] not in (2, 3)):
            return None
        session, sample = row["session_id"], row["sample_id"]
        if (not re.fullmatch(r"audit_[A-Za-z0-9_-]{1,150}", session)
                or not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", sample)):
            return None
        folder = root / "inbox_audits" / session / sample

        def read(name, limit):
            path = folder / name
            if path.resolve() != root.resolve() / "inbox_audits" / session / sample / name:
                raise ValueError("invalid evidence path")
            with open_shared(path) as stream:
                raw = stream.read(limit + 1)
            if not raw or len(raw) > limit:
                raise ValueError("invalid evidence size")
            return raw

        record = json.loads(read("sample.json", 65536))
        if not isinstance(record, dict) or record.get("sample_id") != sample:
            return None
        meta = record.get("action_meta")
        if (not isinstance(meta, dict) or meta.get("action") != "click/device" or meta.get("screen") != "hideout"
                or not row.get("zone") or row["zone"] != meta.get("zone") or meta.get("coord_space") != "960x576"):
            return None
        px, py = meta["point"]
        cx, cy = row["cursor"]
        if any(type(value) not in (int, float) for value in (px, py, cx, cy)):
            return None
        x, y = round(px), round(py)
        if ((x, y) != (round(cx * 960), round(cy * 576)) or not 18 <= x <= 942 or not 5 <= y <= 570):
            return None

        def frame(name):
            image = cv2.imdecode(np.frombuffer(read(name, 1048576), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape != (576, 960, 3):
                raise ValueError("invalid audit frame")
            return image

        before = frame("before.jpg")
        if _detect_atlas_top_chrome(before, 576, 960) or not _detect_atlas_top_chrome(frame("after.jpg"), 576, 960):
            return None
        group = record.get("session_id") or re.sub(r"_p\d+$", "", session)
        if not isinstance(group, str):
            return None
        return group, cv2.cvtColor(before[y-5:y+6, x-18:x+18], cv2.COLOR_BGR2GRAY)

    def locate(self, frame):
        if frame.shape != (576, 960, 3):
            return None
        roi = cv2.cvtColor(frame[40:454, 28:896], cv2.COLOR_BGR2GRAY)
        response = cv2.matchTemplate(roi.astype(np.float32), self.mean, cv2.TM_CCOEFF_NORMED)
        peaks = (response > .47) & (response == cv2.dilate(response, np.ones((5, 5), np.uint8)))
        ys, xs = np.where(peaks)
        if not 0 < len(xs) <= 128:
            return None
        windows = np.lib.stride_tricks.sliding_window_view(roi, self.SHAPE)
        patches = windows[ys, xs]
        scores = _normalize(patches) @ self.features.T
        best = scores.argmax(axis=1)
        other = self.groups[best, None] != self.groups
        support = np.where(other, scores, -1).max(axis=1)
        matches = np.flatnonzero((scores.max(axis=1) >= .82) & (support >= .70)
                                 & (patches.std(axis=(1, 2)) >= 15))
        if len(matches) != 1:
            return None
        index = matches[0]
        return int(xs[index]) + 28 + self.SHAPE[1] // 2, int(ys[index]) + 40 + self.SHAPE[0] // 2
