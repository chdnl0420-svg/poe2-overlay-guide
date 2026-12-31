"""Lightweight NumPy/OpenCV inference for local visual reward scoring."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Mapping, Sequence

import cv2
import numpy as np


ACTION_DIM = 56
ZONE_KIND_COUNT = 8
VEC_DIM = ACTION_DIM + ZONE_KIND_COUNT
IMG_H = 64
IMG_W = 96
CURSOR_SIGMA = 0.08
ZONE_KINDS = ("hideout", "field", "stash", "atlas", "vendor", "atlas_tree", "death", "other")
_ZONE_MAP = {name: idx for idx, name in enumerate(ZONE_KINDS)}
_ZONE_ALIASES = {
    "combat": "field",
    "vendor_dialog": "vendor",
    "town": "hideout",
    "hub": "hideout",
    "town_move": "hideout",
}
_EXPECTED_SHAPES = {
    "c1_w": (16, 10, 3, 3),
    "c1_b": (16,),
    "c2_w": (32, 16, 3, 3),
    "c2_b": (32,),
    "c3_w": (64, 32, 3, 3),
    "c3_b": (64,),
    "fc1_w": (192, 128),
    "fc1_b": (128,),
    "head_score_w": (128, 1),
    "head_score_b": (1,),
    "head_unc_w": (128, 1),
    "head_unc_b": (1,),
}
_GRID_Y = ((np.arange(IMG_H, dtype=np.float32) + 0.5) / IMG_H)[:, None]
_GRID_X = ((np.arange(IMG_W, dtype=np.float32) + 0.5) / IMG_W)[None, :]


def encode_zone_onehot(zone_kind: str | None) -> np.ndarray:
    vec = np.zeros(ZONE_KIND_COUNT, dtype=np.float32)
    key = (zone_kind or "").strip().lower()
    key = _ZONE_ALIASES.get(key, key)
    idx = _ZONE_MAP.get(key, _ZONE_MAP["other"])
    vec[idx] = 1.0
    return vec


def build_vec_in(action_vec: Sequence[float] | np.ndarray | None, zone_kind: str | None) -> np.ndarray:
    out = np.zeros(VEC_DIM, dtype=np.float32)
    if action_vec is not None:
        arr = np.asarray(action_vec, dtype=np.float32).ravel()
        n = min(ACTION_DIM, int(arr.size))
        if n > 0:
            out[:n] = np.nan_to_num(arr[:n], nan=0.0, posinf=1.0, neginf=-1.0)
    out[ACTION_DIM:] = encode_zone_onehot(zone_kind)
    return out


def _normalize_cursor(cursor) -> tuple[float, float] | None:
    if cursor is None or not isinstance(cursor, (tuple, list)) or len(cursor) != 2:
        return None
    u, v = cursor
    if isinstance(u, bool) or isinstance(v, bool):
        return None
    try:
        fu, fv = float(u), float(v)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(fu) and math.isfinite(fv)):
        return None
    if fu > 1.0 or fv > 1.0:
        fu /= 960.0
        fv /= 576.0
    if not (0.0 <= fu <= 1.0 and 0.0 <= fv <= 1.0):
        return None
    return fu, fv


def _frame_chw(frame: np.ndarray) -> np.ndarray:
    resized = cv2.resize(frame, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    arr = np.transpose(resized, (2, 0, 1)).astype(np.float32)
    arr *= np.float32(1.0 / 255.0)
    return arr


def build_img_in(
    before_frame: np.ndarray,
    after_frame: np.ndarray,
    cursor=None,
) -> np.ndarray:
    img = np.empty((10, IMG_H, IMG_W), dtype=np.float32)
    b_res = cv2.resize(before_frame, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    a_res = cv2.resize(after_frame, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    img[0:3] = b_res.transpose(2, 0, 1)
    img[3:6] = a_res.transpose(2, 0, 1)
    img[0:6] *= np.float32(1.0 / 255.0)
    np.subtract(img[3:6], img[0:3], out=img[6:9])
    norm_cursor = _normalize_cursor(cursor)
    if norm_cursor is None:
        img[9].fill(0.0)
    else:
        u, v = norm_cursor
        inv2 = np.float32(-0.5 / (CURSOR_SIGMA * CURSOR_SIGMA))
        dist2 = (_GRID_X - np.float32(u)) ** 2 + (_GRID_Y - np.float32(v)) ** 2
        np.exp(dist2 * inv2, out=img[9])
    return img


def _conv3x3_s2_p1_relu(
    x: np.ndarray,
    w_flat: np.ndarray,
    bias: np.ndarray,
    padded: np.ndarray,
    cols: np.ndarray,
) -> np.ndarray:
    channels, height, width = x.shape
    oh, ow = height // 2, width // 2
    padded[:, 1:-1, 1:-1] = x
    for dy in range(3):
        ys = slice(dy, dy + height, 2)
        cols[:, dy, 0] = padded[:, ys, 0:width:2]
        cols[:, dy, 1] = padded[:, ys, 1:width + 1:2]
        cols[:, dy, 2] = padded[:, ys, 2:width + 2:2]
    out = cv2.gemm(w_flat, cols.reshape(channels * 9, oh * ow), 1.0, None, 0.0)
    out += bias[:, None]
    out = out.reshape(bias.shape[0], oh, ow)
    np.maximum(out, 0.0, out=out)
    return out


class VisionRewardNet:
    """Pure NumPy/OpenCV scorer matching the fixed reward_net_v1.npz layout."""

    def __init__(self, weights: Mapping[str, np.ndarray]):
        loaded: dict[str, np.ndarray] = {}
        for key, shape in _EXPECTED_SHAPES.items():
            if key not in weights:
                raise KeyError(f"missing reward_net weight: {key}")
            arr = np.asarray(weights[key], dtype=np.float32)
            if arr.shape != shape:
                raise ValueError(f"shape mismatch for {key}: expected {shape}, got {arr.shape}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"non-finite values in {key}")
            loaded[key] = np.ascontiguousarray(arr)
        self._c1_w = np.ascontiguousarray(loaded["c1_w"].reshape(16, -1))
        self._c1_b = loaded["c1_b"]
        self._c2_w = np.ascontiguousarray(loaded["c2_w"].reshape(32, -1))
        self._c2_b = loaded["c2_b"]
        self._c3_w = np.ascontiguousarray(loaded["c3_w"].reshape(64, -1))
        self._c3_b = loaded["c3_b"]
        self._fc1_w = loaded["fc1_w"]
        self._fc1_b = loaded["fc1_b"]
        self._score_w = loaded["head_score_w"]
        self._score_b = loaded["head_score_b"]
        self._unc_w = loaded["head_unc_w"]
        self._unc_b = loaded["head_unc_b"]
        self._pad1 = np.zeros((10, IMG_H + 2, IMG_W + 2), dtype=np.float32)
        self._cols1 = np.empty((10, 3, 3, IMG_H // 2, IMG_W // 2), dtype=np.float32)
        self._pad2 = np.zeros((16, IMG_H // 2 + 2, IMG_W // 2 + 2), dtype=np.float32)
        self._cols2 = np.empty((16, 3, 3, IMG_H // 4, IMG_W // 4), dtype=np.float32)
        self._pad3 = np.zeros((32, IMG_H // 4 + 2, IMG_W // 4 + 2), dtype=np.float32)
        self._cols3 = np.empty((32, 3, 3, IMG_H // 8, IMG_W // 8), dtype=np.float32)

    @classmethod
    def load(cls, path: Path | str) -> "VisionRewardNet | None":
        target = Path(path)
        if not target.is_file():
            return None
        try:
            with np.load(target, allow_pickle=False) as data:
                return cls({key: data[key] for key in _EXPECTED_SHAPES})
        except Exception:
            return None

    @classmethod
    def latest_path(cls, root: Path | str) -> Path | None:
        base = Path(root)
        candidates = (
            base / "reward_ai" / "reward_net_v1.npz",
            base / "score_rl" / "reward_net_v1.npz",
        )
        dated: list[tuple[int, Path]] = []
        for p in candidates:
            try:
                if p.is_file():
                    dated.append((int(p.stat().st_mtime_ns), p))
            except OSError:
                continue
        if not dated:
            return None
        dated.sort(key=lambda item: item[0], reverse=True)
        return dated[0][1]

    @classmethod
    def load_from_root(cls, root: Path | str) -> "VisionRewardNet | None":
        base = Path(root)
        candidates = (
            base / "reward_ai" / "reward_net_v1.npz",
            base / "score_rl" / "reward_net_v1.npz",
        )
        existing = [p for p in candidates if p.is_file()]
        existing.sort(key=lambda p: p.stat().st_mtime_ns, reverse=True)
        for cand in existing:
            loaded = cls.load(cand)
            if loaded is not None:
                return loaded
        return None

    def forward(self, img_in: np.ndarray, vec_in: np.ndarray) -> tuple[float, float]:
        h1 = _conv3x3_s2_p1_relu(np.asarray(img_in, dtype=np.float32), self._c1_w, self._c1_b, self._pad1, self._cols1)
        h2 = _conv3x3_s2_p1_relu(h1, self._c2_w, self._c2_b, self._pad2, self._cols2)
        h3 = _conv3x3_s2_p1_relu(h2, self._c3_w, self._c3_b, self._pad3, self._cols3)
        pooled = np.concatenate((h3.mean(axis=(1, 2)), h3.max(axis=(1, 2))))
        fc_in = np.concatenate((pooled, np.asarray(vec_in, dtype=np.float32).ravel()[:VEC_DIM]))
        h_fc = np.maximum(0.0, fc_in @ self._fc1_w + self._fc1_b)
        score_raw = float((h_fc @ self._score_w + self._score_b)[0])
        score = float(math.tanh(max(-20.0, min(20.0, score_raw))) * 3.0)
        unc_raw = float((h_fc @ self._unc_w + self._unc_b)[0])
        uncertainty = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, unc_raw)))))
        return score, uncertainty

    def predict(
        self,
        before_frame: np.ndarray,
        after_frame: np.ndarray,
        cursor,
        action_vec: Sequence[float] | np.ndarray | None,
        zone_kind: str | None,
    ) -> tuple[float, float, np.ndarray]:
        img_in = build_img_in(before_frame, after_frame, cursor)
        vec_in = build_vec_in(action_vec, zone_kind)
        score, uncertainty = self.forward(img_in, vec_in)
        return score, uncertainty, vec_in
