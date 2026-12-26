from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


VISION_MOVE_ACTIONS: Tuple[str, ...] = (
    "move_up",
    "move_up+move_right",
    "move_right",
    "move_down+move_right",
    "move_down",
    "move_down+move_left",
    "move_left",
    "move_up+move_left",
)
NUM_MOVE_ACTIONS = len(VISION_MOVE_ACTIONS)
OBS_DIM = 14
POLICY_VERSION = 1

ACTION_DIR_UNIT: Tuple[Tuple[float, float], ...] = (
    (0.0, -1.0),
    (0.7071, -0.7071),
    (1.0, 0.0),
    (0.7071, 0.7071),
    (0.0, 1.0),
    (-0.7071, 0.7071),
    (-1.0, 0.0),
    (-0.7071, -0.7071),
)

_MAX_VISITED_SCENES = 512
_PROGRESS_REWARD = 0.30
_REVISIT_PENALTY = -0.12
_NOVELTY_STRUCT_THRESHOLD = 0.095
_REVISIT_STRUCT_THRESHOLD = 0.055
_FRONTIER_MIN_DISP = 16.0
_FRONTIER_MIN_STREAK = 2
_HANNING_WIN = np.outer(np.hanning(96), np.hanning(160)).astype(np.float32)


@dataclass
class VisionMoveDecision:
    action_idx: int
    action_name: str
    keys: List[str]
    prob: float
    entropy: float
    obs: List[float]
    reason: str = "vision_move_rl"


@dataclass
class _FrameAnalysis:
    reliable: bool
    roi_gray: Optional[np.ndarray]
    full_gray: Optional[np.ndarray]
    struct_fp: Optional[np.ndarray]


@dataclass
class _TranslationCheck:
    coherent: bool
    dx: float
    dy: float
    shift_mag: float
    response: float
    wrap_repetition: bool


def extract_visual_move_obs(
    frame_bgr: np.ndarray,
    *,
    flow_dx: float = 0.0,
    flow_dy: float = 0.0,
    static_streak: int = 0,
    last_action_idx: int = -1,
    last_blocked: bool = False,
) -> List[float]:
    if frame_bgr is None or getattr(frame_bgr, "ndim", 0) != 3:
        return [0.0] * OBS_DIM
    h, w = frame_bgr.shape[:2]
    y0, y1 = int(h * 0.14), int(h * 0.78)
    x0, x1 = int(w * 0.12), int(w * 0.88)
    roi = frame_bgr[y0:y1, x0:x1]
    if roi.size == 0:
        return [0.0] * OBS_DIM
    small = cv2.resize(roi, (64, 40), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 45, 120)
    mh, mw = gray.shape[0] // 2, gray.shape[1] // 2
    quads_e = (
        edges[:mh, :mw],
        edges[:mh, mw:],
        edges[mh:, :mw],
        edges[mh:, mw:],
    )
    quads_g = (
        gray[:mh, :mw],
        gray[:mh, mw:],
        gray[mh:, :mw],
        gray[mh:, mw:],
    )
    e_feats = [round(float(q.mean()) / 255.0, 4) for q in quads_e]
    g_feats = [round(float(q.mean()) / 255.0, 4) for q in quads_g]
    fx = max(-1.0, min(1.0, float(flow_dx) / 16.0))
    fy = max(-1.0, min(1.0, float(flow_dy) / 16.0))
    st = max(0.0, min(1.0, float(static_streak) / 10.0))
    blk = 1.0 if last_blocked else 0.0
    if 0 <= last_action_idx < NUM_MOVE_ACTIONS:
        ux, uy = ACTION_DIR_UNIT[last_action_idx]
    else:
        ux, uy = 0.0, 0.0
    return e_feats + [round(fx, 4), round(fy, 4), round(st, 4), blk, round(ux, 4), round(uy, 4)] + g_feats


def measure_frame_motion_mag(prev_bgr: Optional[np.ndarray], curr_bgr: Optional[np.ndarray]) -> Tuple[float, float, float]:
    if (
        prev_bgr is None
        or curr_bgr is None
        or getattr(prev_bgr, "shape", None) != getattr(curr_bgr, "shape", None)
        or getattr(curr_bgr, "ndim", 0) != 3
    ):
        return 0.0, 0.0, 0.0
    h, w = curr_bgr.shape[:2]
    y0, y1 = int(h * 0.16), int(h * 0.74)
    x0, x1 = int(w * 0.18), int(w * 0.82)
    a = cv2.resize(cv2.cvtColor(prev_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), (160, 96), interpolation=cv2.INTER_AREA)
    b = cv2.resize(cv2.cvtColor(curr_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY), (160, 96), interpolation=cv2.INTER_AREA)
    diff_mean = float(cv2.absdiff(a, b).mean())
    try:
        (dx, dy), resp = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32))
        if not (math.isfinite(dx) and math.isfinite(dy) and resp > 0.05):
            dx, dy = 0.0, 0.0
    except Exception:
        dx, dy = 0.0, 0.0
    shift_mag = math.hypot(dx, dy)
    effective_mag = max(shift_mag, diff_mean * 0.45 if diff_mean >= 3.5 else 0.0)
    return float(dx), float(dy), float(effective_mag)


def extract_scene_fingerprint(frame_bgr: Optional[np.ndarray]) -> Optional[np.ndarray]:
    if frame_bgr is None or getattr(frame_bgr, "ndim", 0) != 3 or frame_bgr.size == 0:
        return None
    h, w = frame_bgr.shape[:2]
    if h < 120 or w < 200:
        return None
    roi = frame_bgr[int(h * 0.16) : int(h * 0.74), int(w * 0.16) : int(w * 0.84)]
    if roi.size == 0:
        return None
    small = cv2.resize(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (16, 10), interpolation=cv2.INTER_AREA).astype(np.float32)
    flat = (small / 255.0).ravel()
    std = float(flat.std())
    if std > 0.015:
        norm = np.clip((flat - float(flat.mean())) / (std * 3.0) + 0.5, 0.0, 1.0)
        return (0.5 * flat + 0.5 * norm).astype(np.float32)
    return flat


def _analyze_frame(frame_bgr: Optional[np.ndarray]) -> _FrameAnalysis:
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3 or frame_bgr.size == 0:
        return _FrameAnalysis(False, None, None, None)
    if frame_bgr.shape[2] < 3:
        return _FrameAnalysis(False, None, None, None)
    h, w = frame_bgr.shape[:2]
    if h < 120 or w < 200:
        return _FrameAnalysis(False, None, None, None)
    if not np.all(np.isfinite(frame_bgr)):
        return _FrameAnalysis(False, None, None, None)
    roi = frame_bgr[int(h * 0.16) : int(h * 0.74), int(w * 0.16) : int(w * 0.84)]
    if roi.size == 0:
        return _FrameAnalysis(False, None, None, None)
    roi_gray = cv2.resize(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (160, 96), interpolation=cv2.INTER_AREA).astype(np.float32)
    gray_std = float(roi_gray.std())
    gx = np.abs(np.diff(roi_gray, axis=1))
    gy = np.abs(np.diff(roi_gray, axis=0))
    mean_grad = 0.5 * (float(gx.mean()) + float(gy.mean()))
    active_grad_frac = 0.5 * (float((gx >= 6.0).mean()) + float((gy >= 6.0).mean()))
    dark_frac = float((roi_gray <= 8.0).mean())
    bright_frac = float((roi_gray >= 247.0).mean())
    reliable = (
        gray_std >= 8.0
        and mean_grad >= 2.0
        and active_grad_frac >= 0.04
        and dark_frac <= 0.92
        and bright_frac <= 0.92
    )
    if not reliable:
        return _FrameAnalysis(False, None, None, None)
    full_gray = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (160, 96), interpolation=cv2.INTER_AREA).astype(np.float32)
    gn = np.clip((roi_gray - float(roi_gray.mean())) / max(gray_std * 3.0, 1e-3) + 0.5, 0.0, 1.0)
    sx = cv2.Sobel(roi_gray, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(roi_gray, cv2.CV_32F, 0, 1, ksize=3)
    gm = np.hypot(sx, sy)
    gmn = np.clip(gm / max(float(gm.mean()) * 2.5, 1e-3), 0.0, 1.0)
    a1 = cv2.resize(gn, (16, 10), interpolation=cv2.INTER_AREA).astype(np.float32)
    a2 = cv2.resize(gmn, (16, 10), interpolation=cv2.INTER_AREA).astype(np.float32)
    struct_fp = np.stack([a1, a2], axis=-1)
    return _FrameAnalysis(True, roi_gray, full_gray, struct_fp)


def _shift_tolerant_struct_dist(fp1: np.ndarray, fp2: np.ndarray, max_shift: int = 1) -> float:
    h, w = fp1.shape[:2]
    best = 1.0
    for dy in range(-max_shift, max_shift + 1):
        y1a = max(0, -dy)
        y1b = h - max(0, dy)
        y2a = max(0, dy)
        y2b = h - max(0, -dy)
        for dx in range(-max_shift, max_shift + 1):
            x1a = max(0, -dx)
            x1b = w - max(0, dx)
            x2a = max(0, dx)
            x2b = w - max(0, -dx)
            d = float(np.abs(fp1[y1a:y1b, x1a:x1b] - fp2[y2a:y2b, x2a:x2b]).mean())
            if d < best:
                best = d
    return best


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 4 or b.size < 4:
        return 0.0
    sa = float(a.std())
    sb = float(b.std())
    if sa < 1e-4 or sb < 1e-4:
        return 0.0
    an = a - float(a.mean())
    bn = b - float(b.mean())
    return float((an * bn).mean() / (sa * sb))


def _check_axis_wrap(a: np.ndarray, b: np.ndarray, shift: int, axis: int) -> bool:
    if abs(shift) < 3:
        return False
    size = a.shape[axis]
    k = min(abs(shift), size // 3)
    if k < 3:
        return False
    if axis == 1:
        if shift < 0:
            enter = b[:, size - k :]
            exited = a[:, :k]
        else:
            enter = b[:, :k]
            exited = a[:, size - k :]
    else:
        if shift < 0:
            enter = b[size - k :, :]
            exited = a[:k, :]
        else:
            enter = b[:k, :]
            exited = a[size - k :, :]
    corr = _safe_corr(enter, exited)
    mae = float(np.abs(enter - exited).mean())
    return corr >= 0.72 or (corr >= 0.55 and mae <= 0.35)


def _measure_coherent_translation(prev: Optional[_FrameAnalysis], curr: Optional[_FrameAnalysis]) -> _TranslationCheck:
    empty = _TranslationCheck(False, 0.0, 0.0, 0.0, 0.0, False)
    if prev is None or curr is None or not prev.reliable or not curr.reliable:
        return empty
    if prev.roi_gray is None or curr.roi_gray is None:
        return empty
    a = (prev.roi_gray - float(prev.roi_gray.mean())) / max(float(prev.roi_gray.std()), 1e-3)
    b = (curr.roi_gray - float(curr.roi_gray.mean())) / max(float(curr.roi_gray.std()), 1e-3)
    try:
        (dx, dy), resp = cv2.phaseCorrelate(a * _HANNING_WIN, b * _HANNING_WIN)
    except Exception:
        return empty
    if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(resp)):
        return empty
    shift_mag = math.hypot(dx, dy)
    if shift_mag < 2.5 or shift_mag > 56.0 or resp < 0.12:
        return _TranslationCheck(False, float(dx), float(dy), float(shift_mag), float(resp), False)
    h, w = a.shape
    ix = int(round(dx))
    iy = int(round(dy))
    if abs(ix) >= w // 2 or abs(iy) >= h // 2:
        return _TranslationCheck(False, float(dx), float(dy), float(shift_mag), float(resp), False)
    ya0 = max(0, -iy)
    ya1 = h - max(0, iy)
    yb0 = max(0, iy)
    yb1 = h - max(0, -iy)
    xa0 = max(0, -ix)
    xa1 = w - max(0, ix)
    xb0 = max(0, ix)
    xb1 = w - max(0, -ix)
    ov_a = a[ya0:ya1, xa0:xa1]
    ov_b = b[yb0:yb1, xb0:xb1]
    un_a = a[yb0:yb1, xb0:xb1]
    un_b = b[yb0:yb1, xb0:xb1]
    if ov_a.size < 400:
        return _TranslationCheck(False, float(dx), float(dy), float(shift_mag), float(resp), False)
    aligned_mae = float(np.abs(ov_a - ov_b).mean())
    unaligned_mae = float(np.abs(un_a - un_b).mean())
    aligned_corr = _safe_corr(ov_a, ov_b)
    if aligned_corr < 0.45 or aligned_mae > unaligned_mae * 0.85:
        return _TranslationCheck(False, float(dx), float(dy), float(shift_mag), float(resp), False)
    mh = ov_a.shape[0] // 2
    mw = ov_a.shape[1] // 2
    quad_slices = (
        (slice(0, mh), slice(0, mw)),
        (slice(0, mh), slice(mw, ov_a.shape[1])),
        (slice(mh, ov_a.shape[0]), slice(0, mw)),
        (slice(mh, ov_a.shape[0]), slice(mw, ov_a.shape[1])),
    )
    coherent_quads = 0
    for ys, xs in quad_slices:
        qa = ov_a[ys, xs]
        qb = ov_b[ys, xs]
        ua = un_a[ys, xs]
        ub = un_b[ys, xs]
        q_al = float(np.abs(qa - qb).mean())
        q_un = float(np.abs(ua - ub).mean())
        if q_al < q_un * 0.92 and _safe_corr(qa, qb) >= 0.30:
            coherent_quads += 1
    if coherent_quads < 3:
        return _TranslationCheck(False, float(dx), float(dy), float(shift_mag), float(resp), False)
    wrap_rep = _check_axis_wrap(a, b, ix, 1) or _check_axis_wrap(a, b, iy, 0)
    if not wrap_rep and prev.full_gray is not None and curr.full_gray is not None:
        fa = (prev.full_gray - float(prev.full_gray.mean())) / max(float(prev.full_gray.std()), 1e-3)
        fb = (curr.full_gray - float(curr.full_gray.mean())) / max(float(curr.full_gray.std()), 1e-3)
        try:
            (fdx, fdy), fresp = cv2.phaseCorrelate(fa * _HANNING_WIN, fb * _HANNING_WIN)
            if math.isfinite(fdx) and math.isfinite(fdy) and fresp >= 0.10:
                fix = int(round(fdx))
                fiy = int(round(fdy))
                wrap_rep = _check_axis_wrap(fa, fb, fix, 1) or _check_axis_wrap(fa, fb, fiy, 0)
        except Exception:
            pass
    if wrap_rep:
        return _TranslationCheck(False, float(dx), float(dy), float(shift_mag), float(resp), True)
    return _TranslationCheck(True, float(dx), float(dy), float(shift_mag), float(resp), False)


def compute_move_reward(
    motion_mag: float,
    *,
    was_static: bool = False,
    static_streak: int = 0,
    repeated_blocked_action: bool = False,
    novelty_dist: Optional[float] = None,
    combat_engaged: bool = False,
    map_completed: bool = False,
    just_escaped_block: bool = False,
    verified_progress: Optional[bool] = None,
    revisit_detected: Optional[bool] = None,
    detour_exempt: bool = False,
    scene_reliable: bool = True,
    revisit_already_penalized: bool = False,
) -> float:
    if not math.isfinite(motion_mag):
        return 0.0
    if combat_engaged or map_completed:
        return 0.0
    if motion_mag < 2.0:
        penalty = -0.45
        if repeated_blocked_action:
            penalty -= 0.25
        if static_streak >= 4:
            penalty -= 0.10
        return max(-1.0, round(float(penalty), 4))
    if not scene_reliable:
        return 0.0
    if verified_progress is True:
        return round(float(_PROGRESS_REWARD), 4)
    if verified_progress is False:
        if revisit_detected and not just_escaped_block and not was_static and not detour_exempt and not revisit_already_penalized:
            return round(float(_REVISIT_PENALTY), 4)
        return 0.0
    if novelty_dist is None or not math.isfinite(novelty_dist):
        return 0.0
    if novelty_dist >= _NOVELTY_STRUCT_THRESHOLD and not just_escaped_block and not was_static and not detour_exempt:
        return round(float(_PROGRESS_REWARD), 4)
    if (
        novelty_dist <= 0.048
        and not just_escaped_block
        and not was_static
        and not detour_exempt
        and not revisit_already_penalized
    ):
        return round(float(_REVISIT_PENALTY), 4)
    return 0.0


def _softmax(logits: List[float], temperature: float = 1.0) -> List[float]:
    t = max(0.2, float(temperature))
    scaled = [x / t for x in logits]
    m = max(scaled)
    exps = [math.exp(max(-30.0, min(30.0, x - m))) for x in scaled]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
        os.replace(tmp_name, str(path))
    except Exception:
        try:
            Path(tmp_name).unlink(missing_ok=True)
        except Exception:
            pass
        raise


class VisionMovePolicyRL:
    def __init__(
        self,
        training_root: Path,
        *,
        model_hash: str = "default",
        lr: float = 0.12,
        critic_lr: float = 0.08,
        entropy_bonus: float = 0.02,
        seed: Optional[int] = None,
    ) -> None:
        self.training_root = Path(training_root)
        self.model_hash = str(model_hash or "default")
        self.lr = float(lr)
        self.critic_lr = float(critic_lr)
        self.entropy_bonus = float(entropy_bonus)
        self._rng = random.Random(seed)
        self.policy_dir = self.training_root / "ppo_vision_move" / self.model_hash
        self.policy_path = self.policy_dir / "move_policy.json"
        self.log_path = self.training_root / "ppo_vision_move" / "session.jsonl"

        self.weights: List[List[float]] = [[0.0] * OBS_DIM for _ in range(NUM_MOVE_ACTIONS)]
        self.bias: List[float] = [0.0] * NUM_MOVE_ACTIONS
        self.critic_w: List[float] = [0.0] * OBS_DIM
        self.critic_b: float = 0.0

        self.decisions: int = 0
        self.learns: int = 0
        self.escape_successes: int = 0
        self.novelty_discoveries: int = 0
        self.revisit_penalties: int = 0
        self.last_novelty: float = 0.0
        self.last_reward_reason: str = ""
        self.policy_changed: bool = False
        self.last_action: str = ""
        self.last_reward: float = 0.0
        self.last_motion_mag: float = 0.0
        self.last_probs: List[float] = [1.0 / NUM_MOVE_ACTIONS] * NUM_MOVE_ACTIONS

        self._pending: Optional[VisionMoveDecision] = None
        self._pending_was_static: bool = False
        self._pending_frame_analysis: Optional[_FrameAnalysis] = None
        self._last_obs_analysis: Optional[_FrameAnalysis] = None
        self._last_action_idx: int = -1
        self._last_blocked: bool = False
        self._recent_blocked_counts: List[int] = [0] * NUM_MOVE_ACTIONS
        self._visited_fingerprints: List[np.ndarray] = []
        self._visited_struct_fps: List[np.ndarray] = []
        self._visited_positions: List[Tuple[float, float]] = []
        self._pos: Tuple[float, float] = (0.0, 0.0)
        self._last_step_vec: Optional[Tuple[float, float]] = None
        self._frontier_streak: int = 0
        self._frontier_disp: Tuple[float, float] = (0.0, 0.0)
        self._pending_frontier_entry: Optional[Tuple[np.ndarray, Tuple[float, float]]] = None
        self._in_revisit_zone: bool = False
        self._last_revisit_anchor_idx: int = -1
        self._detour_grace_steps: int = 0
        self._hold_action_idx: int = -1
        self._hold_until_mono: float = 0.0
        self._hold_duration_sec: float = 1.25
        self._policy_sha: str = ""

        self._load()

    def _compute_sha(self) -> str:
        raw = json.dumps(
            {
                "v": POLICY_VERSION,
                "w": [[round(x, 6) for x in row] for row in self.weights],
                "b": [round(x, 6) for x in self.bias],
                "cw": [round(x, 6) for x in self.critic_w],
                "cb": round(self.critic_b, 6),
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _load(self) -> None:
        if not self.policy_path.is_file():
            self._policy_sha = self._compute_sha()
            return
        try:
            data = json.loads(self.policy_path.read_text(encoding="utf-8"))
            if int(data.get("version", 0)) != POLICY_VERSION:
                self._policy_sha = self._compute_sha()
                return
            w = data.get("weights")
            b = data.get("bias")
            cw = data.get("critic_w")
            cb = data.get("critic_b", 0.0)
            if (
                isinstance(w, list)
                and len(w) == NUM_MOVE_ACTIONS
                and all(isinstance(r, list) and len(r) == OBS_DIM for r in w)
                and isinstance(b, list)
                and len(b) == NUM_MOVE_ACTIONS
                and isinstance(cw, list)
                and len(cw) == OBS_DIM
            ):
                self.weights = [[float(v) for v in r] for r in w]
                self.bias = [float(v) for v in b]
                self.critic_w = [float(v) for v in cw]
                self.critic_b = float(cb)
                expected = str(data.get("sha256") or "")
                actual = self._compute_sha()
                if expected and expected != actual:
                    self.weights = [[0.0] * OBS_DIM for _ in range(NUM_MOVE_ACTIONS)]
                    self.bias = [0.0] * NUM_MOVE_ACTIONS
                    self.critic_w = [0.0] * OBS_DIM
                    self.critic_b = 0.0
                    self._policy_sha = self._compute_sha()
                else:
                    self._policy_sha = actual
        except Exception:
            self._policy_sha = self._compute_sha()

    def _save(self) -> None:
        self._policy_sha = self._compute_sha()
        payload = {
            "version": POLICY_VERSION,
            "model_hash": self.model_hash,
            "weights": self.weights,
            "bias": self.bias,
            "critic_w": self.critic_w,
            "critic_b": self.critic_b,
            "decisions": self.decisions,
            "learns": self.learns,
            "escape_successes": self.escape_successes,
            "sha256": self._policy_sha,
            "updated_at": time.time(),
        }
        _atomic_write_json(self.policy_path, payload)

    def _logits(self, obs: List[float]) -> List[float]:
        out: List[float] = []
        for a in range(NUM_MOVE_ACTIONS):
            row = self.weights[a]
            val = self.bias[a]
            for i in range(OBS_DIM):
                val += row[i] * obs[i]
            val -= 0.55 * float(self._recent_blocked_counts[a])
            out.append(max(-8.0, min(8.0, val)))
        return out

    def _value(self, obs: List[float]) -> float:
        val = self.critic_b
        for i in range(OBS_DIM):
            val += self.critic_w[i] * obs[i]
        return max(-5.0, min(5.0, val))

    def _record_visited_anchor(self, struct_fp: np.ndarray, pos: Tuple[float, float]) -> None:
        self._visited_struct_fps.append(struct_fp)
        self._visited_positions.append(pos)
        self._visited_fingerprints.append(struct_fp.ravel())
        if len(self._visited_struct_fps) > _MAX_VISITED_SCENES:
            self._visited_struct_fps.pop(0)
            self._visited_positions.pop(0)
            self._visited_fingerprints.pop(0)

    def _reset_frontier_momentum(self) -> None:
        self._frontier_streak = 0
        self._frontier_disp = (0.0, 0.0)
        self._last_step_vec = None
        self._pending_frontier_entry = None

    def decide(
        self,
        frame_bgr: np.ndarray,
        *,
        flow_dx: float = 0.0,
        flow_dy: float = 0.0,
        static_streak: int = 0,
        allowed_keys: Optional[set] = None,
    ) -> VisionMoveDecision:
        obs = extract_visual_move_obs(
            frame_bgr,
            flow_dx=flow_dx,
            flow_dy=flow_dy,
            static_streak=static_streak,
            last_action_idx=self._last_action_idx,
            last_blocked=self._last_blocked,
        )
        logits = self._logits(obs)
        temp = 1.25 if static_streak >= 3 else 1.0
        probs = _softmax(logits, temperature=temp)
        if allowed_keys is not None:
            masked = []
            for idx, name in enumerate(VISION_MOVE_ACTIONS):
                ks = name.split("+")
                masked.append(probs[idx] if all(k in allowed_keys for k in ks) else 0.0)
            s = sum(masked)
            if s > 0.0:
                probs = [p / s for p in masked]
        entropy = -sum(p * math.log(max(p, 1e-9)) for p in probs if p > 0.0)
        now_m = time.monotonic()
        can_keep_hold = (
            0 <= self._hold_action_idx < NUM_MOVE_ACTIONS
            and now_m < self._hold_until_mono
            and not self._last_blocked
            and static_streak < 2
            and probs[self._hold_action_idx] > 0.0
        )
        if can_keep_hold:
            chosen = self._hold_action_idx
        else:
            r = self._rng.random()
            acc = 0.0
            chosen = NUM_MOVE_ACTIONS - 1
            for idx, p in enumerate(probs):
                acc += p
                if r <= acc:
                    chosen = idx
                    break
            self._hold_action_idx = chosen
            self._hold_until_mono = now_m + self._hold_duration_sec
        action_name = VISION_MOVE_ACTIONS[chosen]
        keys = action_name.split("+")
        dec = VisionMoveDecision(
            action_idx=chosen,
            action_name=action_name,
            keys=keys,
            prob=float(probs[chosen]),
            entropy=float(entropy),
            obs=obs,
        )
        self._pending = dec
        self._pending_was_static = bool(static_streak >= 3)
        self._pending_frame_analysis = _analyze_frame(frame_bgr)
        self.decisions += 1
        self.last_action = action_name
        self.last_probs = [round(p, 4) for p in probs]
        return dec

    def reset_exploration_memory(self) -> None:
        self._visited_fingerprints.clear()
        self._visited_struct_fps.clear()
        self._visited_positions.clear()
        self._pos = (0.0, 0.0)
        self._reset_frontier_momentum()
        self._in_revisit_zone = False
        self._last_revisit_anchor_idx = -1
        self._detour_grace_steps = 0
        self._last_obs_analysis = None
        self._pending_frame_analysis = None
        self.revisit_penalties = 0
        self.last_novelty = 0.0
        self.last_reward_reason = ""

    def _evaluate_outcome(
        self,
        motion_mag: float,
        *,
        a_idx: int,
        static_streak: int,
        frame_bgr: Optional[np.ndarray],
        combat_engaged: bool,
        map_completed: bool,
        prev_analysis: Optional[_FrameAnalysis],
    ) -> Tuple[float, str, Optional[float], bool, bool]:
        if not math.isfinite(motion_mag):
            self._reset_frontier_momentum()
            return 0.0, "unreliable_motion", None, False, False

        safe_motion = float(motion_mag)
        moved = safe_motion >= 2.0
        just_escaped_block = moved and bool(self._last_blocked or self._pending_was_static)

        if combat_engaged or map_completed:
            self._reset_frontier_momentum()
            curr_analysis = _analyze_frame(frame_bgr) if frame_bgr is not None else None
            if curr_analysis is not None and curr_analysis.reliable:
                self._last_obs_analysis = curr_analysis
            reason = "combat_evade_neutral" if combat_engaged else "completed_return_neutral"
            return 0.0, reason, None, False, just_escaped_block

        was_blocked = not moved
        repeated_blocked = was_blocked and (self._last_action_idx == a_idx and self._last_blocked)

        if was_blocked:
            self._reset_frontier_momentum()
            reward = compute_move_reward(
                safe_motion,
                was_static=self._pending_was_static,
                static_streak=static_streak,
                repeated_blocked_action=repeated_blocked,
            )
            reason = "repeated_blocked_stuck" if (repeated_blocked or static_streak >= 4) else "blocked_stuck"
            return reward, reason, None, True, False

        curr_analysis = _analyze_frame(frame_bgr) if frame_bgr is not None else None

        if frame_bgr is None:
            self._reset_frontier_momentum()
            reason = "escape_neutral" if just_escaped_block else "no_frame_evidence"
            return 0.0, reason, None, False, just_escaped_block

        if curr_analysis is None or not curr_analysis.reliable or curr_analysis.struct_fp is None:
            self._reset_frontier_momentum()
            return 0.0, "unreliable_scene", None, False, just_escaped_block

        if not self._visited_struct_fps:
            if (
                prev_analysis is not None
                and prev_analysis.reliable
                and prev_analysis.struct_fp is not None
                and float(np.abs(curr_analysis.struct_fp - prev_analysis.struct_fp).mean()) >= 0.08
            ):
                self._record_visited_anchor(prev_analysis.struct_fp, (0.0, 0.0))
            self._record_visited_anchor(curr_analysis.struct_fp, (0.0, 0.0))
            self._pos = (0.0, 0.0)
            self._last_obs_analysis = curr_analysis
            self._reset_frontier_momentum()
            return 0.0, "first_frame_baseline", None, False, just_escaped_block

        ref_prev = prev_analysis if (prev_analysis is not None and prev_analysis.reliable) else self._last_obs_analysis
        trans = _measure_coherent_translation(ref_prev, curr_analysis)

        direct_dists = [float(np.abs(curr_analysis.struct_fp - fp).mean()) for fp in self._visited_struct_fps]
        nearest_idx = int(np.argmin(direct_dists))
        min_direct_dist = direct_dists[nearest_idx]
        min_shift_dist = min(
            _shift_tolerant_struct_dist(curr_analysis.struct_fp, fp, max_shift=1)
            for fp in self._visited_struct_fps
        )
        novelty_val = round(min(1.0, max(0.0, float(min_shift_dist))), 4)
        self.last_novelty = novelty_val

        is_reversal = False
        if trans.coherent and not trans.wrap_repetition:
            vx = -trans.dx
            vy = -trans.dy
            if self._last_step_vec is not None:
                pvx, pvy = self._last_step_vec
                denom = math.hypot(vx, vy) * math.hypot(pvx, pvy)
                if denom > 1e-6 and ((vx * pvx + vy * pvy) / denom) < -0.35:
                    is_reversal = True
            self._pos = (self._pos[0] + vx, self._pos[1] + vy)
            self._last_step_vec = (vx, vy)
            if is_reversal:
                self._frontier_streak = 0
                self._frontier_disp = (0.0, 0.0)
                self._pending_frontier_entry = None
            else:
                self._frontier_streak += 1
                self._frontier_disp = (self._frontier_disp[0] + vx, self._frontier_disp[1] + vy)
        else:
            self._reset_frontier_momentum()

        min_pos_dist = min(
            math.hypot(self._pos[0] - px, self._pos[1] - py)
            for px, py in self._visited_positions
        )
        frontier_disp_mag = math.hypot(self._frontier_disp[0], self._frontier_disp[1])
        self._last_obs_analysis = curr_analysis

        verified_novel = (
            trans.coherent
            and not trans.wrap_repetition
            and not is_reversal
            and self._frontier_streak >= _FRONTIER_MIN_STREAK
            and min_pos_dist >= _FRONTIER_MIN_DISP
            and frontier_disp_mag >= _FRONTIER_MIN_DISP
            and min_shift_dist >= _NOVELTY_STRUCT_THRESHOLD
            and min_direct_dist >= _NOVELTY_STRUCT_THRESHOLD
        )

        if verified_novel:
            if self._pending_frontier_entry is not None:
                p_fp, p_pos = self._pending_frontier_entry
                p_min_existing = min(
                    _shift_tolerant_struct_dist(p_fp, fp, max_shift=1)
                    for fp in self._visited_struct_fps
                )
                p_curr_dist = _shift_tolerant_struct_dist(p_fp, curr_analysis.struct_fp, max_shift=1)
                if p_min_existing >= 0.08 and p_curr_dist >= 0.08:
                    self._record_visited_anchor(p_fp, p_pos)
            self._record_visited_anchor(curr_analysis.struct_fp, self._pos)
            self._pending_frontier_entry = None
            self._frontier_disp = (0.0, 0.0)
            self._in_revisit_zone = False
            self._last_revisit_anchor_idx = -1
            self._detour_grace_steps = 0
            self.novelty_discoveries += 1
            reward = compute_move_reward(
                safe_motion,
                novelty_dist=novelty_val,
                verified_progress=True,
                scene_reliable=True,
            )
            return reward, "verified_progress", novelty_val, False, just_escaped_block

        structural_revisit = min_direct_dist <= _REVISIT_STRUCT_THRESHOLD
        spatial_revisit = is_reversal and min_pos_dist <= 10.0 and len(self._visited_positions) >= 2
        if structural_revisit:
            self._pos = self._visited_positions[nearest_idx]
        if structural_revisit or spatial_revisit:
            if just_escaped_block:
                self._detour_grace_steps = 1
                return 0.0, "escape_neutral", novelty_val, False, True
            if self._detour_grace_steps > 0:
                self._detour_grace_steps -= 1
                return 0.0, "detour_neutral", novelty_val, False, False
            already_penalized = self._in_revisit_zone and (self._last_revisit_anchor_idx == nearest_idx)
            reward = compute_move_reward(
                safe_motion,
                was_static=self._pending_was_static,
                novelty_dist=novelty_val,
                just_escaped_block=False,
                verified_progress=False,
                revisit_detected=True,
                scene_reliable=True,
                revisit_already_penalized=already_penalized,
            )
            if not already_penalized:
                self._in_revisit_zone = True
                self._last_revisit_anchor_idx = nearest_idx
                self.revisit_penalties += 1
                return reward, "revisit_penalty", novelty_val, False, False
            return reward, "revisit_repeat_neutral", novelty_val, False, False

        if just_escaped_block:
            self._detour_grace_steps = 1
        elif self._detour_grace_steps > 0:
            self._detour_grace_steps -= 1

        if trans.coherent and not trans.wrap_repetition and min_direct_dist > 0.07:
            self._in_revisit_zone = False
            self._last_revisit_anchor_idx = -1

        if trans.wrap_repetition:
            return 0.0, "scroll_repetition", novelty_val, False, just_escaped_block
        if not trans.coherent:
            return 0.0, "no_coherent_translation", novelty_val, False, just_escaped_block
        if is_reversal:
            return 0.0, "oscillation_reversal", novelty_val, False, just_escaped_block
        self._pending_frontier_entry = (curr_analysis.struct_fp, self._pos)
        return 0.0, "frontier_advancing", novelty_val, False, just_escaped_block

    def observe_outcome(
        self,
        motion_mag: float,
        *,
        static_streak: int = 0,
        frame_bgr: Optional[np.ndarray] = None,
        combat_engaged: bool = False,
        map_completed: bool = False,
    ) -> Optional[float]:
        dec = self._pending
        if dec is None:
            return None
        prev_analysis = self._pending_frame_analysis
        self._pending = None
        self._pending_frame_analysis = None
        a_idx = dec.action_idx
        obs = dec.obs

        reward, reason, novelty_val, was_blocked, just_escaped_block = self._evaluate_outcome(
            motion_mag,
            a_idx=a_idx,
            static_streak=static_streak,
            frame_bgr=frame_bgr,
            combat_engaged=combat_engaged,
            map_completed=map_completed,
            prev_analysis=prev_analysis,
        )

        if was_blocked:
            self._recent_blocked_counts[a_idx] = min(6, self._recent_blocked_counts[a_idx] + 1)
            self._hold_until_mono = 0.0
        elif math.isfinite(motion_mag) and float(motion_mag) >= 2.0:
            self._recent_blocked_counts = [max(0, c - 1) for c in self._recent_blocked_counts]
            self._recent_blocked_counts[a_idx] = 0
            if self._pending_was_static or just_escaped_block:
                self.escape_successes += 1

        self._last_action_idx = a_idx
        self._last_blocked = was_blocked
        self.last_reward = round(float(reward), 4)
        self.last_reward_reason = reason
        safe_motion_log = round(float(motion_mag), 3) if math.isfinite(motion_mag) else 0.0
        self.last_motion_mag = round(float(motion_mag), 4) if math.isfinite(motion_mag) else 0.0

        probs_before = _softmax(self._logits(obs))
        if math.isfinite(reward) and reward != 0.0:
            before_sha = self._policy_sha
            value = self._value(obs)
            advantage = max(-1.5, min(1.5, reward - value))

            for k in range(NUM_MOVE_ACTIONS):
                grad_logit = (1.0 if k == a_idx else 0.0) - probs_before[k]
                step = self.lr * advantage * grad_logit
                self.bias[k] = max(-4.0, min(4.0, self.bias[k] + step))
                row = self.weights[k]
                for i in range(OBS_DIM):
                    row[i] = max(-3.0, min(3.0, row[i] + step * obs[i]))

            td_err = reward - value
            self.critic_b = max(-3.0, min(3.0, self.critic_b + self.critic_lr * td_err))
            for i in range(OBS_DIM):
                self.critic_w[i] = max(-3.0, min(3.0, self.critic_w[i] + self.critic_lr * td_err * obs[i]))

            self.learns += 1
            self._save()
            if self._policy_sha != before_sha:
                self.policy_changed = True
        else:
            advantage = 0.0

        safe_novelty: Optional[float] = None
        if novelty_val is not None and math.isfinite(novelty_val):
            safe_novelty = round(max(0.0, min(1.0, float(novelty_val))), 4)

        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(
                    json.dumps(
                        {
                            "ts": time.time(),
                            "action": dec.action_name,
                            "motion_mag": safe_motion_log,
                            "reward": round(float(reward), 4),
                            "advantage": round(float(advantage), 4),
                            "prob_before": round(float(probs_before[a_idx]), 4),
                            "entropy": round(float(dec.entropy), 4),
                            "reason": reason,
                            "novelty": safe_novelty,
                        },
                        ensure_ascii=False,
                        allow_nan=False,
                    )
                    + "\n"
                )
        except Exception:
            pass
        return reward

    def clear_pending(self) -> None:
        self._pending = None
        self._pending_frame_analysis = None

    def snapshot(self) -> Dict[str, object]:
        return {
            "active": True,
            "decisions": self.decisions,
            "learns": self.learns,
            "escape_successes": self.escape_successes,
            "novelty_discoveries": self.novelty_discoveries,
            "revisit_penalties": self.revisit_penalties,
            "last_novelty": self.last_novelty,
            "last_reward_reason": self.last_reward_reason,
            "last_action": self.last_action,
            "last_reward": self.last_reward,
            "last_motion_mag": self.last_motion_mag,
            "policy_changed": self.policy_changed,
            "policy_path": str(self.policy_path),
            "model_hash": self.model_hash,
        }
