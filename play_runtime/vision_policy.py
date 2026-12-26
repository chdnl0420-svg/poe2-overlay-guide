"""Screen-only behavior cloning. Produces a candidate, never installs it."""
import argparse
import hashlib
import io
from collections import Counter, deque
import json
import math
import os
from pathlib import Path
import re
import runpy
import secrets
import sqlite3
import stat
import sys
from tempfile import TemporaryDirectory
import time

import cv2
import numpy as np
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights

DIM = 576 * 6
ACTION = re.compile(r"move_(up|down|left|right)|mouse_(left|right|middle|x1|x2)|dodge|skill_[0-9]{1,2}")
_OUTCOME_MIN_EVAL_BATCHES = 2
_OUTCOME_MIN_POS = 10
_OUTCOME_MIN_NEG = 10
_OUTCOME_MIN_TOTAL = 20
_OUTCOME_MAX_WEIGHT = 0.6
_OUTCOME_WEIGHT_SCALE = 80.0
_QUARANTINE_FILE = "vision_quarantine.json"
_REGRESSION_POLICY_VERSION = "v2_composite"
_OPPORTUNITY_GROUPS = {
    "idle_attack": ("mouse_right",),
    "idle_evade": ("dodge",),
    "idle_move": ("move_up", "move_down", "move_left", "move_right"),
}
_ECONOMY_FILE = "vision_economy_weights.json"
_ECONOMY_POINTS_PER_EXALTED = 1000
_ECONOMY_MAX_ABS_POINTS = 100_000
_ECONOMY_MAX_ABS_TOTAL = 1_000_000
_ECONOMY_MAX_ENTRIES = 16384
_ECONOMY_MAX_FILE_BYTES = 4 * 1024 * 1024
_ECONOMY_WEIGHT_MAX = 32.0
_ECONOMY_WEIGHT_SCALE = 1.5
_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_NAV_DIRECTIONS = (
    "right",
    "down+right",
    "down",
    "down+left",
    "left",
    "up+left",
    "up",
    "up+right",
)
_NAV_DIR_KEYS = (
    ("move_right",),
    ("move_down", "move_right"),
    ("move_down",),
    ("move_down", "move_left"),
    ("move_left",),
    ("move_left", "move_up"),
    ("move_up",),
    ("move_right", "move_up"),
)
_NAV_REQUIRED_KEYS = frozenset(("move_up", "move_down", "move_left", "move_right"))
_NAV_COMBAT_KEYS = frozenset(("dodge", "mouse_right", "mouse_middle", "mouse_x1", "mouse_x2"))
_NAV_FRAME_H = 72
_NAV_FRAME_W = 128
_NAV_MAX_EVAL_BYTES = 4 * 1024 * 1024
_NAV_MAX_MODEL_BYTES = 32 * 1024 * 1024
_NAV_MIN_NONPROGRESS_STREAK = 4
_NAV_MIN_ALIVE_STREAK = 3
_NAV_MIN_DIR_STREAK = 3
_NAV_MIN_MOVE_PROB = 0.70
_NAV_MIN_DIR_PROB = 0.50
_NAV_MIN_DIR_SUPPORT = 0.70
_NAV_MAX_COMBAT_RISK_PROB = 0.35
_NAV_MIN_HUD_MAD = 0.12
_NAV_MIN_HUD_CHANGED_PX = 24
_NAV_MAX_SCENE_CUT_MAD = 45.0
_NAV_MIN_BRIGHTNESS = 12.0
_NAV_MIN_SPATIAL_STD = 10.0
_NAV_RETRY_COOLDOWN_FRAMES = 4
_NAV_MAX_ATTEMPTS_PER_SCENE = 2
_NAV_SCENE_CHANGE_DELTA = 6.0
_NAV_STEP_RESPONSE_DELTA = 2.0
_NAV_FROZEN_PLAYFIELD_STEP = 0.08
_NAV_RECENT_HASH_WINDOW = 8


def _folders(root, name):
    base = root.resolve() / name
    if base.resolve() != base:
        raise ValueError("Redirected sessions")
    if not base.exists():
        return []
    sessions = []
    for folder in base.iterdir():
        if name == "vision_feedback" and not folder.name.startswith(("api_", "local_")):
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
                        isinstance(k, str) for k in keys):
                    continue
                is_opportunity = len(keys) == 1 and keys[0] in _OPPORTUNITY_GROUPS
                if is_opportunity:
                    if not feedback or row.get("cursor") is not None:
                        continue
                    reward = row.get("reward")
                    if type(reward) not in (int, float) or not -1 <= reward < 0:
                        continue
                else:
                    if not all(ACTION.fullmatch(k) for k in keys):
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


class _CompactNavNet(nn.Module):
    def __init__(self, embed_dim=128, hidden_dim=128, dropout=0.15):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(8, 24, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((3, 5)),
            nn.Flatten(),
            nn.Linear(64 * 15, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True)
        self.dir_head = nn.Linear(embed_dim + hidden_dim, 8)
        self.move_head = nn.Linear(embed_dim + hidden_dim, 1)

    def forward(self, x, state=None, *, prev_frame=None):
        bsz, seq_len, channels, height, width = x.shape
        dx = torch.zeros_like(x)
        if seq_len > 1:
            dx[:, 1:] = x[:, 1:] - x[:, :-1]
        if prev_frame is not None:
            dx[:, 0] = x[:, 0] - prev_frame
        combined = torch.cat((x, dx), dim=2).reshape(bsz * seq_len, channels * 2, height, width)
        emb = self.backbone(combined).reshape(bsz, seq_len, -1)
        temporal, next_state = self.gru(emb, state)
        fused = torch.cat((emb, temporal), dim=-1)
        return self.dir_head(fused), self.move_head(fused).squeeze(-1), next_state


def _nav_encode_frame(frame_bgr):
    if frame_bgr.shape != (576, 960, 3) or frame_bgr.dtype != np.uint8:
        raise ValueError("Expected 960x576 BGR uint8")
    bgr = frame_bgr.copy()
    bgr[245:, :435] = 0
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb_small = cv2.resize(rgb, (_NAV_FRAME_W, _NAV_FRAME_H), interpolation=cv2.INTER_AREA)
    cyan = np.clip(
        bgr[:, :, 0].astype(np.int16) - bgr[:, :, 2].astype(np.int16),
        0,
        255,
    ).astype(np.uint8)
    cyan_mid = cv2.resize(cyan, (_NAV_FRAME_W * 4, _NAV_FRAME_H * 4), interpolation=cv2.INTER_LINEAR)
    cyan_pool = cyan_mid.reshape(_NAV_FRAME_H, 4, _NAV_FRAME_W, 4).max(axis=(1, 3))
    stacked = np.empty((4, _NAV_FRAME_H, _NAV_FRAME_W), dtype=np.uint8)
    stacked[:3] = np.transpose(rgb_small, (2, 0, 1))
    stacked[3] = cyan_pool
    return stacked


def _nav_frame_digest(frame_bgr):
    h = hashlib.blake2b(digest_size=16)
    h.update(np.ascontiguousarray(frame_bgr[:245, :]).tobytes())
    h.update(np.ascontiguousarray(frame_bgr[245:, 435:]).tobytes())
    return h.digest()


def _nav_scene_signature(frame_bgr):
    pf_top = cv2.resize(
        cv2.cvtColor(frame_bgr[80:245, :], cv2.COLOR_BGR2GRAY),
        (40, 14),
        interpolation=cv2.INTER_AREA,
    )
    pf_mid = cv2.resize(
        cv2.cvtColor(frame_bgr[245:450, 435:], cv2.COLOR_BGR2GRAY),
        (22, 16),
        interpolation=cv2.INTER_AREA,
    )
    return np.concatenate((pf_top.reshape(-1), pf_mid.reshape(-1))).astype(np.float32)


def _safe_trusted_dir(path):
    try:
        if not os.path.lexists(path) or _is_reparse_or_link(path):
            return None
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode):
            return None
        resolved = path.resolve(strict=True)
        if resolved != path:
            return None
        return resolved
    except OSError:
        return None


def _safe_trusted_file(path, max_bytes):
    try:
        if not os.path.lexists(path) or _is_reparse_or_link(path):
            return None
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or info.st_size <= 0 or info.st_size > max_bytes):
            return None
        resolved = path.resolve(strict=True)
        if resolved != path:
            return None
        return resolved
    except OSError:
        return None


def _default_nav_dir():
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if not local_app:
        return None
    try:
        cur = Path(local_app).resolve(strict=True)
        for part in ("Poe2GuideExperiments", "ui-navigation", "navigation"):
            cur = _safe_trusted_dir(cur / part)
            if cur is None:
                return None
        return cur
    except OSError:
        return None


def _valid_nav_evaluation(ev, model_path):
    if not isinstance(ev, dict) or ev.get("status") != "evaluated":
        return False
    arch = ev.get("architecture")
    if (not isinstance(arch, dict)
            or arch.get("name") != "CompactNavNet"
            or arch.get("frame_size") != [_NAV_FRAME_W, _NAV_FRAME_H]
            or arch.get("input_channels") != 4
            or arch.get("temporal_delta_channels") != 4):
        return False
    sha = ev.get("model_sha256")
    exam_id = ev.get("exam_id")
    if (not isinstance(sha, str) or not _SHA256_RE.fullmatch(sha)
            or not isinstance(exam_id, str) or not _SHA256_RE.fullmatch(exam_id)):
        return False
    recorded_path = ev.get("model_path")
    if not isinstance(recorded_path, str) or not recorded_path.strip():
        return False
    try:
        if Path(recorded_path).resolve(strict=True) != model_path:
            return False
    except OSError:
        return False
    splits = ev.get("splits")
    if (not isinstance(splits, dict)
            or splits.get("disjoint_by_complete_sessions") is not True
            or splits.get("disjoint_frame_hashes_verified") is not True):
        return False
    heldout = ev.get("heldout")
    baselines = ev.get("baselines")
    if not isinstance(heldout, dict) or not isinstance(baselines, dict):
        return False
    moving = heldout.get("all_moving")
    det = heldout.get("moving_detection")
    maj = baselines.get("majority_direction")
    if not (isinstance(moving, dict) and isinstance(det, dict) and isinstance(maj, dict)):
        return False
    n = moving.get("n")
    exact = moving.get("exact_accuracy")
    w45 = moving.get("within45_accuracy")
    prec = det.get("precision")
    rec = det.get("recall")
    maj_exact = maj.get("exact_accuracy")
    maj_w45 = maj.get("within45_accuracy")
    if type(n) is not int or n < 100:
        return False
    for val in (exact, w45, prec, rec, maj_exact, maj_w45):
        if type(val) not in (int, float) or not math.isfinite(float(val)):
            return False
    return (
        float(exact) >= 0.50
        and float(w45) >= 0.80
        and float(prec) >= 0.80
        and float(rec) >= 0.80
        and float(exact) > float(maj_exact)
        and float(w45) > float(maj_w45)
    )


def _load_nav_fallback(device, nav_dir=None):
    try:
        folder = _default_nav_dir() if nav_dir is None else _safe_trusted_dir(Path(nav_dir))
        if folder is None:
            return None, torch.device("cpu")
        eval_path = _safe_trusted_file(folder / "evaluation.json", _NAV_MAX_EVAL_BYTES)
        model_path = _safe_trusted_file(folder / "model.pt", _NAV_MAX_MODEL_BYTES)
        if eval_path is None or model_path is None:
            return None, torch.device("cpu")
        ev = json.loads(
            eval_path.read_bytes().decode("utf8"),
            object_pairs_hook=_unique_json_pairs,
            parse_constant=_reject_json_constant,
        )
        if not _valid_nav_evaluation(ev, model_path):
            return None, torch.device("cpu")
        raw = model_path.read_bytes()
        if not secrets.compare_digest(hashlib.sha256(raw).hexdigest(), ev["model_sha256"]):
            return None, torch.device("cpu")
        ckpt = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        if (not isinstance(ckpt, dict)
                or ckpt.get("architecture") != "CompactNavNet"
                or ckpt.get("version") != 1
                or ckpt.get("directions") != list(_NAV_DIRECTIONS)
                or ckpt.get("input_shape") != [4, _NAV_FRAME_H, _NAV_FRAME_W]
                or ckpt.get("exam_id") != ev["exam_id"]
                or not isinstance(ckpt.get("state_dict"), dict)):
            return None, torch.device("cpu")
        model = _CompactNavNet().eval().requires_grad_(False)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        nav_device = torch.device(device)
        try:
            model.to(nav_device)
        except torch.cuda.OutOfMemoryError:
            model.cpu()
            nav_device = torch.device("cpu")
        return model, nav_device
    except Exception:
        return None, torch.device("cpu")


class VisionPolicy:
    def __init__(self, checkpoint: Path, device: str, *, nav_dir: Path | None = None, nav_fallback: bool = True):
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
        self._combat_indices = tuple(
            i for i, k in enumerate(self.keys)
            if k in _NAV_COMBAT_KEYS or k.startswith("skill_")
        )
        if nav_fallback and _NAV_REQUIRED_KEYS.issubset(self.keys):
            self._nav, self._nav_device = _load_nav_fallback(self.device, nav_dir=nav_dir)
        else:
            self._nav, self._nav_device = None, torch.device("cpu")
        self.reset()

    def _nav_reset_scene(self):
        self._nav_scene_anchor = None
        self._nav_scene_attempts = 0
        self._nav_cooldown = 0
        self._nav_unresponsive = False
        self._nav_awaiting_response = False
        self._nav_post_attempt_seen = 0
        self._nav_post_attempt_moved = False
        self._nav_post_attempt_max_pf = 0.0

    def reset(self):
        self.state = None
        self.previous = None
        self._nav_state = None
        self._nav_prev = None
        self._nav_prev_bgr = None
        self._nav_prev_sig = None
        self._nav_recent_hashes = deque(maxlen=_NAV_RECENT_HASH_WINDOW)
        self._nav_nonprogress_streak = 0
        self._nav_alive_streak = 0
        self._nav_last_dir = None
        self._nav_dir_streak = 0
        self._nav_reset_scene()

    def _nav_fallback_step(self, frame_bgr, primary_keys, primary_probs, cursor):
        if (self._nav is None
                or not isinstance(frame_bgr, np.ndarray)
                or frame_bgr.shape != (576, 960, 3)
                or frame_bgr.dtype != np.uint8):
            return None
        masked = frame_bgr.copy()
        masked[245:, :435] = 0
        frame_hash = _nav_frame_digest(masked)
        is_fresh = frame_hash not in self._nav_recent_hashes
        self._nav_recent_hashes.append(frame_hash)

        encoded = _nav_encode_frame(masked)
        x_nav = torch.from_numpy(encoded).unsqueeze(0).unsqueeze(0).to(
            self._nav_device, dtype=torch.float32
        ) / 255.0
        try:
            dir_logits, move_logits, next_nav_state = self._nav(
                x_nav, self._nav_state, prev_frame=self._nav_prev
            )
        except torch.cuda.OutOfMemoryError:
            self._nav_device = torch.device("cpu")
            self._nav.cpu()
            x_nav = x_nav.cpu()
            nav_state = self._nav_state.cpu() if self._nav_state is not None else None
            nav_prev = self._nav_prev.cpu() if self._nav_prev is not None else None
            dir_logits, move_logits, next_nav_state = self._nav(
                x_nav, nav_state, prev_frame=nav_prev
            )
        if (not isinstance(dir_logits, torch.Tensor) or dir_logits.shape != (1, 1, 8)
                or not isinstance(move_logits, torch.Tensor) or move_logits.shape != (1, 1)
                or not bool(torch.isfinite(dir_logits).all())
                or not bool(torch.isfinite(move_logits).all())):
            return None
        if next_nav_state is not None and (not isinstance(next_nav_state, torch.Tensor)
                                           or not bool(torch.isfinite(next_nav_state).all())):
            return None
        self._nav_state = next_nav_state
        self._nav_prev = x_nav[:, -1]

        dir_probs = torch.softmax(dir_logits[0, 0], dim=-1)
        dir_idx = int(dir_probs.argmax().item())
        dir_prob = float(dir_probs[dir_idx].item())
        dir_support = float(
            (dir_probs[(dir_idx - 1) % 8] + dir_probs[dir_idx] + dir_probs[(dir_idx + 1) % 8]).item()
        )
        move_prob = float(torch.sigmoid(move_logits[0, 0]).item())

        curr_sig = _nav_scene_signature(masked)
        prev_bgr = self._nav_prev_bgr
        prev_sig = self._nav_prev_sig
        self._nav_prev_bgr = masked
        self._nav_prev_sig = curr_sig

        if prev_bgr is None or prev_sig is None:
            return None

        if not is_fresh:
            self._nav_alive_streak = 0
            self._nav_last_dir = None
            self._nav_dir_streak = 0
            if self._nav_awaiting_response:
                self._nav_unresponsive = True
                self._nav_awaiting_response = False
            return None

        rgb_small = encoded[:3].astype(np.float32)
        not_blank_flat = (
            float(rgb_small.mean()) >= _NAV_MIN_BRIGHTNESS
            and float(rgb_small.std()) >= _NAV_MIN_SPATIAL_STD
        )
        hud_br_diff = np.abs(masked[450:, 435:].astype(np.int16) - prev_bgr[450:, 435:].astype(np.int16))
        hud_top_diff = np.abs(masked[:80, :].astype(np.int16) - prev_bgr[:80, :].astype(np.int16))
        hud_br_alive = (
            float(hud_br_diff.mean()) >= _NAV_MIN_HUD_MAD
            and int((hud_br_diff.max(axis=2) >= 4).sum()) >= _NAV_MIN_HUD_CHANGED_PX
        )
        hud_top_alive = (
            float(hud_top_diff.mean()) >= _NAV_MIN_HUD_MAD
            and int((hud_top_diff.max(axis=2) >= 4).sum()) >= _NAV_MIN_HUD_CHANGED_PX
        )
        pf_step_delta = float(np.mean(np.abs(curr_sig - prev_sig)))

        if pf_step_delta > _NAV_MAX_SCENE_CUT_MAD:
            self._nav_alive_streak = 0
            self._nav_nonprogress_streak = 0
            self._nav_last_dir = None
            self._nav_dir_streak = 0
            self._nav_reset_scene()
            return None

        if self._nav_scene_anchor is not None:
            anchor_delta = float(np.mean(np.abs(curr_sig - self._nav_scene_anchor)))
            if anchor_delta >= _NAV_SCENE_CHANGE_DELTA:
                self._nav_reset_scene()

        if self._nav_awaiting_response:
            self._nav_post_attempt_seen += 1
            if pf_step_delta > self._nav_post_attempt_max_pf:
                self._nav_post_attempt_max_pf = pf_step_delta
            if pf_step_delta >= _NAV_STEP_RESPONSE_DELTA:
                self._nav_post_attempt_moved = True
            if self._nav_post_attempt_seen >= _NAV_RETRY_COOLDOWN_FRAMES:
                self._nav_awaiting_response = False
                if not self._nav_post_attempt_moved and (
                    self._nav_scene_attempts >= _NAV_MAX_ATTEMPTS_PER_SCENE
                    or self._nav_post_attempt_max_pf < _NAV_FROZEN_PLAYFIELD_STEP
                ):
                    self._nav_unresponsive = True

        if self._nav_cooldown > 0:
            self._nav_cooldown -= 1

        is_alive = not_blank_flat and (hud_br_alive or hud_top_alive)
        if is_alive:
            self._nav_alive_streak += 1
        else:
            self._nav_alive_streak = 0
            self._nav_last_dir = None
            self._nav_dir_streak = 0

        is_nonprogress = primary_keys == [] or primary_keys == ["mouse_left"]
        if not is_nonprogress:
            self._nav_nonprogress_streak = 0
            self._nav_last_dir = None
            self._nav_dir_streak = 0
            if any(k.startswith("move_") for k in primary_keys):
                self._nav_reset_scene()
            return None

        self._nav_nonprogress_streak += 1
        combat_risk = max((float(primary_probs[i]) for i in self._combat_indices), default=0.0)
        if combat_risk >= _NAV_MAX_COMBAT_RISK_PROB:
            self._nav_last_dir = None
            self._nav_dir_streak = 0
            return None

        if (is_alive
                and math.isfinite(move_prob) and move_prob >= _NAV_MIN_MOVE_PROB
                and math.isfinite(dir_prob) and dir_prob >= _NAV_MIN_DIR_PROB
                and math.isfinite(dir_support) and dir_support >= _NAV_MIN_DIR_SUPPORT):
            if dir_idx == self._nav_last_dir:
                self._nav_dir_streak += 1
            else:
                self._nav_last_dir = dir_idx
                self._nav_dir_streak = 1
        else:
            self._nav_last_dir = None
            self._nav_dir_streak = 0

        if (not is_alive
                or self._nav_unresponsive
                or self._nav_cooldown > 0
                or self._nav_scene_attempts >= _NAV_MAX_ATTEMPTS_PER_SCENE
                or self._nav_nonprogress_streak < _NAV_MIN_NONPROGRESS_STREAK
                or self._nav_alive_streak < _NAV_MIN_ALIVE_STREAK
                or self._nav_dir_streak < _NAV_MIN_DIR_STREAK):
            return None

        confidence = float(min(move_prob, dir_support))
        if not math.isfinite(confidence) or not .70 <= confidence <= 1.0:
            return None

        if self._nav_scene_anchor is None:
            self._nav_scene_anchor = curr_sig.copy()
        self._nav_scene_attempts += 1
        self._nav_cooldown = _NAV_RETRY_COOLDOWN_FRAMES
        self._nav_awaiting_response = True
        self._nav_post_attempt_seen = 0
        self._nav_post_attempt_moved = False
        self._nav_post_attempt_max_pf = 0.0
        return dict(keys=list(_NAV_DIR_KEYS[dir_idx]), cursor=cursor, confidence=confidence)

    def _encode_features(self, frame_bgr):
        try:
            return _features(self.net, [frame_bgr], self.device)
        except torch.cuda.OutOfMemoryError:
            self.device = torch.device("cpu")
            return _features(self.net.cpu(), [frame_bgr], self.device)

    @torch.inference_mode()
    def encode(self, frame_bgr):
        x = self._encode_features(frame_bgr)
        pooled = x.reshape(16, 36, 6).mean(dim=1).flatten()
        return torch.nn.functional.normalize(pooled - pooled.mean(), dim=0).tolist()

    @torch.inference_mode()
    def predict(self, frame_bgr):
        x = self._encode_features(frame_bgr)
        if self.motion:
            flow, self.previous = _motion(frame_bgr, self.previous)
            x = torch.cat((x, flow[None]), 1)
        if not isinstance(x, torch.Tensor) or not bool(torch.isfinite(x).all()):
            return dict(keys=[], cursor=[0.0, 0.0], confidence=0.0)
        y, next_state = self.head(x.unsqueeze(0), self.state)
        if (not isinstance(y, torch.Tensor) or y.ndim != 3
                or y.shape[0] < 1 or y.shape[1] < 1 or y.shape[2] != len(self.keys) + 2):
            return dict(keys=[], cursor=[0.0, 0.0], confidence=0.0)
        raw = y[0, 0]
        if not bool(torch.isfinite(raw).all()):
            return dict(keys=[], cursor=[0.0, 0.0], confidence=0.0)
        if next_state is not None and (not isinstance(next_state, torch.Tensor)
                                       or not bool(torch.isfinite(next_state).all())):
            return dict(keys=[], cursor=[0.0, 0.0], confidence=0.0)
        self.state = next_state
        probs = raw.sigmoid()
        if not bool(torch.isfinite(probs).all()):
            return dict(keys=[], cursor=[0.0, 0.0], confidence=0.0)
        cursor = [float(v) for v in probs[-2:].tolist()]
        if not all(math.isfinite(c) and 0.0 <= c <= 1.0 for c in cursor):
            return dict(keys=[], cursor=[0.0, 0.0], confidence=0.0)
        selected = _decode(self.keys, raw[:-2])
        key_probs = probs[:-2].tolist()
        emitted = [
            (k, float(prob))
            for k, chosen, prob in zip(self.keys, selected.tolist(), key_probs)
            if chosen and math.isfinite(prob) and float(prob) >= .70
        ]
        primary_keys = [k for k, _ in emitted]
        fallback = self._nav_fallback_step(frame_bgr, primary_keys, key_probs, cursor)
        if fallback is not None:
            return fallback
        if not emitted:
            return dict(keys=[], cursor=cursor, confidence=0.0)
        confidence = min(prob for _, prob in emitted)
        if not math.isfinite(confidence) or not .70 <= confidence <= 1.0:
            return dict(keys=[], cursor=[0.0, 0.0], confidence=0.0)
        return dict(keys=primary_keys, cursor=cursor, confidence=confidence)


class _Labels(list):
    def __init__(self):
        super().__init__()
        self.timestamps = []
        self.weights = []
        self.economy = []
        self.digests = []
        self.batch = None


class _AuxiliaryBatch(tuple):
    def __new__(cls, x, chosen, rewards, opportunity):
        obj = super().__new__(cls, (x, chosen, rewards))
        obj.opportunity = opportunity
        return obj


def _unique_json_pairs(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("Duplicate key")
        result[k] = v
    return result


def _reject_json_constant(token):
    raise ValueError("Invalid JSON constant")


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


def _economy_weights(root):
    path = root.resolve() / _ECONOMY_FILE
    try:
        if not os.path.lexists(path) or _is_reparse_or_link(path):
            return {}
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or info.st_size <= 0 or info.st_size > _ECONOMY_MAX_FILE_BYTES
                or path.resolve(strict=True) != path):
            return {}
        saved = json.loads(
            path.read_bytes().decode("utf8"),
            object_pairs_hook=_unique_json_pairs,
            parse_constant=_reject_json_constant,
        )
        if (not isinstance(saved, dict)
                or set(saved) != {"version", "points_per_exalted", "points_by_digest", "total_points"}):
            return {}
        if (type(saved["version"]) is not int or saved["version"] != 1
                or type(saved["points_per_exalted"]) is not int
                or saved["points_per_exalted"] != _ECONOMY_POINTS_PER_EXALTED):
            return {}
        raw_points = saved["points_by_digest"]
        total_points = saved["total_points"]
        if (not isinstance(raw_points, dict) or len(raw_points) > _ECONOMY_MAX_ENTRIES
                or type(total_points) is not int or abs(total_points) > _ECONOMY_MAX_ABS_TOTAL):
            return {}
        parsed = {}
        running = 0
        for digest, value in raw_points.items():
            if (not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest)
                    or type(value) is not int or value == 0
                    or value % _ECONOMY_POINTS_PER_EXALTED != 0
                    or abs(value) > _ECONOMY_MAX_ABS_POINTS):
                return {}
            parsed[digest] = value
            running += value
        if running != total_points:
            return {}
        return parsed
    except (OSError, ValueError, TypeError, RuntimeError, UnicodeDecodeError):
        return {}


def _economy_weight(points):
    if isinstance(points, torch.Tensor):
        exalted = points.abs().to(torch.float32) / float(_ECONOMY_POINTS_PER_EXALTED)
        return torch.where(
            points.ne(0),
            _ECONOMY_WEIGHT_MAX * exalted / (exalted + _ECONOMY_WEIGHT_SCALE),
            torch.zeros_like(exalted),
        )
    if not points:
        return 0.0
    exalted = abs(float(points)) / float(_ECONOMY_POINTS_PER_EXALTED)
    return _ECONOMY_WEIGHT_MAX * exalted / (exalted + _ECONOMY_WEIGHT_SCALE)


_FEATURE_CACHE_DIRNAME = "feature_cache"
_FEATURE_CACHE_DB = "vision_features.sqlite3"
_FEATURE_CACHE_PREPROC_REV = "v1:960x576:mask245x435:256x160_area:rgb_imagenet:f32"
_FEATURE_CACHE_MAX_ENTRIES = 16384
_FEATURE_CACHE_MAX_BYTES = 256 * 1024 * 1024
_FEATURE_CACHE_FLUSH_BATCH = 64
_RAW_FEATURES = _features


def _is_reparse_or_link(path):
    try:
        info = path.lstat()
    except OSError:
        return True
    return bool(stat.S_ISLNK(info.st_mode) or (getattr(info, "st_file_attributes", 0) & 1024))


def _is_standard_features(fn):
    if fn is _RAW_FEATURES:
        return True
    closure = getattr(fn, "__closure__", None)
    if getattr(fn, "__name__", None) == "bounded" and closure:
        return any(cell.cell_contents is _RAW_FEATURES for cell in closure)
    return False


def _default_feature_cache_dir(folders):
    if not folders:
        return None
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if not local_app:
        return None
    try:
        local_root = Path(local_app).resolve(strict=True)
        base = local_root / "Poe2Guide"
        training = base / "training"
        if not training.is_dir() or _is_reparse_or_link(base) or _is_reparse_or_link(training):
            return None
        if base.resolve(strict=True) != base or training.resolve(strict=True) != training:
            return None
        for folder in folders:
            resolved = Path(folder).resolve(strict=True)
            resolved.relative_to(training)
        policy_dir = base / "vision-policy"
        if policy_dir.exists() and (not policy_dir.is_dir() or _is_reparse_or_link(policy_dir)
                                    or policy_dir.resolve(strict=True) != policy_dir):
            return None
        cache_path = policy_dir / _FEATURE_CACHE_DIRNAME
        if cache_path.exists() and (not cache_path.is_dir() or _is_reparse_or_link(cache_path)
                                    or cache_path.resolve(strict=True) != cache_path):
            return None
        return cache_path
    except (OSError, ValueError, RuntimeError):
        return None


def _device_compute_mode(device):
    if device is None:
        return None
    try:
        dev = torch.device(device)
    except (TypeError, ValueError, RuntimeError):
        return None
    return "cuda_fp16" if dev.type == "cuda" else "cpu_fp32"


def _tensor_fingerprint_bytes(tensor):
    arr = tensor.detach().cpu().contiguous()
    if arr.dtype == torch.bfloat16:
        return arr.view(torch.uint16).numpy().tobytes()
    return arr.numpy().tobytes()


def _encoder_cache_key(net, device, *, require_frozen=True, preproc_rev=None):
    if net is None or not isinstance(net, nn.Module) or net.training:
        return None
    mode = _device_compute_mode(device)
    if mode is None:
        return None
    if require_frozen and any(p.requires_grad for p in net.parameters()):
        return None
    state = net.state_dict()
    if not state:
        return None
    rev = _FEATURE_CACHE_PREPROC_REV if preproc_rev is None else preproc_rev
    arch = json.dumps([[name, type(module).__qualname__] for name, module in net.named_modules()],
                      separators=(",", ":")).encode("utf8")
    digest = hashlib.sha256()
    for part in (rev.encode("utf8"), mode.encode("utf8"), arch):
        digest.update(len(part).to_bytes(8, "little"))
        digest.update(part)
    for key in sorted(state):
        tensor = state[key]
        header = f"{key}|{tensor.dtype}|{tuple(tensor.shape)}".encode("utf8")
        raw = _tensor_fingerprint_bytes(tensor)
        digest.update(len(header).to_bytes(8, "little"))
        digest.update(header)
        digest.update(len(raw).to_bytes(8, "little"))
        digest.update(raw)
    return digest.hexdigest()


def _entry_checksum(namespace_key, frame_digest, dim, payload):
    h = hashlib.sha256()
    h.update(namespace_key.encode("ascii"))
    h.update(b"\0")
    h.update(frame_digest.encode("ascii"))
    h.update(b"\0")
    h.update(int(dim).to_bytes(8, "little"))
    h.update(payload)
    return h.digest()[:16]


def _encode_feature_vector(vec):
    if not isinstance(vec, torch.Tensor) or vec.ndim != 1 or vec.numel() <= 0:
        return None
    detached = vec.detach().cpu().to(torch.float32)
    if not bool(torch.isfinite(detached).all()):
        return None
    arr = np.ascontiguousarray(detached.numpy(), dtype="<f4")
    return int(arr.size), arr.tobytes()


def _decode_feature_vector(namespace_key, frame_digest, dim, checksum, payload, expected_dim=None):
    if type(dim) is not int or dim <= 0:
        return None
    if expected_dim is not None and dim != expected_dim:
        return None
    try:
        raw = bytes(payload)
        saved_checksum = bytes(checksum)
    except (TypeError, ValueError):
        return None
    if len(raw) != dim * 4 or saved_checksum != _entry_checksum(namespace_key, frame_digest, dim, raw):
        return None
    arr = np.frombuffer(raw, dtype="<f4").copy()
    if not bool(np.isfinite(arr).all()):
        return None
    return torch.from_numpy(arr)


def _is_corrupt_db_error(exc):
    if not isinstance(exc, sqlite3.DatabaseError):
        return False
    msg = str(exc).lower()
    if "locked" in msg or "busy" in msg or "readonly" in msg:
        return False
    return (not isinstance(exc, sqlite3.OperationalError)
            or any(tok in msg for tok in ("not a database", "malformed", "corrupt", "file is encrypted")))


class _FeatureCache:
    def __init__(self, cache_dir, *, max_entries=_FEATURE_CACHE_MAX_ENTRIES,
                 max_bytes=_FEATURE_CACHE_MAX_BYTES, expected_dim=None):
        self._cache_dir = Path(cache_dir)
        self._db_path = self._cache_dir / _FEATURE_CACHE_DB
        self._max_entries = max(1, int(max_entries))
        self._max_bytes = max(4, int(max_bytes))
        self._expected_dim = expected_dim
        self._conn = None
        self._disabled = False
        self._pending_puts = {}
        self._pending_touches = {}
        self._clock = 0

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def _next_tick(self):
        now = time.time_ns()
        self._clock = now if now > self._clock else self._clock + 1
        return self._clock

    def _close_conn(self):
        if self._conn is not None:
            try:
                self._conn.close()
            except sqlite3.Error:
                pass
            self._conn = None

    def _remove_corrupt_db(self):
        self._close_conn()
        for suffix in ("", "-journal", "-wal", "-shm"):
            target = Path(str(self._db_path) + suffix)
            try:
                if target.exists() and not _is_reparse_or_link(target) and target.is_file():
                    target.unlink()
            except OSError:
                pass

    def _connect_fresh(self):
        conn = sqlite3.connect(str(self._db_path), timeout=5.0, isolation_level=None)
        try:
            conn.execute("PRAGMA busy_timeout = 5000")
            conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
            conn.execute("PRAGMA journal_mode = DELETE")
            conn.execute("PRAGMA synchronous = NORMAL")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS entries ("
                "ns TEXT NOT NULL, "
                "digest TEXT NOT NULL, "
                "dim INTEGER NOT NULL, "
                "checksum BLOB NOT NULL, "
                "vec BLOB NOT NULL, "
                "last_used INTEGER NOT NULL, "
                "PRIMARY KEY (ns, digest))"
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_entries_lru ON entries (last_used ASC)")
            row = conn.execute("SELECT COALESCE(MAX(last_used), 0) FROM entries").fetchone()
            max_used = int(row[0]) if row and row[0] is not None else 0
            if max_used > self._clock:
                self._clock = max_used
            return conn
        except BaseException:
            try:
                conn.close()
            except sqlite3.Error:
                pass
            raise

    def _ensure_open(self):
        if self._disabled:
            return None
        if self._conn is not None:
            return self._conn
        try:
            if self._cache_dir.exists():
                if not self._cache_dir.is_dir() or _is_reparse_or_link(self._cache_dir):
                    self._disabled = True
                    return None
            else:
                self._cache_dir.mkdir(parents=True, exist_ok=True)
            resolved_dir = self._cache_dir.resolve(strict=True)
            self._cache_dir = resolved_dir
            self._db_path = resolved_dir / _FEATURE_CACHE_DB
            if self._db_path.exists():
                info = self._db_path.lstat()
                if (not stat.S_ISREG(info.st_mode) or _is_reparse_or_link(self._db_path)
                        or info.st_nlink != 1 or self._db_path.resolve(strict=True) != self._db_path):
                    self._disabled = True
                    return None
        except OSError:
            self._disabled = True
            return None
        for attempt in range(2):
            try:
                self._conn = self._connect_fresh()
                return self._conn
            except sqlite3.DatabaseError as exc:
                if attempt == 0 and _is_corrupt_db_error(exc):
                    self._remove_corrupt_db()
                    continue
                self._disabled = True
                return None
            except (sqlite3.Error, OSError):
                self._disabled = True
                return None
        return None

    def get_many(self, namespace_key, digests):
        hits = {}
        missing = []
        seen_missing = set()
        for digest in digests:
            pending = self._pending_puts.get((namespace_key, digest))
            if pending is not None:
                dim, checksum, payload = pending
                vec = _decode_feature_vector(namespace_key, digest, dim, checksum, payload, self._expected_dim)
                if vec is not None:
                    hits[digest] = vec
                    continue
            if digest not in hits and digest not in seen_missing:
                seen_missing.add(digest)
                missing.append(digest)
        if not missing:
            return hits
        conn = self._ensure_open()
        if conn is None:
            return hits
        corrupt = []
        try:
            for start in range(0, len(missing), 400):
                batch = missing[start:start + 400]
                placeholders = ",".join("?" for _ in batch)
                rows = conn.execute(
                    f"SELECT digest, dim, checksum, vec FROM entries WHERE ns = ? AND digest IN ({placeholders})",
                    [namespace_key, *batch],
                ).fetchall()
                for digest, dim, checksum, payload in rows:
                    vec = _decode_feature_vector(
                        namespace_key, digest, dim, checksum, payload, self._expected_dim
                    )
                    if vec is None:
                        corrupt.append((namespace_key, digest))
                    else:
                        hits[digest] = vec
                        self._pending_touches.setdefault(namespace_key, set()).add(digest)
            if corrupt:
                try:
                    conn.execute("BEGIN IMMEDIATE")
                    conn.executemany("DELETE FROM entries WHERE ns = ? AND digest = ?", corrupt)
                    conn.execute("COMMIT")
                except sqlite3.Error:
                    try:
                        conn.execute("ROLLBACK")
                    except sqlite3.Error:
                        pass
        except sqlite3.DatabaseError as exc:
            if _is_corrupt_db_error(exc):
                self._remove_corrupt_db()
            return hits
        except sqlite3.Error:
            return hits
        return hits

    def put_many(self, namespace_key, items):
        if self._disabled:
            return
        for digest, vec in items:
            encoded = _encode_feature_vector(vec)
            if encoded is None:
                continue
            dim, payload = encoded
            if self._expected_dim is not None and dim != self._expected_dim:
                continue
            if len(payload) > self._max_bytes:
                continue
            checksum = _entry_checksum(namespace_key, digest, dim, payload)
            self._pending_puts[(namespace_key, digest)] = (dim, checksum, payload)
        if len(self._pending_puts) >= _FEATURE_CACHE_FLUSH_BATCH:
            self.flush()

    def _evict_locked(self, conn):
        row = conn.execute("SELECT COUNT(*), COALESCE(SUM(LENGTH(vec)), 0) FROM entries").fetchone()
        count, total_bytes = int(row[0]), int(row[1])
        deleted = 0
        while count > self._max_entries or total_bytes > self._max_bytes:
            candidates = conn.execute(
                "SELECT rowid, LENGTH(vec) FROM entries ORDER BY last_used ASC, rowid ASC LIMIT 256"
            ).fetchall()
            if not candidates:
                break
            to_delete = []
            for rowid, size in candidates:
                to_delete.append((rowid,))
                count -= 1
                total_bytes -= int(size)
                if count <= self._max_entries and total_bytes <= self._max_bytes:
                    break
            conn.executemany("DELETE FROM entries WHERE rowid = ?", to_delete)
            deleted += len(to_delete)
        return deleted

    def flush(self):
        if not self._pending_puts and not self._pending_touches:
            return
        conn = self._ensure_open()
        if conn is None:
            self._pending_puts.clear()
            self._pending_touches.clear()
            return
        evicted = 0
        try:
            conn.execute("BEGIN IMMEDIATE")
            for ns, touched in self._pending_touches.items():
                if not touched:
                    continue
                tick = self._next_tick()
                digests = list(touched)
                for start in range(0, len(digests), 400):
                    batch = digests[start:start + 400]
                    placeholders = ",".join("?" for _ in batch)
                    conn.execute(
                        f"UPDATE entries SET last_used = ? WHERE ns = ? AND digest IN ({placeholders})",
                        [tick, ns, *batch],
                    )
            if self._pending_puts:
                rows = []
                for (ns, digest), (dim, checksum, payload) in self._pending_puts.items():
                    rows.append((ns, digest, dim, checksum, payload, self._next_tick()))
                conn.executemany(
                    "INSERT OR REPLACE INTO entries (ns, digest, dim, checksum, vec, last_used) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    rows,
                )
                evicted = self._evict_locked(conn)
            conn.execute("COMMIT")
            if evicted:
                try:
                    conn.execute("PRAGMA incremental_vacuum(64)")
                except sqlite3.Error:
                    pass
        except sqlite3.DatabaseError as exc:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            if _is_corrupt_db_error(exc):
                self._remove_corrupt_db()
        except sqlite3.Error:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
        finally:
            self._pending_puts.clear()
            self._pending_touches.clear()

    def close(self):
        try:
            self.flush()
        finally:
            self._close_conn()


def _resolve_feature_cache(folders, net, device, cache_dir):
    if cache_dir is False:
        return None, None, False, True
    if isinstance(cache_dir, _FeatureCache):
        ns = _encoder_cache_key(net, device, require_frozen=False)
        return (cache_dir, ns, False, False) if ns is not None else (None, None, False, False)
    if cache_dir is not None:
        ns = _encoder_cache_key(net, device, require_frozen=False)
        if ns is None:
            return None, None, False, False
        return _FeatureCache(Path(cache_dir)), ns, True, False
    if not _is_standard_features(_features):
        return None, None, False, True
    auto_dir = _default_feature_cache_dir(folders)
    if auto_dir is None:
        return None, None, False, True
    ns = _encoder_cache_key(net, device, require_frozen=True)
    if ns is None:
        return None, None, False, True
    return _FeatureCache(auto_dir), ns, True, True


def _extract_chunk_features(net, frames, frame_digests, device, store, namespace_key, require_frozen):
    if store is None or namespace_key is None:
        try:
            return _features(net, frames, device), net, device, namespace_key
        except torch.cuda.OutOfMemoryError:
            device = torch.device("cpu")
            net = net.cpu()
            return _features(net, frames, device), net, device, None
    cached = store.get_many(namespace_key, frame_digests)
    miss_digests = []
    miss_frames = []
    miss_seen = set()
    for frame, digest in zip(frames, frame_digests):
        if digest not in cached and digest not in miss_seen:
            miss_seen.add(digest)
            miss_digests.append(digest)
            miss_frames.append(frame)
    if miss_frames:
        try:
            computed = _features(net, miss_frames, device)
        except torch.cuda.OutOfMemoryError:
            device = torch.device("cpu")
            net = net.cpu()
            namespace_key = _encoder_cache_key(net, device, require_frozen=require_frozen)
            computed = _features(net, frames, device)
            if namespace_key is not None and computed.ndim == 2 and computed.shape[0] == len(frames):
                store.put_many(namespace_key, list(zip(frame_digests, computed)))
            return computed, net, device, namespace_key
        if computed.ndim != 2 or computed.shape[0] != len(miss_frames):
            return _features(net, frames, device), net, device, namespace_key
        feat_dim = int(computed.shape[1])
        if any(vec.numel() != feat_dim for vec in cached.values()):
            full = _features(net, frames, device)
            if full.ndim == 2 and full.shape[0] == len(frames):
                store.put_many(namespace_key, list(zip(frame_digests, full)))
            return full, net, device, namespace_key
        store.put_many(namespace_key, list(zip(miss_digests, computed)))
        for digest, vec in zip(miss_digests, computed):
            cached[digest] = vec
    dims = {vec.numel() for vec in cached.values()}
    if len(dims) != 1:
        full = _features(net, frames, device)
        if full.ndim == 2 and full.shape[0] == len(frames):
            store.put_many(namespace_key, list(zip(frame_digests, full)))
        return full, net, device, namespace_key
    return torch.stack([cached[digest] for digest in frame_digests], dim=0), net, device, namespace_key


def _extract(folders, net, device, feedback=False, excluded=(), on_frames=None, *,
             weights=None, seen=None, deduplicate=False, cache_dir=None,
             economy_weights=None, economy_scored=None, economy_stats=None):
    if feedback:
        weights = None
        economy_weights = None
    sequences = []
    for folder in folders:
        group = []
        last = object()
        for t, path, keys, xy, segment in _rows(folder, feedback):
            if group and segment != last:
                sequences.append((folder.name, group))
                group = []
            last = segment
            group.append((t, path, keys, xy))
        if group:
            sequences.append((folder.name, group))
    total = sum(len(group) for _, group in sequences)
    processed = 0
    if total and on_frames is not None:
        on_frames(0, total)
    store, namespace_key, owns_store, require_frozen = (
        _resolve_feature_cache(folders, net, device, cache_dir)
        if total else (None, None, False, True)
    )
    result = []
    used = set()
    scored_econ = economy_scored if economy_scored is not None else set()
    need_digest = bool(excluded or weights or economy_weights or seen is not None or deduplicate or store is not None)
    try:
        for batch_name, seq in sequences:
            previous = None
            flows = []
            chunks, labels, cursors = [], _Labels(), []
            labels.batch = batch_name
            for start in range(0, len(seq), 8):
                frames = []
                frame_digests = []
                for t, path, keys, xy in seq[start:start+8]:
                    try:
                        raw = np.fromfile(path, np.uint8)
                        digest = hashlib.sha256(raw).hexdigest() if need_digest else None
                        if (excluded and digest in excluded) or (deduplicate and digest in used):
                            continue
                        frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
                    except (OSError, cv2.error):
                        continue
                    if frame is not None and frame.shape == (576, 960, 3):
                        if deduplicate:
                            used.add(digest)
                        if seen is not None:
                            seen.add(digest)
                        frames.append(frame)
                        frame_digests.append(digest)
                        flow, previous = _motion(frame, previous)
                        flows.append(flow)
                        labels.append(keys)
                        labels.timestamps.append(t)
                        if digest is not None:
                            labels.digests.append(digest)
                        if weights:
                            labels.weights.append(weights.get(digest, 1.))
                        if economy_weights:
                            pts = economy_weights.get(digest, 0)
                            if pts != 0:
                                if not keys:
                                    pts = 0
                                elif digest in scored_econ:
                                    pts = 0
                                    if economy_stats is not None:
                                        economy_stats["duplicate_skipped"] += 1
                                else:
                                    scored_econ.add(digest)
                                    if economy_stats is not None:
                                        economy_stats["applied"][digest] = pts
                            labels.economy.append(pts)
                        cursors.append(xy)
                if frames:
                    chunk, net, device, namespace_key = _extract_chunk_features(
                        net, frames, frame_digests, device, store, namespace_key, require_frozen
                    )
                    chunks.append(chunk)
                processed += min(8, len(seq) - start)
                if on_frames is not None:
                    on_frames(processed, total)
            if chunks:
                features = torch.cat((torch.cat(chunks), torch.stack(flows)), 1)
                result.append((features, labels, torch.tensor(cursors, dtype=torch.float32)))
    finally:
        if store is not None:
            if owns_store:
                store.close()
            else:
                store.flush()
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


def _chunks(data, keys, *, weighted=False, economy=False):
    size = 32
    batches = []
    seen_econ = set()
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
        if economy:
            econ_vals = getattr(labels, "economy", None)
            digests = getattr(labels, "digests", None)
            econ = torch.zeros(n, dtype=torch.float32)
            if econ_vals:
                for i in range(min(n, len(econ_vals))):
                    val = float(econ_vals[i])
                    if val == 0.0 or not math.isfinite(val) or not labels[i]:
                        continue
                    digest = digests[i] if digests and i < len(digests) else None
                    if digest is not None:
                        if digest in seen_econ:
                            continue
                        seen_econ.add(digest)
                    econ[i] = val
            batch += (blocks(econ.reshape(n, 1)).squeeze(-1),)
        batches.append(batch)
    return tuple(torch.cat(column) for column in zip(*batches))


_NEW_KEY_INIT_BIAS = -3.5


def _expand(old, previous, keys):
    model = _MotionHead(keys) if isinstance(old, _MotionHead) else _Head(len(keys))
    state = model.state_dict()
    indices = [keys.index(k) for k in previous] + [len(keys), len(keys) + 1]
    new_indices = [i for i, k in enumerate(keys) if k not in previous]
    for name, tensor in old.state_dict().items():
        if name in ("out.weight", "out.bias", "skip.weight"):
            state[name][indices] = tensor
            if new_indices:
                if name in ("out.weight", "skip.weight"):
                    state[name][new_indices] = 0.0
                elif name == "out.bias":
                    state[name][new_indices] = _NEW_KEY_INIT_BIAS
        elif name != "movement":
            state[name] = tensor
    model.load_state_dict(state)
    return model


def _feedback_row_targets(row, reward, known):
    if not row or not math.isfinite(reward) or reward == 0.0:
        return None, False
    if len(row) == 1 and row[0] in _OPPORTUNITY_GROUPS:
        if reward >= 0.0:
            return None, False
        group = [k for k in _OPPORTUNITY_GROUPS[row[0]] if k in known]
        return (group, True) if group else (None, False)
    if not known.issuperset(row):
        return None, False
    return list(row), False


def _opportunity_loss(logits, mask):
    m = mask.bool()
    has = m.any(-1)
    safe_m = torch.where(has.unsqueeze(-1), m, torch.ones_like(m))
    s = (nn.functional.softplus(logits) * safe_m.to(logits.dtype)).sum(-1)
    s_hi = s.clamp_min(1e-4)
    neg_log_hi = torch.where(
        s_hi > 0.6931471805599453,
        -torch.log1p(-torch.exp(-s_hi)),
        -torch.log((-torch.expm1(-s_hi)).clamp_min(1e-12)),
    )
    shifted = torch.where(safe_m, logits, torch.full_like(logits, float("-inf")))
    lse = torch.logsumexp(shifted, dim=-1)
    loss = torch.where(s >= 1e-4, neg_log_hi, -lse)
    return torch.where(has, loss, torch.zeros_like(loss))


def _reward_loss(logits, chosen, rewards, opportunity=None):
    penalty = nn.functional.softplus(-logits * rewards.sign().unsqueeze(-1))
    reg_frame = (penalty * chosen).sum(-1) / chosen.sum(-1).clamp_min(1)
    if opportunity is None:
        return (reg_frame * rewards.abs()).sum() / rewards.ne(0).sum().clamp_min(1)
    opp_flag = opportunity.bool()
    opp = opp_flag & rewards.lt(0) & chosen.gt(0).any(-1)
    reg = rewards.ne(0) & ~opp_flag
    opp_frame = _opportunity_loss(logits, chosen > 0)
    active = reg | opp
    per_frame = torch.where(
        opp,
        opp_frame,
        torch.where(reg, reg_frame, torch.zeros_like(reg_frame)),
    )
    return (per_frame * rewards.abs() * active).sum() / active.sum().clamp_min(1)


def _auxiliary(data, keys):
    sequences = []
    known = set(keys)
    for features, labels, values in data:
        values = values.clone()
        mapped = _Labels()
        for i, row in enumerate(labels):
            reward = float(values[i, 0].item())
            target, is_opp = _feedback_row_targets(row, reward, known)
            if target is None:
                values[i, 0] = 0.0
                values[i, 1] = 0.0
                mapped.append([])
            else:
                values[i, 1] = 1.0 if is_opp else 0.0
                mapped.append(target)
        sequences.append((features, mapped, values))
    if not sequences:
        return None
    x, chosen, values, valid = _chunks(sequences, keys)
    rewards = values[..., 0] * valid
    opp = (values[..., 1] > 0.5) & valid & rewards.lt(0)
    keep = rewards.ne(0).any(1)
    if not keep.any():
        return None
    return _AuxiliaryBatch(x[keep], chosen[keep], rewards[keep], opp[keep])


def _forward(model, features, state=None):
    if isinstance(model, _Head):
        features = features[..., :DIM]
    return model(features, state)


def _session_stats(folder, excluded):
    try:
        rows = _rows(folder)
    except OSError:
        return None
    frames = active = attack = dodge = mouse = 0
    for _, path, keys, xy, _ in rows:
        if excluded:
            try:
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
            except OSError:
                continue
            if digest in excluded:
                continue
        frames += 1
        if keys:
            active += 1
        if "mouse_right" in keys:
            attack += 1
        if "dodge" in keys:
            dodge += 1
        if any(k.startswith("mouse_") for k in keys) and all(math.isfinite(v) for v in xy):
            mouse += 1
    return dict(frames=frames, active=active, attack=attack, dodge=dodge, mouse=mouse)


def _select_tuning_sessions(training, prior=None, excluded=()):
    training = list(training)
    if len(training) < 2:
        return training, []
    raw_stats = [_session_stats(folder, excluded) for folder in training]
    if all(s is None for s in raw_stats):
        stats = [dict(frames=1, active=1, attack=0, dodge=0, mouse=0) for _ in training]
    else:
        stats = [s if s is not None else dict(frames=0, active=0, attack=0, dodge=0, mouse=0)
                 for s in raw_stats]
    valid_indices = [i for i, s in enumerate(stats) if s["frames"] > 0]
    if len(valid_indices) < 2:
        return training, []
    if sum(stats[i]["active"] > 0 for i in valid_indices) < 2:
        return training, []
    totals = {
        k: sum(stats[i][k] for i in valid_indices)
        for k in ("frames", "active", "attack", "dodge", "mouse")
    }
    seen = {name.casefold() for name in (prior or {}).get("train_sessions", ())}
    two_comparable = (
        len(valid_indices) == 2
        and min(stats[i]["frames"] for i in valid_indices) * 2
        >= max(stats[i]["frames"] for i in valid_indices)
    )
    max_tune_frames = totals["frames"] // 2 if two_comparable else totals["frames"] // 3
    max_tune_active = totals["active"] // 2
    if max_tune_frames < 1 or max_tune_active < 1:
        return training, []
    tiny_two_resumed = two_comparable and bool(seen) and totals["frames"] <= 32
    max_tune_sig = {}
    for k in ("attack", "dodge", "mouse"):
        if totals[k] == 0:
            max_tune_sig[k] = 0
        elif tiny_two_resumed:
            max_tune_sig[k] = totals[k]
        elif totals[k] == 5:
            max_tune_sig[k] = 3
        else:
            max_tune_sig[k] = totals[k] // 2
    target_frames = min(float(max_tune_frames), max(totals["frames"] * 0.20, 12.0))
    sig_limit = target_frames / totals["frames"] + 0.05
    max_session_frames = None
    if len(valid_indices) >= 6:
        candidate_cap = max(1, int(target_frames * 0.35))
        if sum(1 for i in valid_indices if stats[i]["active"] > 0 and stats[i]["frames"] <= candidate_cap) >= 2:
            max_session_frames = candidate_cap
    chosen = set()
    covered = set()
    cur = dict(frames=0, active=0, attack=0, dodge=0, mouse=0)

    def feasible(i):
        s = stats[i]
        if s["active"] <= 0:
            return False
        if max_session_frames is not None and s["frames"] > max_session_frames:
            return False
        if len(valid_indices) - len(chosen) - 1 < 1:
            return False
        if cur["frames"] + s["frames"] > max_tune_frames:
            return False
        if cur["active"] + s["active"] > max_tune_active:
            return False
        for k in ("attack", "dodge", "mouse"):
            if totals[k] > 0 and cur[k] + s[k] > max_tune_sig[k]:
                return False
        return True

    while True:
        remaining = [i for i in valid_indices if i not in chosen and feasible(i)]
        if not remaining:
            break
        if chosen:
            cur_err = abs(cur["frames"] - target_frames)
            remaining = [
                i for i in remaining
                if any(stats[i][k] > 0 and k not in covered for k in ("attack", "dodge", "mouse"))
                or abs(cur["frames"] + stats[i]["frames"] - target_frames) < cur_err
            ]
            if not remaining:
                break

        def rank(i):
            s = stats[i]
            sigs = {k for k in ("attack", "dodge", "mouse") if s[k] > 0}
            new_sigs = len(sigs - covered)
            unseen = training[i].name.casefold() not in seen
            nxt_f = cur["frames"] + s["frames"]
            frame_over = max(0.0, nxt_f - target_frames) / totals["frames"]
            sig_over = sum(
                max(0.0, (cur[k] + s[k]) / totals[k] - sig_limit)
                for k in ("active", "attack", "dodge", "mouse")
                if totals[k] > 0
            )
            frame_dist = abs(nxt_f - target_frames) / totals["frames"]
            added_rare = sum(
                s[k] / totals[k]
                for k in ("attack", "dodge", "mouse")
                if totals[k] > 0 and k in covered
            )
            return (
                bool(new_sigs) if chosen else bool(sigs),
                unseen,
                frame_over == 0.0,
                new_sigs,
                sig_over == 0.0,
                -round(frame_over, 6),
                -round(frame_dist, 6),
                -round(sig_over, 6),
                -round(added_rare, 6),
                s["dodge"] > 0 and "dodge" not in covered,
                s["attack"] > 0 and "attack" not in covered,
                s["mouse"] > 0 and "mouse" not in covered,
                training[i].name.casefold(),
                i,
            )

        pick = max(remaining, key=rank)
        chosen.add(pick)
        for k in cur:
            cur[k] += stats[pick][k]
        covered.update(k for k in ("attack", "dodge", "mouse") if stats[pick][k] > 0)

    if not chosen:
        return training, []
    fit = [p for i, p in enumerate(training) if i not in chosen]
    tuning = [p for i, p in enumerate(training) if i in chosen]
    return fit, tuning


def _composite(metrics, *, min_dodges=1):
    parts = []
    if metrics["active_frames"] > 0:
        action = float(metrics["active_accuracy"])
        parts.append((40, action))
    else:
        action = None
    if metrics["attacks"] > 0:
        p, r = float(metrics["attack_precision"]), float(metrics["attack_recall"])
        attack = 2 * p * r / (p + r) if p + r else 0.
        parts.append((25, attack))
    else:
        attack = None
    dodge_uncertain = False
    if metrics["dodges"] >= min_dodges:
        dodge = float(metrics["dodge_recall"])
        parts.append((20, dodge))
    elif metrics["dodges"] > 0:
        dodge = float(metrics["dodge_recall"])
        dodge_uncertain = True
    else:
        dodge = None
    if metrics["mouse_frames"] > 0 and metrics["cursor_error"] is not None:
        aim = max(0., 1. - float(metrics["cursor_error"]))
        parts.append((15, aim))
    else:
        aim = None
    total = sum(weight for weight, _ in parts)
    raw = sum(weight * value for weight, value in parts) * 100 / total if total else None
    return dict(
        score=round(raw, 2) if raw is not None else None,
        raw=raw,
        action=round(action * 100, 2) if action is not None else None,
        attack=round(attack * 100, 2) if attack is not None else None,
        dodge=round(dodge * 100, 2) if dodge is not None else None,
        dodge_uncertain=dodge_uncertain,
        aim=round(aim * 100, 2) if aim is not None else None,
    )


def _feedback_batch_parts(folder, known, excluded):
    pos, neg, opp, seen = set(), set(), set(), set()
    try:
        rows = _rows(folder, feedback=True)
    except OSError:
        return pos, neg, opp
    for _, path, row_keys, xy, _ in rows:
        reward = xy[0]
        target, is_opp = _feedback_row_targets(row_keys, reward, known)
        if target is None:
            continue
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            continue
        if digest in excluded or digest in seen:
            continue
        seen.add(digest)
        if is_opp:
            opp.add(digest)
        elif reward > 0:
            pos.add(digest)
        else:
            neg.add(digest)
    return pos, neg, opp


def _feedback_batch_digests(folder, known, excluded):
    pos, neg, _ = _feedback_batch_parts(folder, known, excluded)
    return pos, neg


def _feedback_all_digests(folder):
    digests = set()
    try:
        rows = _rows(folder, feedback=True)
    except OSError:
        return digests
    for _, path, _, _, _ in rows:
        try:
            digests.add(hashlib.sha256(path.read_bytes()).hexdigest())
        except OSError:
            continue
    return digests


def _split_feedback_batches(folders, keys, prior=None, excluded=(), *, require_fresh_train=False):
    folders = list(folders)
    known = set(keys)
    prior_train, prior_eval = set(), set()
    if prior is not None:
        has_split = "feedback_train_sessions" in prior or "feedback_eval_sessions" in prior
        if has_split:
            raw_train = prior.get("feedback_train_sessions")
            raw_eval = prior.get("feedback_eval_sessions")
            if (not isinstance(raw_train, list) or not isinstance(raw_eval, list)
                    or not all(isinstance(n, str) and n for n in raw_train + raw_eval)):
                raise ValueError("Invalid previous feedback split")
            train_cf = [n.casefold() for n in raw_train]
            eval_cf = [n.casefold() for n in raw_eval]
            if len(set(train_cf)) != len(train_cf) or len(set(eval_cf)) != len(eval_cf) or set(train_cf) & set(eval_cf):
                raise ValueError("Invalid previous feedback split")
            prior_train, prior_eval = set(train_cf), set(eval_cf)
        elif (prior.get("feedback_frames") or prior.get("feedback_count") or 0) > 0:
            return folders, [], set(), False
    if not folders:
        return [], [], set(), False
    pinned_train = [f for f in folders if f.name.casefold() in prior_train]
    pinned_eval = [f for f in folders if f.name.casefold() in prior_eval]
    fresh = [f for f in folders if f.name.casefold() not in prior_train and f.name.casefold() not in prior_eval]
    blocked = set(excluded)
    for folder in pinned_train:
        blocked.update(_feedback_all_digests(folder))
    parts = {f: _feedback_batch_parts(f, known, blocked) for f in pinned_eval + fresh}
    stats = {f: (parts[f][0], parts[f][1]) for f in parts}
    pinned_train_usable = (not require_fresh_train) and any(
        any(_feedback_batch_parts(f, known, excluded))
        for f in pinned_train
    )
    chosen = list(pinned_eval)
    eval_pos, eval_neg, eval_opp = set(), set(), set()
    contributing = 0
    for folder in sorted(pinned_eval, key=lambda p: p.name.casefold()):
        seen_eval = eval_pos | eval_neg
        new_p = stats[folder][0] - seen_eval
        new_n = stats[folder][1] - seen_eval
        eval_opp |= parts[folder][2]
        if new_p or new_n:
            contributing += 1
            eval_pos |= new_p
            eval_neg |= new_n

    def is_sufficient(batches, pos_set, neg_set):
        return (batches >= _OUTCOME_MIN_EVAL_BATCHES
                and len(pos_set) >= _OUTCOME_MIN_POS
                and len(neg_set) >= _OUTCOME_MIN_NEG
                and len(pos_set) + len(neg_set) >= _OUTCOME_MIN_TOTAL)

    def has_train_sample(pool, eval_digests):
        if pinned_train_usable:
            return True
        return any((parts[f][0] | parts[f][1] | parts[f][2]) - eval_digests for f in pool)

    def can_finish(pool, batches, pos_set, neg_set, opp_set):
        seen_eval = pos_set | neg_set | opp_set
        if is_sufficient(batches, pos_set, neg_set):
            return has_train_sample(pool, seen_eval)
        train_options = [None] if pinned_train_usable else [
            f for f in pool if (parts[f][0] | parts[f][1] | parts[f][2]) - seen_eval
        ]
        for reserved in train_options:
            avail = [f for f in pool if f != reserved]
            avail_pos = set(pos_set)
            avail_neg = set(neg_set)
            extra = 0
            for f in avail:
                cur_seen = avail_pos | avail_neg
                np_set = stats[f][0] - cur_seen
                nn_set = stats[f][1] - cur_seen
                if np_set or nn_set:
                    extra += 1
                    avail_pos |= np_set
                    avail_neg |= nn_set
            if is_sufficient(batches + extra, avail_pos, avail_neg):
                return True
        return False

    remaining = sorted(fresh, key=lambda p: p.name.casefold())
    if pinned_eval:
        target_batches = len(pinned_eval) + (len(fresh) // 5 if len(fresh) >= 5 else 0)
    else:
        target_batches = max(_OUTCOME_MIN_EVAL_BATCHES, len(fresh) // 5)
    while remaining and (not is_sufficient(contributing, eval_pos, eval_neg)
                         or len(chosen) < target_batches):
        seen_eval = eval_pos | eval_neg
        currently_sufficient = is_sufficient(contributing, eval_pos, eval_neg)
        feasible = []
        for candidate in remaining:
            new_p = stats[candidate][0] - seen_eval
            new_n = stats[candidate][1] - seen_eval
            if not (new_p or new_n):
                continue
            next_pos = eval_pos | new_p
            next_neg = eval_neg | new_n
            next_opp = eval_opp | parts[candidate][2]
            next_pool = [f for f in remaining if f != candidate]
            if currently_sufficient:
                ok = has_train_sample(next_pool, next_pos | next_neg | next_opp)
            else:
                ok = can_finish(next_pool, contributing + 1, next_pos, next_neg, next_opp)
            if ok:
                feasible.append((candidate, new_p, new_n))
        if not feasible:
            break
        need_p = max(0, _OUTCOME_MIN_POS - len(eval_pos))
        need_n = max(0, _OUTCOME_MIN_NEG - len(eval_neg))

        def rank(entry):
            candidate, new_p, new_n = entry
            gain_p = min(need_p, len(new_p))
            gain_n = min(need_n, len(new_n))
            return (
                gain_p + gain_n,
                min(gain_p, gain_n),
                int(bool(new_p)) + int(bool(new_n)),
                len(new_p) + len(new_n),
                candidate.name.casefold(),
            )

        pick, new_p, new_n = max(feasible, key=rank)
        chosen.append(pick)
        remaining.remove(pick)
        eval_pos |= new_p
        eval_neg |= new_n
        eval_opp |= parts[pick][2]
        contributing += 1

    eval_digests = eval_pos | eval_neg | eval_opp
    chosen_set = set(chosen)
    if not (is_sufficient(contributing, eval_pos, eval_neg)
            and has_train_sample(remaining, eval_digests)):
        if pinned_eval:
            pinned_eval_set = set(pinned_eval)
            return [f for f in folders if f not in pinned_eval_set], [], set(), False
        return folders, [], set(), False
    train_folders = [f for f in folders if f not in chosen_set]
    eval_folders = [f for f in folders if f in chosen_set]
    return train_folders, eval_folders, eval_digests, True


def _filter_outcome_data(data, keys):
    known = set(keys)
    filtered = []
    batches = set()
    pos_count = neg_count = 0
    for features, labels, values in data:
        cleaned = values.clone()
        batch_used = False
        for i, row in enumerate(labels):
            reward = float(cleaned[i, 0].item())
            target, is_opp = _feedback_row_targets(row, reward, known)
            if target is None:
                cleaned[i, 0] = 0.0
                continue
            batch_used = True
            if not is_opp:
                if reward > 0.0:
                    pos_count += 1
                else:
                    neg_count += 1
        if batch_used:
            batch_name = getattr(labels, "batch", None)
            if batch_name:
                batches.add(batch_name)
            filtered.append((features, labels, cleaned))
    return filtered, sorted(batches), pos_count, neg_count


@torch.no_grad()
def _evaluate_outcome(model, keys, data):
    key_index = {k: i for i, k in enumerate(keys)}
    pos_count = neg_count = opp_count = 0
    pos_weight = neg_weight = opp_weight = 0.0
    pos_align_sum = neg_align_sum = opp_align_sum = 0.0
    pos_hit_sum = neg_hit_sum = opp_hit_sum = 0.0
    for features, labels, values in data:
        state = None
        outputs = []
        for x in features.split(64):
            out, state = _forward(model, x[None], state)
            outputs.append(out[0])
        logits = torch.cat(outputs)[:, :-2]
        probs = logits.sigmoid()
        pred = _decode(keys, logits)
        for i, (row, reward_vec) in enumerate(zip(labels, values)):
            reward = float(reward_vec[0].item())
            if not row or not math.isfinite(reward) or reward == 0.0:
                continue
            if len(row) == 1 and row[0] in _OPPORTUNITY_GROUPS:
                if reward >= 0.0:
                    continue
                group = [k for k in _OPPORTUNITY_GROUPS[row[0]] if k in key_index]
                if not group:
                    continue
                no_resp = 1.0
                for k in group:
                    no_resp *= 1.0 - float(probs[i, key_index[k]].item())
                resp_p = 1.0 - no_resp
                group_set = set(group)
                unrelated = [k for k in keys if k not in group_set]
                if unrelated:
                    mean_u = sum(float(probs[i, key_index[k]].item()) for k in unrelated) / len(unrelated)
                    non_spam = 1.0 - mean_u
                    unrelated_hit = sum(1.0 if bool(pred[i, key_index[k]].item()) else 0.0 for k in unrelated) / len(unrelated)
                else:
                    non_spam = 1.0
                    unrelated_hit = 0.0
                conflict = 0.0
                if row[0] == "idle_move":
                    for a, b in (("move_left", "move_right"), ("move_up", "move_down")):
                        if a in group_set and b in group_set:
                            pair_p = float(probs[i, key_index[a]].item()) * float(probs[i, key_index[b]].item())
                            if pair_p > conflict:
                                conflict = pair_p
                opp_align = resp_p * non_spam * (1.0 - conflict)
                hit_g = 1.0 if any(bool(pred[i, key_index[k]].item()) for k in group) else 0.0
                opp_hit = hit_g * (1.0 - unrelated_hit)
                weight = abs(reward)
                opp_count += 1
                opp_weight += weight
                opp_align_sum += weight * opp_align
                opp_hit_sum += weight * opp_hit
                continue
            chosen_probs = [
                float(probs[i, key_index[k]].item()) if k in key_index else 0.0
                for k in row
            ]
            chosen_hits = [
                1.0 if (k in key_index and bool(pred[i, key_index[k]].item())) else 0.0
                for k in row
            ]
            mean_p = sum(chosen_probs) / len(chosen_probs)
            mean_hit = sum(chosen_hits) / len(chosen_hits)
            weight = abs(reward)
            if reward > 0.0:
                pos_count += 1
                pos_weight += weight
                pos_align_sum += weight * mean_p
                pos_hit_sum += weight * mean_hit
            else:
                neg_count += 1
                neg_weight += weight
                neg_align_sum += weight * (1.0 - mean_p)
                neg_hit_sum += weight * (1.0 - mean_hit)
    if pos_count == 0 or neg_count == 0 or pos_weight <= 0.0 or neg_weight <= 0.0:
        return dict(
            ready=False,
            score=None,
            raw=None,
            positive_score=None,
            negative_score=None,
            opportunity_score=None,
            balanced_accuracy=None,
            positive_samples=pos_count,
            negative_samples=neg_count,
            opportunity_samples=opp_count,
            total_samples=pos_count + neg_count + opp_count,
        )
    pos_align = pos_align_sum / pos_weight
    neg_align = neg_align_sum / neg_weight
    if opp_count > 0 and opp_weight > 0.0:
        opp_align_mean = opp_align_sum / opp_weight
        raw = (pos_align + neg_align + opp_align_mean) / 3.0
        bal_acc = (pos_hit_sum / pos_weight + neg_hit_sum / neg_weight + opp_hit_sum / opp_weight) / 3.0
        opp_score = round(opp_align_mean * 100, 2)
    else:
        raw = 0.5 * (pos_align + neg_align)
        bal_acc = 0.5 * (pos_hit_sum / pos_weight + neg_hit_sum / neg_weight)
        opp_score = None
    return dict(
        ready=True,
        score=round(raw * 100, 2),
        raw=raw,
        positive_score=round(pos_align * 100, 2),
        negative_score=round(neg_align * 100, 2),
        opportunity_score=opp_score,
        balanced_accuracy=round(bal_acc * 100, 2),
        positive_samples=pos_count,
        negative_samples=neg_count,
        opportunity_samples=opp_count,
        total_samples=pos_count + neg_count + opp_count,
    )


def _feedback_weight(rewards, demo_frames, *, outcome_reliable=False):
    total = int(rewards.ne(0).sum())
    if total <= 0:
        return 0.0
    base = min(.1, total / max(1, int(demo_frames)))
    if not outcome_reliable:
        return base
    pos = int(rewards.gt(0).sum())
    neg = int(rewards.lt(0).sum())
    balanced = 2 * min(pos, neg)
    if balanced <= 0:
        return base
    evidence = _OUTCOME_MAX_WEIGHT * (balanced / (balanced + _OUTCOME_WEIGHT_SCALE))
    return min(_OUTCOME_MAX_WEIGHT, max(base, evidence))


_POS_WEIGHT_MAX = 10.0
_INCREMENTAL_LR = 0.001
_FEEDBACK_ONLY_LR = 0.0003
_FEEDBACK_ONLY_MAX_EPOCHS = 5
_L2_SP_WEIGHT = 0.02
_TUNING_MIN_DODGES = 5


def _fit(data, keys, model=None, auxiliary=None, on_epoch=None, *,
         tuning=None, baseline=(), selection=None, outcome_eval=None,
         new_key_indices=(), l2_sp_weight=_L2_SP_WEIGHT, incremental_lr=_INCREMENTAL_LR,
         feedback_only_lr=_FEEDBACK_ONLY_LR, feedback_only_max_epochs=_FEEDBACK_ONLY_MAX_EPOCHS):
    is_incremental = model is not None
    if model is None:
        model = _MotionHead(keys)
    model.train()
    feedback_only = not data
    lr = (feedback_only_lr if feedback_only else incremental_lr) if is_incremental else .002
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    anchor_params = []
    anchor_count = 0.0
    if is_incremental and l2_sp_weight > 0:
        new_idx = list(new_key_indices)
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            mask = None
            if new_idx and name in ("out.weight", "out.bias", "skip.weight"):
                mask = torch.ones_like(param, dtype=param.dtype)
                mask[new_idx] = 0.0
                anchor_count += float(mask.sum().item())
            else:
                anchor_count += float(param.numel())
            anchor_params.append((param, param.detach().clone(), mask))
    batch_size = 8
    use_outcome = bool(outcome_eval)
    opp = getattr(auxiliary, "opportunity", None) if auxiliary is not None else None
    if feedback_only:
        if auxiliary is None:
            raise ValueError("No training data")
        ax, chosen, rewards = auxiliary
        weight = 1.0
    else:
        features, actions, coords, valid, scale, econ_points = _chunks(data, keys, weighted=True, economy=True)
        econ_active = econ_points.ne(0) & valid & actions.any(-1)
        econ_points = torch.where(econ_active, econ_points, torch.zeros_like(econ_points))
        neg_econ = econ_points.lt(0)
        bc_valid = valid & ~neg_econ
        importance = torch.where(actions.any(-1), 1., .2) * bc_valid
        positives = (actions * importance[..., None]).sum((0, 1))
        negatives = importance.sum() - positives
        ratio = (negatives / positives.clamp_min(1)).clamp(.25, _POS_WEIGHT_MAX)
        importance = importance * scale
        positives = (actions * importance[..., None]).sum((0, 1))
        negatives = importance.sum() - positives
        classify = nn.BCEWithLogitsLoss(pos_weight=ratio, reduction="none")
        batches = math.ceil(len(features) / batch_size)
        mass = (negatives + ratio * positives).clamp_min(1) / batches
        aim_valid = bc_valid & torch.isfinite(coords).all(-1)
        mouse = _mouse(keys, actions.flatten(0, 1)).reshape_as(valid)
        aim_weight = importance * aim_valid * (1 + 5 * mouse.float())
        aim_mass = aim_weight.sum().clamp_min(1) / batches
        weight = 0.0
        if auxiliary is not None:
            ax, chosen, rewards = auxiliary
            weight = _feedback_weight(rewards, int(valid.sum()), outcome_reliable=use_outcome)
    max_epochs = min(20, max(1, int(feedback_only_max_epochs))) if (feedback_only and not use_outcome) else 20
    best_state = None
    best_rank = None
    best_epoch = max_epochs
    best_score = None
    epoch_scores = []
    criterion = "reward_prediction_validation" if use_outcome else ("human_tuning" if tuning else "last_epoch_fallback")
    for epoch in range(1, max_epochs + 1):
        model.train()
        if feedback_only:
            for idx in torch.randperm(len(ax)).split(batch_size):
                logits, _ = _forward(model, ax[idx])
                loss = _reward_loss(logits[..., :-2], chosen[idx], rewards[idx],
                                    opp[idx] if opp is not None else None)
                if anchor_params and anchor_count > 0:
                    l2_sp = sum(
                        ((p - a).pow(2) * m).sum() if m is not None else (p - a).pow(2).sum()
                        for p, a, m in anchor_params
                    ) / anchor_count
                    loss = loss + l2_sp_weight * l2_sp
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
        else:
            for idx in torch.randperm(len(features)).split(batch_size):
                output, _ = _forward(model, features[idx])
                bce = classify(output[..., :-2], actions[idx])
                loss = ((bce * importance[idx, :, None]).sum((0, 1)) / mass).mean()
                mask = aim_valid[idx]
                if mask.any():
                    delta = output[..., -2:][mask].sigmoid() - coords[idx][mask]
                    loss = loss + 2 * (aim_weight[idx][mask] * delta.norm(dim=-1)).sum() / aim_mass
                ep = econ_points[idx]
                em = ep.ne(0)
                if em.any():
                    ew = _economy_weight(ep)
                    epen = nn.functional.softplus(-output[..., :-2] * ep.sign().unsqueeze(-1))
                    eframe = (epen * actions[idx]).sum(-1) / actions[idx].sum(-1).clamp_min(1)
                    loss = loss + (eframe * ew * em).sum() / valid[idx].sum().clamp_min(1)
                if auxiliary is not None:
                    sample = torch.randint(len(ax), (len(idx),))
                    logits, _ = _forward(model, ax[sample])
                    aux = _reward_loss(logits[..., :-2], chosen[sample], rewards[sample],
                                       opp[sample] if opp is not None else None)
                    loss = (1 - weight) * loss + weight * aux
                if anchor_params and anchor_count > 0:
                    l2_sp = sum(
                        ((p - a).pow(2) * m).sum() if m is not None else (p - a).pow(2).sum()
                        for p, a, m in anchor_params
                    ) / anchor_count
                    loss = loss + l2_sp_weight * l2_sp
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
        if use_outcome:
            model.eval()
            out_summary = _evaluate_outcome(model, keys, outcome_eval)
            human_summary = _composite(_evaluate(model, keys, tuning, baseline), min_dodges=_TUNING_MIN_DODGES) if tuning else None
            epoch_scores.append(dict(
                epoch=epoch,
                score=out_summary["score"],
                positive_score=out_summary["positive_score"],
                negative_score=out_summary["negative_score"],
                balanced_accuracy=out_summary["balanced_accuracy"],
                human_score=human_summary["score"] if human_summary else None,
            ))
            if out_summary["raw"] is not None:
                rank_val = (
                    out_summary["raw"],
                    human_summary["raw"] if human_summary and human_summary["raw"] is not None else -1.0,
                )
                if best_rank is None or rank_val > best_rank:
                    best_rank = rank_val
                    best_epoch = epoch
                    best_score = out_summary["score"]
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        elif tuning:
            model.eval()
            summary = _composite(_evaluate(model, keys, tuning, baseline), min_dodges=_TUNING_MIN_DODGES)
            epoch_scores.append(dict(
                epoch=epoch,
                score=summary["score"],
                action=summary["action"],
                attack=summary["attack"],
                dodge=summary["dodge"],
                dodge_uncertain=summary["dodge_uncertain"],
                aim=summary["aim"],
            ))
            if summary["raw"] is not None and (best_rank is None or summary["raw"] > best_rank):
                best_rank = summary["raw"]
                best_epoch = epoch
                best_score = summary["score"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if selection is not None:
            selection.update(
                best_epoch=best_epoch,
                best_epoch_score=best_score,
                last_epoch_score=epoch_scores[-1]["score"] if epoch_scores else None,
                epoch_scores=epoch_scores,
                tuning_fallback=best_state is None,
                criterion=criterion,
                feedback_weight=weight,
            )
        if on_epoch is not None:
            on_epoch(epoch)
    if best_state is not None:
        model.load_state_dict(best_state)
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
    comp_keys = ("active_frames", "attacks", "dodges", "mouse_frames")
    if all(k in old and k in new for k in comp_keys):
        old_comp = _composite(old)["raw"]
        new_comp = _composite(new)["raw"]
        if old_comp is not None and new_comp is not None:
            if new_comp < old_comp - 1e-6:
                return True
            if (
                new["active_accuracy"] < old["active_accuracy"] - 0.05
                or (
                    old["cursor_error"] is not None
                    and (new["cursor_error"] is None or new["cursor_error"] > old["cursor_error"] + 0.05)
                )
            ):
                return True
            return False
    return (any(new[k] < old[k] for k in ("active_accuracy", "attack_precision",
                                          "attack_recall", "dodge_recall"))
            or (old["cursor_error"] is not None and
                (new["cursor_error"] is None or new["cursor_error"] > old["cursor_error"])))


_MAX_BALANCED_DROP = 1.5


def _core_safety_regressed(old, new):
    if old is None:
        return False
    for key in ("active_accuracy", "attack_precision", "attack_recall"):
        if key in old and key in new and new[key] < old[key] - 0.05:
            return True
    if old.get("cursor_error") is not None:
        if new.get("cursor_error") is None or new["cursor_error"] > old["cursor_error"] + 0.05:
            return True
    return False


def _balanced_human_regressed(old, new, exam=None, prior=None, exam_v2=None,
                              *, max_single_drop=_MAX_BALANCED_DROP):
    if isinstance(exam_v2, dict) and _v2_regressed(prior, exam_v2):
        return True
    if _core_safety_regressed(old, new):
        return True
    old_exam = (exam or {}).get("previous_score") if isinstance(exam, dict) else None
    new_exam = (exam or {}).get("score") if isinstance(exam, dict) else None
    old_comp = _composite(old)["score"] if old is not None else None
    new_comp = _composite(new)["score"] if new is not None else None
    if (old_exam is not None and new_exam is not None
            and old_comp is not None and new_comp is not None):
        if (new_exam < old_exam - max_single_drop
                or new_comp < old_comp - max_single_drop):
            return True
        old_avg = (float(old_exam) + float(old_comp)) * 0.5
        new_avg = (float(new_exam) + float(new_comp)) * 0.5
        return not (new_avg > old_avg + 1e-6)
    return bool(
        (old is not None and _regressed(old, new))
        or bool((exam or {}).get("regressed"))
    )


def _regression_reasons(old, new, exam=None, prior=None, exam_v2=None):
    reasons = []
    if old is not None:
        for key in ("active_accuracy", "attack_precision", "attack_recall", "dodge_recall"):
            if new[key] < old[key]:
                reasons.append(dict(
                    gate="heldout",
                    metric=key,
                    previous=old[key],
                    current=new[key],
                    detail=f"{key} {old[key]:.4f}->{new[key]:.4f}",
                ))
        if old["cursor_error"] is not None and (
                new["cursor_error"] is None or new["cursor_error"] > old["cursor_error"]):
            curr = "none" if new["cursor_error"] is None else f"{new['cursor_error']:.4f}"
            reasons.append(dict(
                gate="heldout",
                metric="cursor_error",
                previous=old["cursor_error"],
                current=new["cursor_error"],
                detail=f"cursor_error {old['cursor_error']:.4f}->{curr}",
            ))
    if isinstance(exam, dict) and exam.get("regressed"):
        reasons.append(dict(
            gate="exam",
            metric="score",
            previous=exam.get("previous_score"),
            current=exam.get("score"),
            detail=f"exam {exam.get('previous_score')}->{exam.get('score')}",
        ))
    if isinstance(exam_v2, dict) and _v2_regressed(prior, exam_v2):
        prev_v2 = ((prior or {}).get("exam_v2") or {}).get("score")
        reasons.append(dict(
            gate="exam_v2",
            metric="score",
            previous=prev_v2,
            current=exam_v2.get("score"),
            detail=f"exam_v2 {prev_v2}->{exam_v2.get('score')}",
        ))
    return reasons


def _outcome_regression_reasons(outcome_validation):
    if not isinstance(outcome_validation, dict) or not outcome_validation.get("ready") or not outcome_validation.get("regressed"):
        return []
    prev_score = outcome_validation.get("previous_score")
    curr_score = outcome_validation.get("score")
    return [dict(
        gate="outcome",
        metric="reward_prediction_score",
        previous=prev_score,
        current=curr_score,
        detail=f"reward_prediction {prev_score}->{curr_score}",
    )]


def _regression_summary(reasons):
    names = {
        ("heldout", "active_accuracy"): "행동",
        ("heldout", "attack_precision"): "공격정밀",
        ("heldout", "attack_recall"): "공격재현",
        ("heldout", "dodge_recall"): "회피",
        ("heldout", "cursor_error"): "조준",
        ("exam", "score"): "고정시험",
        ("exam_v2", "score"): "새시험",
        ("outcome", "reward_prediction_score"): "보상예측",
    }
    labels = [names.get((r["gate"], r["metric"]), r["metric"]) for r in reasons]
    return ",".join(labels) if labels else "검증"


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


def _quarantine_path(root):
    return root.resolve().parent / "vision-policy" / _QUARANTINE_FILE


def _unique_names(items):
    seen, result = set(), []
    if not isinstance(items, list):
        return result
    for item in items:
        if isinstance(item, str):
            name = item.strip()
            if name and name.casefold() not in seen:
                seen.add(name.casefold())
                result.append(name)
    return result


def _load_quarantine(root):
    path = _quarantine_path(root)
    if not path.exists():
        return []
    if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("Invalid quarantine store")
    raw = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("batches"), list):
        raise ValueError("Invalid quarantine store")
    batches = []
    for entry in raw["batches"]:
        if not isinstance(entry, dict):
            continue
        batch_id = entry.get("id")
        if not isinstance(batch_id, str) or not batch_id.strip():
            continue
        sessions = _unique_names(entry.get("sessions", []))
        feedback_sessions = _unique_names(entry.get("feedback_sessions", []))
        if not sessions and not feedback_sessions:
            continue
        rejected = [
            b for b in entry.get("rejected_baselines", [])
            if isinstance(b, str) and b.strip()
        ]
        batches.append(dict(
            id=batch_id,
            sessions=sessions,
            feedback_sessions=feedback_sessions,
            rejected_baselines=rejected,
        ))
    return batches


def _accepted_identities(prior):
    if prior is None:
        return set(), set(), set()
    human = {n.casefold() for n in _unique_names(prior.get("train_sessions", []))}
    human.update(n.casefold() for n in _unique_names(prior.get("tuning_sessions", [])))
    fb_train = {n.casefold() for n in _unique_names(prior.get("feedback_train_sessions", []))}
    fb_eval = {n.casefold() for n in _unique_names(prior.get("feedback_eval_sessions", []))}
    return human, fb_train, fb_eval


def _merge_session_history(prior_names, added_names):
    result = []
    seen = set()
    for group in (prior_names, added_names):
        if not isinstance(group, list):
            continue
        for name in group:
            if isinstance(name, str) and name.strip():
                key = name.casefold()
                if key not in seen:
                    seen.add(key)
                    result.append(name)
    return result


def _plan_incremental(root, training, heldout, feedback_folders, prior, *, manual):
    if prior is None:
        return dict(
            mode="full",
            skip_reason=None,
            retry_batch_id=None,
            active_human=list(training),
            active_fb=list(feedback_folders),
            pinned_fb_eval=[],
            accepted_fb_train_present=[],
            accepted_fb_train_cf=set(),
            accepted_fb_eval_cf=set(),
            skipped_accepted_human=0,
            skipped_accepted_fb=0,
            quarantined_batches=[],
            eligible_deferred_batches=[],
        )
    accepted_human_cf, accepted_fb_train_cf, accepted_fb_eval_cf = _accepted_identities(prior)
    heldout_cf = {p.name.casefold() for p in heldout} | {
        n.casefold() for n in _unique_names(prior.get("validation_sessions", []))
    }
    quarantined = _load_quarantine(root)
    quarantined_human_cf = {n.casefold() for b in quarantined for n in b["sessions"]}
    quarantined_fb_cf = {n.casefold() for b in quarantined for n in b["feedback_sessions"]}
    accepted_human_present = [p for p in training if p.name.casefold() in accepted_human_cf]
    fresh_human = [
        p for p in training
        if p.name.casefold() not in accepted_human_cf
        and p.name.casefold() not in heldout_cf
        and p.name.casefold() not in quarantined_human_cf
    ]
    accepted_fb_train_present = [p for p in feedback_folders if p.name.casefold() in accepted_fb_train_cf]
    pinned_fb_eval = [p for p in feedback_folders if p.name.casefold() in accepted_fb_eval_cf]
    accepted_fb_all_cf = accepted_fb_train_cf | accepted_fb_eval_cf
    fresh_fb = [
        p for p in feedback_folders
        if p.name.casefold() not in accepted_fb_all_cf
        and p.name.casefold() not in quarantined_fb_cf
    ]
    human_by_cf = {
        p.name.casefold(): p for p in training
        if p.name.casefold() not in accepted_human_cf and p.name.casefold() not in heldout_cf
    }
    fb_by_cf = {
        p.name.casefold(): p for p in feedback_folders
        if p.name.casefold() not in accepted_fb_all_cf
    }
    baseline_sha = prior.get("sha256")
    gate_tag = (
        f"{baseline_sha}:{_REGRESSION_POLICY_VERSION}"
        if isinstance(baseline_sha, str) and baseline_sha
        else ""
    )
    present_quarantined = []
    eligible_deferred = []
    for batch in quarantined:
        b_human = [human_by_cf[n.casefold()] for n in batch["sessions"] if n.casefold() in human_by_cf]
        b_fb = [fb_by_cf[n.casefold()] for n in batch["feedback_sessions"] if n.casefold() in fb_by_cf]
        if b_human or b_fb:
            entry = (batch, b_human, b_fb)
            present_quarantined.append(entry)
            if gate_tag and gate_tag not in batch["rejected_baselines"]:
                eligible_deferred.append(entry)
    common = dict(
        pinned_fb_eval=pinned_fb_eval,
        accepted_fb_train_present=accepted_fb_train_present,
        accepted_fb_train_cf=accepted_fb_train_cf,
        accepted_fb_eval_cf=accepted_fb_eval_cf,
        skipped_accepted_human=len(accepted_human_present),
        skipped_accepted_fb=len(accepted_fb_train_present) + len(pinned_fb_eval),
        quarantined_batches=[b for b, _, _ in present_quarantined],
        eligible_deferred_batches=[b for b, _, _ in eligible_deferred],
    )
    if fresh_human or fresh_fb:
        return dict(
            common,
            mode="incremental" if fresh_human else "feedback_only",
            skip_reason=None,
            retry_batch_id=None,
            active_human=fresh_human,
            active_fb=fresh_fb,
        )
    if eligible_deferred:
        batch, b_human, b_fb = eligible_deferred[0]
        return dict(
            common,
            mode="deferred_retry",
            skip_reason=None,
            retry_batch_id=batch["id"],
            active_human=b_human,
            active_fb=b_fb,
        )
    if present_quarantined:
        skip_reason = "deferred_already_retried"
    else:
        skip_reason = "no_new_data"
    return dict(
        common,
        mode="skip",
        skip_reason=skip_reason,
        retry_batch_id=None,
        active_human=[],
        active_fb=[],
    )


def _write_skip_report(out, prior, plan, skip_reason, emit):
    labels = {
        "deferred_auto_skipped": "자동 학습 보류 자료 건너뜀",
        "deferred_already_retried": "현재 기준 모델에서 보류 자료 재평가 완료",
        "no_usable_frames": "학습 가능한 새 프레임 없음",
    }
    report = dict(
        skipped=True,
        skip_reason=skip_reason,
        resumed=True,
        regressed=False,
        promoted=bool(prior.get("promoted", False)),
        train_sessions=list(prior.get("train_sessions", [])),
        validation_sessions=list(prior.get("validation_sessions", [])),
        train_frames=0,
        feedback_frames=0,
        feedback_count=0,
        incremental=dict(
            mode="skip",
            skip_reason=skip_reason,
            baseline_sha256=prior.get("sha256"),
            retry_batch_id=None,
            fit_sessions=[],
            tuning_sessions=[],
            attempt_sessions=[],
            attempt_feedback_sessions=[],
            feedback_train_sessions=[],
            feedback_eval_sessions=[],
            skipped_accepted_sessions=plan["skipped_accepted_human"],
            skipped_accepted_feedback_sessions=plan["skipped_accepted_fb"],
            quarantined_batches=len(plan["quarantined_batches"]),
            eligible_deferred_batches=len(plan["eligible_deferred_batches"]),
        ),
    )
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as tmp:
        staged = Path(tmp) / "metrics.json"
        staged.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
        staged.replace(out / staged.name)
    emit(98, labels.get(skip_reason, "새 학습 자료 없음"))
    return report


def train(root: Path, out: Path, device: str, progress=None, *, teacher=False, manual=None):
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
    is_manual = (not background) if manual is None else bool(manual)
    previous, prior = _prior(root)
    exam, training, heldout, v1_excluded = _exam_split(root, prior)
    feedback_folders = _folders(root, "vision_feedback")
    plan = _plan_incremental(root, training, heldout, feedback_folders, prior, manual=is_manual)
    if plan["mode"] == "skip":
        return _write_skip_report(out, prior, plan, plan["skip_reason"], emit)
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
    active_human = plan["active_human"]
    active_fb = plan["active_fb"]
    options = {"weights": _teacher_weights(root)} if teacher is True else {}
    raw_econ = _economy_weights(root) if teacher is True else {}
    prior_econ = (prior or {}).get("economy")
    prior_scored = {
        d for d in (prior_econ.get("scored_digests", []) if isinstance(prior_econ, dict) else [])
        if isinstance(d, str) and _SHA256_RE.fullmatch(d)
    }
    stale_econ = {d for d in raw_econ if d in prior_scored}
    active_econ = {d: v for d, v in raw_econ.items() if d not in prior_scored}
    econ_scored = set(prior_scored)
    econ_stats = dict(applied={}, duplicate_skipped=0)
    fit_hashes = set()
    fit_options = dict(options, seen=fit_hashes) if (active_fb or plan["pinned_fb_eval"]) else dict(options)
    if active_econ:
        fit_options.update(
            economy_weights=active_econ,
            economy_scored=econ_scored,
            economy_stats=econ_stats,
        )
    fit_sessions, tuning_sessions = _select_tuning_sessions(active_human, prior, excluded)
    data = []
    tuning_data = []
    if fit_sessions:
        if tuning_sessions:
            try:
                data = _extract(fit_sessions, net, target, excluded=excluded,
                                on_frames=frames("학습", 2, 34), **fit_options)
            except ValueError:
                fit_hashes.clear()
                econ_scored.clear()
                econ_scored.update(prior_scored)
                econ_stats["applied"].clear()
                econ_stats["duplicate_skipped"] = 0
                fit_sessions, tuning_sessions = list(active_human), []
                try:
                    data = _extract(fit_sessions, net, target, excluded=excluded,
                                    on_frames=frames("학습", 2, 40), **fit_options)
                except ValueError:
                    if previous is None:
                        raise
                    fit_sessions, data = [], []
                tuning_data = []
            else:
                try:
                    tuning_data = _extract(tuning_sessions, net, next(net.parameters()).device,
                                           excluded=excluded,
                                           on_frames=frames("튜닝 검증", 35, 40))
                except ValueError:
                    tuning_sessions, tuning_data = [], []
        else:
            try:
                data = _extract(fit_sessions, net, target, excluded=excluded,
                                on_frames=frames("학습", 2, 40), **fit_options)
            except ValueError:
                if previous is None:
                    raise
                fit_sessions, data = [], []
    counts = Counter(tuple(row) for _, rows, _ in data for row in rows if row)
    keys = sorted({"mouse_right", "dodge"} | {k for row in counts for k in row})
    initial = None
    prior_keys = list(previous.keys) if previous else None
    added_keys = []
    if previous:
        keys = sorted(set(keys).union(previous.keys))
        added_keys = sorted(set(keys) - set(previous.keys))
        initial = _expand(previous.head, previous.keys, keys)
    emit(41, "피드백 확인")
    fb_split_input = plan["accepted_fb_train_present"] + plan["pinned_fb_eval"] + active_fb
    fb_train_folders, fb_eval_folders, fb_eval_hashes, fb_split_ok = _split_feedback_batches(
        fb_split_input, keys, prior, excluded | fit_hashes, require_fresh_train=not bool(data)
    )
    accepted_fb_train_cf = plan["accepted_fb_train_cf"]
    accepted_fb_eval_cf = plan["accepted_fb_eval_cf"]
    active_fb_train = [p for p in fb_train_folders if p.name.casefold() not in accepted_fb_train_cf]
    prior_fb_train_present = [p for p in fb_train_folders if p.name.casefold() in accepted_fb_train_cf]
    prior_fb_blocked = set()
    for folder in prior_fb_train_present:
        prior_fb_blocked.update(_feedback_all_digests(folder))
    prior_fb_train_usable = any(
        any(_feedback_batch_parts(f, set(keys), excluded))
        for f in prior_fb_train_present
    )
    outcome_eval = None
    outcome_reliable = False
    eval_batches = []
    if fb_split_ok and fb_eval_folders:
        fb_train_hashes = set()
        feedback = _extract(active_fb_train, net,
                            next(net.parameters()).device, feedback=True,
                            excluded=excluded | fb_eval_hashes,
                            on_frames=frames("피드백", 42, 43),
                            seen=fb_train_hashes) if (active_fb_train or previous is None) else []
        raw_outcome_eval = _extract(fb_eval_folders, net,
                                    next(net.parameters()).device, feedback=True,
                                    excluded=excluded | fit_hashes | prior_fb_blocked | fb_train_hashes,
                                    on_frames=frames("보상예측 검증 자료", 44, 45),
                                    deduplicate=True)
        auxiliary = _auxiliary(feedback, keys)
        filtered_eval, eval_batches, eval_pos, eval_neg = _filter_outcome_data(raw_outcome_eval, keys)
        train_fb_count = int(auxiliary[2].ne(0).sum()) if auxiliary is not None else 0
        if (len(eval_batches) >= _OUTCOME_MIN_EVAL_BATCHES
                and eval_pos >= _OUTCOME_MIN_POS
                and eval_neg >= _OUTCOME_MIN_NEG
                and eval_pos + eval_neg >= _OUTCOME_MIN_TOTAL
                and (train_fb_count > 0 or (bool(data) and prior_fb_train_usable))):
            outcome_eval = filtered_eval
            outcome_reliable = True
        else:
            eval_batches = []
            fb_eval_folders = []
    else:
        feedback = _extract(active_fb_train, net,
                            next(net.parameters()).device, feedback=True, excluded=excluded,
                            on_frames=frames("피드백", 42, 45)) if (active_fb_train or previous is None) else []
        auxiliary = _auxiliary(feedback, keys)
    if previous is not None and not data and auxiliary is None:
        return _write_skip_report(out, prior, plan, "no_usable_frames", emit)
    emit(46, "반복 학습 준비")
    baseline = counts.most_common(1)[0][0] if counts else tuple((prior or {}).get("baseline_keys") or ())
    selection = dict(
        best_epoch=20,
        best_epoch_score=None,
        last_epoch_score=None,
        epoch_scores=[],
        tuning_fallback=not (outcome_reliable or tuning_data),
        criterion="reward_prediction_validation" if outcome_reliable else ("human_tuning" if tuning_data else "last_epoch_fallback"),
        feedback_weight=0.0,
    )

    def on_epoch(n):
        detail = f"반복 학습 {n}/20"
        if selection.get("best_epoch_score") is not None:
            if outcome_reliable:
                detail += f" 보상예측 최고 {selection['best_epoch']}회차 {selection['best_epoch_score']:.1f}점"
            else:
                detail += f" 최고 {selection['best_epoch']}회차 {selection['best_epoch_score']:.1f}점"
        emit(46 + 30 * n // 20, detail)

    model = _fit(data, keys, initial, auxiliary, on_epoch=on_epoch,
                 tuning=tuning_data, baseline=baseline, selection=selection,
                 outcome_eval=outcome_eval if outcome_reliable else None,
                 new_key_indices=[keys.index(k) for k in added_keys])
    independent = heldout[0].parent == root.resolve() / "sessions"
    validation = _extract(heldout, net, next(net.parameters()).device,
                          excluded=v1_excluded if independent else (),
                          on_frames=frames("검증", 77, 86))
    if selection.get("best_epoch_score") is not None:
        if outcome_reliable:
            emit(87, f"보상예측 검증 {selection['best_epoch']}회차 선택")
        else:
            emit(87, f"별도 세션 검증 {selection['best_epoch']}회차 선택")
    else:
        emit(87, "별도 세션 검증")
    metrics = _evaluate(model, keys, validation, baseline)
    base_promoted = metrics["promoted"]
    old = _evaluate(previous.head, previous.keys, validation, baseline) if previous else None
    prior_tuning_score = (
        _composite(_evaluate(previous.head, previous.keys, tuning_data, baseline))["score"]
        if previous and tuning_data else None
    )
    outcome_new = _evaluate_outcome(model, keys, outcome_eval) if outcome_reliable else None
    outcome_old = (
        _evaluate_outcome(previous.head, previous.keys, outcome_eval)
        if outcome_reliable and previous else None
    )
    if outcome_reliable and (not outcome_new["ready"] or (previous and not outcome_old["ready"])):
        outcome_reliable = False
    if outcome_reliable:
        outcome_regressed = bool(outcome_old is not None and outcome_new["score"] < outcome_old["score"])
        outcome_validation = dict(
            ready=True,
            metric="sign_balanced_chosen_action_reward_prediction",
            basis="unseen_api_feedback_batches",
            is_actual_game_success=False,
            score=outcome_new["score"],
            positive_score=outcome_new["positive_score"],
            negative_score=outcome_new["negative_score"],
            opportunity_score=outcome_new.get("opportunity_score"),
            balanced_accuracy=outcome_new["balanced_accuracy"],
            positive_samples=outcome_new["positive_samples"],
            negative_samples=outcome_new["negative_samples"],
            opportunity_samples=outcome_new.get("opportunity_samples", 0),
            total_samples=outcome_new["total_samples"],
            batches=list(eval_batches),
            previous_score=outcome_old["score"] if outcome_old is not None else None,
            regressed=outcome_regressed,
        )
    else:
        outcome_validation = dict(
            ready=False,
            metric="sign_balanced_chosen_action_reward_prediction",
            basis="unseen_api_feedback_batches",
            is_actual_game_success=False,
            score=None,
            positive_score=None,
            negative_score=None,
            opportunity_score=None,
            balanced_accuracy=None,
            positive_samples=0,
            negative_samples=0,
            opportunity_samples=0,
            total_samples=0,
            batches=[],
            previous_score=None,
            regressed=False,
        )
    applied_econ = econ_stats["applied"]
    applied_points = list(applied_econ.values())
    net_points = sum(applied_points)
    gross_pos = sum(v for v in applied_points if v > 0)
    gross_neg = sum(v for v in applied_points if v < 0)
    economy_summary = dict(
        points_per_exalted=_ECONOMY_POINTS_PER_EXALTED,
        applied_events=len(applied_points),
        positive_events=sum(1 for v in applied_points if v > 0),
        negative_events=sum(1 for v in applied_points if v < 0),
        net_points=net_points,
        gross_positive_points=gross_pos,
        gross_negative_points=gross_neg,
        max_abs_points=max((abs(v) for v in applied_points), default=0),
        net_exalted=net_points / float(_ECONOMY_POINTS_PER_EXALTED),
        rejected_stale=len(stale_econ),
        rejected_unseen=len(set(active_econ) - set(applied_econ)),
        duplicate_skipped=econ_stats["duplicate_skipped"],
        scored_digests=sorted(prior_scored | set(applied_econ)),
    )
    feedback_count = int(auxiliary[2].ne(0).sum()) if auxiliary is not None else 0
    new_fb_eval = (
        [p for p in fb_eval_folders if p.name.casefold() not in accepted_fb_eval_cf]
        if outcome_reliable else []
    )
    merged_train_sessions = _merge_session_history(
        prior.get("train_sessions", []) if prior else [],
        [p.name for p in active_human],
    )
    merged_val_sessions = _merge_session_history(
        prior.get("validation_sessions", []) if prior else [],
        [p.name for p in heldout],
    )
    merged_fb_train = _merge_session_history(
        prior.get("feedback_train_sessions", []) if prior else [],
        [p.name for p in active_fb_train],
    )
    merged_fb_eval = _merge_session_history(
        prior.get("feedback_eval_sessions", []) if prior else [],
        [p.name for p in new_fb_eval],
    )
    effective_mode = plan["mode"]
    if effective_mode == "incremental" and not data and auxiliary is not None:
        effective_mode = "feedback_only"
    metrics.update(resumed=previous is not None, regressed=False,
                   previous_accuracy=old["active_accuracy"] if old else None,
                   previous_active_accuracy=old["active_accuracy"] if old else None,
                   feedback_frames=feedback_count, feedback_count=feedback_count,
                   feedback_weight=selection.get("feedback_weight", 0.0),
                   feedback_train_sessions=merged_fb_train,
                   feedback_eval_sessions=merged_fb_eval,
                   outcome_validation=outcome_validation,
                   economy=economy_summary,
                   validation_mode="reward_prediction" if outcome_reliable else "human_imitation")
    dodge_frames, dodge_events = _train_dodge_counts(data)
    metrics.update(train_dodge_frames=dodge_frames, train_dodge_events=dodge_events,
                   keys=list(keys), prior_keys=prior_keys, added_keys=added_keys,
                   device=str(next(model.parameters()).device),
                   encoder_device=str(next(net.parameters()).device),
                   train_frames=sum(len(x) for x, _, _ in data),
                   validation_frames=sum(len(x) for x, _, _ in validation),
                   train_sessions=merged_train_sessions,
                   validation_sessions=merged_val_sessions, baseline_keys=baseline,
                   best_epoch=selection["best_epoch"],
                   best_epoch_score=selection["best_epoch_score"],
                   last_epoch_score=selection["last_epoch_score"],
                   epoch_scores=selection["epoch_scores"],
                   tuning_sessions=[p.name for p in tuning_sessions],
                   tuning_frames=sum(len(x) for x, _, _ in tuning_data),
                   tuning_fallback=selection["tuning_fallback"],
                   incremental=dict(
                       mode=effective_mode,
                       baseline_sha256=prior.get("sha256") if prior else None,
                       retry_batch_id=plan["retry_batch_id"],
                       fit_sessions=[p.name for p in fit_sessions],
                       tuning_sessions=[p.name for p in tuning_sessions],
                       attempt_sessions=[p.name for p in active_human],
                       attempt_feedback_sessions=[p.name for p in active_fb],
                       feedback_train_sessions=[p.name for p in active_fb_train],
                       feedback_eval_sessions=[p.name for p in new_fb_eval],
                       skipped_accepted_sessions=plan["skipped_accepted_human"],
                       skipped_accepted_feedback_sessions=plan["skipped_accepted_fb"],
                       quarantined_batches=len(plan["quarantined_batches"]),
                   ))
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
    human_regressed = _balanced_human_regressed(
        old, metrics, metrics["exam"], prior, metrics["exam_v2"]
    )
    human_reasons = _regression_reasons(old, metrics, metrics["exam"], prior, metrics["exam_v2"])
    if outcome_reliable:
        final_regressed = outcome_validation["regressed"]
        regression_reasons = _outcome_regression_reasons(outcome_validation)
        diagnostic_regression_reasons = human_reasons
    else:
        final_regressed = human_regressed
        regression_reasons = human_reasons
        diagnostic_regression_reasons = []
    metrics["regressed"] = final_regressed
    metrics["promoted"] = False if final_regressed else base_promoted
    prior_baseline = (
        dict(
            active_accuracy=old["active_accuracy"],
            attack_precision=old["attack_precision"],
            attack_recall=old["attack_recall"],
            dodge_recall=old["dodge_recall"],
            cursor_error=old["cursor_error"],
            composite_score=_composite(old)["score"],
            tuning_score=prior_tuning_score,
            exam_score=metrics["exam"].get("previous_score"),
            exam_v2_score=((prior or {}).get("exam_v2") or {}).get("score"),
            outcome_score=outcome_validation["previous_score"],
        )
        if old is not None else None
    )
    metrics.update(prior_baseline=prior_baseline,
                   regression_reasons=regression_reasons,
                   human_regressed=human_regressed,
                   diagnostic_regression_reasons=diagnostic_regression_reasons)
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
        cause = _regression_summary(regression_reasons)
        detail = (f"성능 하락 {selection['best_epoch']}회차 원인 {cause} "
                  f"회피 {events['matched']}/{events['expected']} 예측 {events['predicted']}")
        emit(97, detail[:100].rstrip())
    emit(98, "검증 보고서 저장 완료")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    print(json.dumps(train(**vars(parser.parse_args()))))
