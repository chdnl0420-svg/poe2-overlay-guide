import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import random
import stat
import tempfile
import time

import cv2
import numpy as np
import torch
from torch import nn

from . import vision_exam, vision_exam_v2

DIRECTIONS = (
    "right",
    "down+right",
    "down",
    "down+left",
    "left",
    "up+left",
    "up",
    "up+right",
)

WASD_ACTIONS = ("move_up", "move_down", "move_left", "move_right")

_DIR_MAP = {
    (1, 0): 0,
    (1, 1): 1,
    (0, 1): 2,
    (-1, 1): 3,
    (-1, 0): 4,
    (-1, -1): 5,
    (0, -1): 6,
    (1, -1): 7,
}

_UNIT_VECTORS = tuple(
    (math.cos(i * math.pi / 4.0), math.sin(i * math.pi / 4.0)) for i in range(8)
)

_FRAME_H = 72
_FRAME_W = 128
_SPAN_GAP_SECONDS = 0.5
_CHUNK_LEN = 32


def _child(parent, name):
    if (
        not isinstance(name, str)
        or not name
        or name.endswith((" ", "."))
        or any(c in name for c in '/\\:<>"|?*\0')
        or PureWindowsPath(name).is_reserved()
    ):
        raise ValueError("Unsafe navigation path")
    path = parent / name
    try:
        info = path.lstat()
    except FileNotFoundError:
        return path
    if (
        stat.S_ISLNK(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & 1024
        or path.resolve(strict=True) != path
        or not (
            stat.S_ISDIR(info.st_mode)
            or (stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
        )
    ):
        raise ValueError("Redirected or shared navigation path")
    return path


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _encode_json(value):
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")


def _encode_compact_json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False).encode("utf-8")


def _write_bytes_atomic(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp_name = tmp.name
            tmp.write(raw)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_name, path)
        tmp_name = None
    finally:
        if tmp_name is not None and os.path.exists(tmp_name):
            os.unlink(tmp_name)


def _save_torch_atomic(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as tmp:
            tmp_name = tmp.name
            torch.save(payload, tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp_name, path)
        tmp_name = None
    finally:
        if tmp_name is not None and os.path.exists(tmp_name):
            os.unlink(tmp_name)


def direction_from_actions(actions):
    if not isinstance(actions, (list, tuple, set)):
        return -1
    active = set(actions)
    up = "move_up" in active
    down = "move_down" in active
    left = "move_left" in active
    right = "move_right" in active
    if (up and down) or (left and right):
        return -2
    dx = int(right) - int(left)
    dy = int(down) - int(up)
    if dx == 0 and dy == 0:
        return -1
    return _DIR_MAP[(dx, dy)]


def _read_manifest_rows(folder):
    manifest = _child(folder, "manifest.jsonl")
    if not manifest.is_file():
        return []
    frames_dir = _child(folder, "frames")
    if not frames_dir.is_dir():
        return []
    rows = []
    for line in manifest.read_bytes().splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if not isinstance(row, dict) or "reward" in row:
            continue
        t = row.get("t")
        actions = row.get("actions")
        frame = row.get("frame")
        if (
            type(t) not in (int, float)
            or not math.isfinite(float(t))
            or not isinstance(actions, list)
            or not all(isinstance(a, str) for a in actions)
            or not isinstance(frame, str)
        ):
            continue
        parts = frame.replace("\\", "/").split("/")
        if len(parts) != 2 or parts[0] != "frames" or not parts[1].lower().endswith(".jpg"):
            continue
        try:
            img_path = _child(frames_dir, parts[1])
        except ValueError:
            continue
        if not img_path.is_file() or img_path.stat().st_size == 0:
            continue
        rows.append(
            dict(
                t=float(t),
                frame=f"frames/{parts[1]}",
                path=img_path,
                actions=sorted(set(actions)),
                direction=direction_from_actions(actions),
                segment=row.get("segment"),
                cursor=row.get("cursor"),
            )
        )
    rows.sort(key=lambda r: (r["t"], r["frame"]))
    return rows


def _existing_fixed_exclusions(root):
    root = Path(root).resolve(strict=True)
    hashes = set()
    sessions = set()
    v1_dir = root / "vision_exam"
    if v1_dir.is_dir():
        hashes.update(vision_exam.excluded(root))
        index_path = _child(v1_dir, "index.json")
        if index_path.is_file():
            index = json.loads(index_path.read_bytes())
            for name in index.get("validation_sessions", ()):
                if isinstance(name, str) and name:
                    sessions.add(name.casefold())
    v2_dir = root / "vision_exam_v2"
    if v2_dir.is_dir():
        hashes.update(vision_exam_v2.excluded(root))
        sel_path = _child(v2_dir, "selection.json")
        if sel_path.is_file():
            record = json.loads(sel_path.read_bytes())
            for part in record.get("state", {}).get("parts", ()):
                name = part.get("session")
                if isinstance(name, str) and name:
                    sessions.add(name.casefold())
    return hashes, sessions


def _hash_session_frames(rows):
    hashed = []
    for row in rows:
        try:
            raw = row["path"].read_bytes()
        except OSError:
            continue
        item = dict(row)
        item["sha256"] = _digest(raw)
        hashed.append(item)
    return hashed


def _scan_wasd_sessions(root, excluded_hashes, excluded_sessions, workers):
    sessions_dir = _child(root, "sessions")
    if not sessions_dir.is_dir():
        raise ValueError("Missing sessions directory under root")
    folders = sorted(
        (p for p in sessions_dir.iterdir() if p.is_dir() and not p.is_symlink()),
        key=lambda p: p.name.casefold(),
    )

    def load_one(folder):
        try:
            safe_folder = _child(sessions_dir, folder.name)
            rows = _read_manifest_rows(safe_folder)
        except (OSError, ValueError):
            return None
        if not rows:
            return None
        wasd_count = sum(1 for r in rows if r["direction"] >= 0)
        if wasd_count == 0:
            return dict(name=folder.name, folder=safe_folder, non_wasd=True)
        hashed = _hash_session_frames(rows)
        if not hashed:
            return None
        wasd_after = sum(1 for r in hashed if r["direction"] >= 0)
        if wasd_after == 0:
            return dict(name=folder.name, folder=safe_folder, non_wasd=True)
        frame_hashes = {r["sha256"] for r in hashed}
        return dict(
            name=folder.name,
            folder=safe_folder,
            non_wasd=False,
            rows=hashed,
            hashes=frame_hashes,
            start_t=hashed[0]["t"],
            end_t=hashed[-1]["t"],
            frame_count=len(hashed),
            wasd_count=wasd_after,
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        loaded = list(pool.map(load_one, folders))

    stats = dict(
        total_session_folders=len(folders),
        non_wasd_sessions_skipped=0,
        excluded_v1_v2_sessions=0,
        excluded_v1_v2_frames=0,
        removed_duplicate_sessions=0,
        removed_duplicate_frames=0,
    )
    candidates = []
    for item in loaded:
        if item is None:
            continue
        if item["non_wasd"]:
            stats["non_wasd_sessions_skipped"] += 1
            continue
        if item["name"].casefold() in excluded_sessions or (item["hashes"] & excluded_hashes):
            stats["excluded_v1_v2_sessions"] += 1
            stats["excluded_v1_v2_frames"] += item["frame_count"]
            continue
        candidates.append(item)

    candidates.sort(key=lambda s: (s["start_t"], s["name"].casefold()))
    clean = []
    seen_hashes = set()
    for item in candidates:
        if item["hashes"] & seen_hashes:
            stats["removed_duplicate_sessions"] += 1
            stats["removed_duplicate_frames"] += item["frame_count"]
            continue
        seen_hashes.update(item["hashes"])
        clean.append(item)
    return clean, stats


def _scan_frozen_dir(base, names):
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(n, str) and n for n in names)
        or len({n.casefold() for n in names}) != len(names)
    ):
        raise ValueError("Invalid frozen nav exam sessions")
    files = {}
    frames = 0
    wasd_frames = 0
    for name in names:
        folder = _child(base, name)
        manifest = _child(folder, "manifest.jsonl")
        raw_manifest = manifest.read_bytes()
        rel_m = manifest.relative_to(base).as_posix()
        files[rel_m] = _digest(raw_manifest)
        lines = raw_manifest.splitlines()
        if not lines:
            raise ValueError("Empty frozen nav exam session")
        frames_dir = _child(folder, "frames")
        for line in lines:
            row = json.loads(line)
            parts = row["frame"].replace("\\", "/").split("/")
            if len(parts) != 2 or parts[0] != "frames" or not parts[1].lower().endswith(".jpg"):
                raise ValueError("Invalid frozen nav exam row")
            img_path = _child(frames_dir, parts[1])
            rel_i = img_path.relative_to(base).as_posix()
            if rel_i not in files:
                files[rel_i] = _digest(img_path.read_bytes())
            frames += 1
            if direction_from_actions(row.get("actions", [])) >= 0:
                wasd_frames += 1
    index = dict(
        version=1,
        sessions=names,
        frames=frames,
        wasd_frames=wasd_frames,
        files=files,
    )
    index["exam_id"] = _digest(_encode_compact_json(index))
    return index


def _freeze_nav_exam(exam_dir, exam_sessions):
    names = [s["name"] for s in exam_sessions]
    with tempfile.TemporaryDirectory(dir=exam_dir.parent) as tmp:
        stage = Path(tmp) / "nav_exam"
        dest_base = stage / "sessions"
        dest_base.mkdir(parents=True)
        for sess in exam_sessions:
            s_dir = dest_base / sess["name"]
            f_dir = s_dir / "frames"
            f_dir.mkdir(parents=True)
            manifest_lines = []
            written_frames = set()
            for row in sess["rows"]:
                raw = row["path"].read_bytes()
                if _digest(raw) != row["sha256"]:
                    raise ValueError("Source frame changed during exam freeze")
                if row["frame"] not in written_frames:
                    (s_dir / row["frame"]).write_bytes(raw)
                    written_frames.add(row["frame"])
                entry = dict(
                    t=row["t"],
                    frame=row["frame"],
                    actions=row["actions"],
                    segment=row["segment"],
                )
                if (
                    isinstance(row["cursor"], list)
                    and len(row["cursor"]) == 2
                    and all(type(x) in (int, float) and math.isfinite(float(x)) for x in row["cursor"])
                ):
                    entry["cursor"] = row["cursor"]
                manifest_lines.append(_encode_compact_json(entry))
            (s_dir / "manifest.jsonl").write_bytes(b"\n".join(manifest_lines) + b"\n")
        index = _scan_frozen_dir(dest_base, names)
        (stage / "index.json").write_bytes(_encode_json(index))
        stage.rename(exam_dir)
    return index


def _load_frozen_nav_exam(exam_dir):
    index_path = _child(exam_dir, "index.json")
    if not index_path.is_file():
        raise ValueError("Missing frozen nav exam index")
    index = json.loads(index_path.read_bytes())
    sessions_base = _child(exam_dir, "sessions")
    names = index.get("sessions")
    expected = _scan_frozen_dir(sessions_base, names)
    if expected != index:
        raise ValueError("Frozen nav exam checksum mismatch")
    actual_dirs = sorted(p.name for p in sessions_base.iterdir() if p.is_dir())
    if sorted(names) != actual_dirs:
        raise ValueError("Unexpected directories in frozen nav exam")
    loaded = []
    for name in names:
        folder = _child(sessions_base, name)
        rows = _hash_session_frames(_read_manifest_rows(folder))
        loaded.append(
            dict(
                name=name,
                folder=folder,
                rows=rows,
                hashes={r["sha256"] for r in rows},
                start_t=rows[0]["t"],
                end_t=rows[-1]["t"],
                frame_count=len(rows),
                wasd_count=sum(1 for r in rows if r["direction"] >= 0),
            )
        )
    return index, loaded


def _split_complete_sessions(clean_sessions, *, need_exam):
    n = len(clean_sessions)
    if need_exam:
        if n < 2:
            raise ValueError("Need at least 2 disjoint WASD sessions to split train and exam")
        total_wasd = sum(s["wasd_count"] for s in clean_sessions)
        exam_target = max(1, round(total_wasd * 0.18))
        exam_acc = 0
        exam_cut = n - 1
        while exam_cut > 1 and exam_acc + clean_sessions[exam_cut]["wasd_count"] <= exam_target:
            exam_acc += clean_sessions[exam_cut]["wasd_count"]
            exam_cut -= 1
        if exam_acc == 0:
            exam_cut = n - 1
        else:
            exam_cut += 1
        if exam_cut >= n:
            exam_cut = n - 1
        if exam_cut < 1:
            exam_cut = 1
        remaining = clean_sessions[:exam_cut]
        exam_sessions = clean_sessions[exam_cut:]
    else:
        if n < 1:
            raise ValueError("Need at least 1 disjoint training session outside frozen nav exam")
        remaining = clean_sessions
        exam_sessions = []

    if len(remaining) < 2:
        return remaining, [], exam_sessions

    rem_wasd = sum(s["wasd_count"] for s in remaining)
    tuning_target = max(1, round(rem_wasd * 0.15))
    tun_acc = 0
    tun_cut = len(remaining) - 1
    while tun_cut > 1 and tun_acc + remaining[tun_cut]["wasd_count"] <= tuning_target:
        tun_acc += remaining[tun_cut]["wasd_count"]
        tun_cut -= 1
    if tun_acc == 0:
        tun_cut = len(remaining) - 1
    else:
        tun_cut += 1
    if tun_cut >= len(remaining):
        tun_cut = len(remaining) - 1
    if tun_cut < 1:
        tun_cut = 1
    return remaining[:tun_cut], remaining[tun_cut:], exam_sessions


def _encode_frame(raw_bytes):
    buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        return None
    if bgr.shape[:2] != (576, 960):
        bgr = cv2.resize(bgr, (960, 576), interpolation=cv2.INTER_AREA)
    bgr[245:, :435] = 0
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb_small = cv2.resize(rgb, (_FRAME_W, _FRAME_H), interpolation=cv2.INTER_AREA)
    cyan = np.clip(
        bgr[:, :, 0].astype(np.int16) - bgr[:, :, 2].astype(np.int16),
        0,
        255,
    ).astype(np.uint8)
    cyan_mid = cv2.resize(cyan, (_FRAME_W * 4, _FRAME_H * 4), interpolation=cv2.INTER_LINEAR)
    cyan_pool = cyan_mid.reshape(_FRAME_H, 4, _FRAME_W, 4).max(axis=(1, 3))
    stacked = np.empty((4, _FRAME_H, _FRAME_W), dtype=np.uint8)
    stacked[:3] = np.transpose(rgb_small, (2, 0, 1))
    stacked[3] = cyan_pool
    return stacked


def _build_spans(sessions, workers, *, blocked_pixel_hashes=None, collect_pixel_hashes=None):
    all_rows = []
    for s_idx, sess in enumerate(sessions):
        for r_idx, row in enumerate(sess["rows"]):
            all_rows.append((s_idx, r_idx, row["path"]))

    def decode_one(item):
        s_idx, r_idx, path = item
        try:
            raw = path.read_bytes()
        except OSError:
            return s_idx, r_idx, None, None
        encoded = _encode_frame(raw)
        if encoded is None:
            return s_idx, r_idx, None, None
        px_hash = _digest(encoded.tobytes())
        return s_idx, r_idx, encoded, px_hash

    decoded_by_session = [{} for _ in sessions]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for s_idx, r_idx, encoded, px_hash in pool.map(decode_one, all_rows):
            if encoded is not None:
                decoded_by_session[s_idx][r_idx] = (encoded, px_hash)

    spans = []
    dropped_pixel_dups = 0
    for s_idx, sess in enumerate(sessions):
        dec = decoded_by_session[s_idx]
        cur_frames = []
        cur_dirs = []
        cur_turns = []
        cur_starts = []
        cur_prev = []
        prev_t = None
        prev_seg = None
        prev_dir = -1

        def flush():
            nonlocal cur_frames, cur_dirs, cur_turns, cur_starts, cur_prev
            if cur_frames:
                spans.append(
                    dict(
                        session=sess["name"],
                        frames=np.stack(cur_frames, axis=0),
                        directions=np.asarray(cur_dirs, dtype=np.int64),
                        is_turn=np.asarray(cur_turns, dtype=np.bool_),
                        is_start=np.asarray(cur_starts, dtype=np.bool_),
                        prev_dir=np.asarray(cur_prev, dtype=np.int64),
                    )
                )
            cur_frames, cur_dirs, cur_turns, cur_starts, cur_prev = [], [], [], [], []

        for r_idx, row in enumerate(sess["rows"]):
            pair = dec.get(r_idx)
            if pair is None:
                flush()
                prev_t = None
                prev_seg = None
                prev_dir = -1
                continue
            encoded, px_hash = pair
            if blocked_pixel_hashes is not None and px_hash in blocked_pixel_hashes:
                dropped_pixel_dups += 1
                flush()
                prev_t = None
                prev_seg = None
                prev_dir = -1
                continue
            if collect_pixel_hashes is not None:
                collect_pixel_hashes.add(px_hash)
            t = row["t"]
            seg = row["segment"]
            d = row["direction"]
            if (
                prev_t is not None
                and (seg != prev_seg or t < prev_t or t - prev_t > _SPAN_GAP_SECONDS)
            ):
                flush()
                prev_dir = -1
            is_turn = bool(d >= 0 and prev_dir >= 0 and d != prev_dir)
            is_start = bool(d >= 0 and prev_dir < 0)
            cur_frames.append(encoded)
            cur_dirs.append(d)
            cur_turns.append(is_turn)
            cur_starts.append(is_start)
            cur_prev.append(prev_dir)
            prev_t = t
            prev_seg = seg
            prev_dir = d if d >= 0 else -1
        flush()
    return spans, dropped_pixel_dups


class CompactNavNet(nn.Module):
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

    def forward(
        self,
        x,
        state=None,
        *,
        prev_frame=None,
        static_only=False,
        motion_drop_prob=0.0,
    ):
        bsz, seq_len, channels, height, width = x.shape
        if static_only:
            dx = torch.zeros_like(x)
        else:
            dx = torch.zeros_like(x)
            if seq_len > 1:
                dx[:, 1:] = x[:, 1:] - x[:, :-1]
            if prev_frame is not None:
                dx[:, 0] = x[:, 0] - prev_frame
            if self.training and motion_drop_prob > 0.0:
                keep = (torch.rand((bsz, 1, 1, 1, 1), device=x.device) >= motion_drop_prob).to(x.dtype)
                dx = dx * keep
        combined = torch.cat((x, dx), dim=2).reshape(bsz * seq_len, channels * 2, height, width)
        emb = self.backbone(combined).reshape(bsz, seq_len, -1)
        if static_only:
            temporal, next_state = self.gru(emb.reshape(bsz * seq_len, 1, -1), None)
            temporal = temporal.reshape(bsz, seq_len, -1)
            next_state = None
        else:
            temporal, next_state = self.gru(emb, state)
        fused = torch.cat((emb, temporal), dim=-1)
        return self.dir_head(fused), self.move_head(fused).squeeze(-1), next_state


def _resolve_device(request):
    req = str(request or "cuda").strip().lower()
    if req.startswith("cuda"):
        if torch.cuda.is_available():
            dev = torch.device(req)
            try:
                free_bytes = torch.cuda.mem_get_info(dev)[0]
                if free_bytes >= 300 * 1024 * 1024:
                    return dev
            except RuntimeError:
                return dev
        return torch.device("cpu")
    return torch.device("cpu")


def _make_chunks(spans, chunk_len=_CHUNK_LEN):
    chunks = []
    for s_idx, span in enumerate(spans):
        n = len(span["directions"])
        for start in range(0, n, chunk_len):
            end = min(n, start + chunk_len)
            chunks.append((s_idx, start, end))
    return chunks


def _collate_chunks(spans, chunk_specs, chunk_len=_CHUNK_LEN):
    bsz = len(chunk_specs)
    x = np.zeros((bsz, chunk_len, 4, _FRAME_H, _FRAME_W), dtype=np.uint8)
    dirs = np.full((bsz, chunk_len), -2, dtype=np.int64)
    turns = np.zeros((bsz, chunk_len), dtype=np.bool_)
    starts = np.zeros((bsz, chunk_len), dtype=np.bool_)
    valid = np.zeros((bsz, chunk_len), dtype=np.bool_)
    for i, (s_idx, start, end) in enumerate(chunk_specs):
        length = end - start
        span = spans[s_idx]
        x[i, :length] = span["frames"][start:end]
        dirs[i, :length] = span["directions"][start:end]
        turns[i, :length] = span["is_turn"][start:end]
        starts[i, :length] = span["is_start"][start:end]
        valid[i, :length] = True
    return (
        torch.from_numpy(x),
        torch.from_numpy(dirs),
        torch.from_numpy(turns),
        torch.from_numpy(starts),
        torch.from_numpy(valid),
    )


def _angular_step_errors(pred, truth):
    return [abs((int(a) - int(b) + 4) % 8 - 4) for a, b in zip(pred, truth)]


def _score_directions(pred, truth):
    if not truth:
        return dict(
            n=0,
            exact_accuracy=None,
            within45_accuracy=None,
            mean_angular_error_deg=None,
            macro_f1=None,
        )
    steps = _angular_step_errors(pred, truth)
    n = len(steps)
    exact = sum(1 for d in steps if d == 0) / n
    within45 = sum(1 for d in steps if d <= 1) / n
    mean_deg = (sum(steps) * 45.0) / n
    f1s = []
    for cls in range(8):
        tp = sum(1 for p, t in zip(pred, truth) if p == cls and t == cls)
        fp = sum(1 for p, t in zip(pred, truth) if p == cls and t != cls)
        fn = sum(1 for p, t in zip(pred, truth) if p != cls and t == cls)
        if tp + fn == 0:
            continue
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom else 0.0)
    macro_f1 = (sum(f1s) / len(f1s)) if f1s else None
    return dict(
        n=n,
        exact_accuracy=round(exact, 4),
        within45_accuracy=round(within45, 4),
        mean_angular_error_deg=round(mean_deg, 2),
        macro_f1=round(macro_f1, 4) if macro_f1 is not None else None,
    )


def _per_direction_accuracy(pred, truth):
    out = {}
    for cls, name in enumerate(DIRECTIONS):
        idx = [i for i, t in enumerate(truth) if t == cls]
        if not idx:
            out[name] = dict(n=0, exact_accuracy=None, within45_accuracy=None)
            continue
        p_sub = [pred[i] for i in idx]
        t_sub = [truth[i] for i in idx]
        steps = _angular_step_errors(p_sub, t_sub)
        out[name] = dict(
            n=len(idx),
            exact_accuracy=round(sum(1 for d in steps if d == 0) / len(idx), 4),
            within45_accuracy=round(sum(1 for d in steps if d <= 1) / len(idx), 4),
        )
    return out


def _score_moving_detection(pred_moving, truth_dirs):
    valid_pairs = [(bool(p), int(t) >= 0) for p, t in zip(pred_moving, truth_dirs) if int(t) >= -1]
    if not valid_pairs:
        return dict(n=0, moving_frames=0, idle_frames=0, accuracy=None, precision=None, recall=None, f1=None)
    n = len(valid_pairs)
    tp = sum(1 for p, t in valid_pairs if p and t)
    fp = sum(1 for p, t in valid_pairs if p and not t)
    fn = sum(1 for p, t in valid_pairs if (not p) and t)
    tn = n - tp - fp - fn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return dict(
        n=n,
        moving_frames=tp + fn,
        idle_frames=tn + fp,
        accuracy=round((tp + tn) / n, 4),
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
    )


@torch.inference_mode()
def _predict_spans(model, spans, device, *, static_only=False):
    model.eval()
    all_dir_pred = []
    all_move_pred = []
    all_truth = []
    all_turns = []
    all_starts = []
    all_prev = []
    step_chunk = 64
    for span in spans:
        frames = span["frames"]
        n = len(frames)
        state = None
        prev_frame = None
        for start in range(0, n, step_chunk):
            end = min(n, start + step_chunk)
            x = torch.from_numpy(frames[start:end]).unsqueeze(0).to(device, dtype=torch.float32) / 255.0
            dir_logits, move_logits, state = model(
                x,
                state if not static_only else None,
                prev_frame=prev_frame if not static_only else None,
                static_only=static_only,
            )
            prev_frame = x[:, -1]
            all_dir_pred.extend(dir_logits[0].argmax(dim=-1).cpu().tolist())
            all_move_pred.extend((move_logits[0] >= 0.0).cpu().tolist())
        all_truth.extend(span["directions"].tolist())
        all_turns.extend(span["is_turn"].tolist())
        all_starts.extend(span["is_start"].tolist())
        all_prev.extend(span["prev_dir"].tolist())
    return dict(
        dir_pred=all_dir_pred,
        move_pred=all_move_pred,
        truth=all_truth,
        is_turn=all_turns,
        is_start=all_starts,
        prev_dir=all_prev,
    )


def _evaluate_predictions(preds):
    moving_idx = [i for i, t in enumerate(preds["truth"]) if t >= 0]
    turn_idx = [i for i in moving_idx if preds["is_turn"][i]]
    start_idx = [i for i in moving_idx if preds["is_start"][i]]

    def subset(indices):
        p = [preds["dir_pred"][i] for i in indices]
        t = [preds["truth"][i] for i in indices]
        return _score_directions(p, t)

    all_moving = subset(moving_idx)
    all_moving["per_direction"] = _per_direction_accuracy(
        [preds["dir_pred"][i] for i in moving_idx],
        [preds["truth"][i] for i in moving_idx],
    )
    return dict(
        all_moving=all_moving,
        turn_frames=subset(turn_idx),
        start_frames=subset(start_idx),
        moving_detection=_score_moving_detection(preds["move_pred"], preds["truth"]),
    )


def _evaluate_baselines(preds, majority_dir):
    moving_idx = [i for i, t in enumerate(preds["truth"]) if t >= 0]
    turn_idx = [i for i in moving_idx if preds["is_turn"][i]]
    start_idx = [i for i in moving_idx if preds["is_start"][i]]

    def score_const(indices, value):
        return _score_directions([value] * len(indices), [preds["truth"][i] for i in indices])

    def score_oracle_prev(indices):
        p = [
            preds["prev_dir"][i] if preds["prev_dir"][i] >= 0 else majority_dir
            for i in indices
        ]
        t = [preds["truth"][i] for i in indices]
        return _score_directions(p, t)

    maj_all = score_const(moving_idx, majority_dir)
    oracle_all = score_oracle_prev(moving_idx)
    return dict(
        majority_direction=dict(
            direction=DIRECTIONS[majority_dir],
            **maj_all,
            turn_frames=score_const(turn_idx, majority_dir),
            start_frames=score_const(start_idx, majority_dir),
        ),
        uniform_random=dict(
            n=len(moving_idx),
            exact_accuracy=0.125,
            within45_accuracy=0.375,
            mean_angular_error_deg=90.0,
            macro_f1=0.125,
        ),
        oracle_previous_direction=dict(
            oracle_uses_ground_truth_prev_action=True,
            **oracle_all,
            turn_frames=score_oracle_prev(turn_idx),
            start_frames=score_oracle_prev(start_idx),
        ),
        always_moving=_score_moving_detection([True] * len(preds["truth"]), preds["truth"]),
    )


def _train_model(train_spans, tuning_spans, device, *, epochs, batch_size, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = CompactNavNet().to(device)
    dir_counts = Counter(
        int(d) for span in train_spans for d in span["directions"].tolist() if d >= 0
    )
    if not dir_counts:
        raise ValueError("No valid WASD direction labels in training split")
    majority_dir = dir_counts.most_common(1)[0][0]
    present = [c for c in dir_counts.values() if c > 0]
    median_cnt = sorted(present)[len(present) // 2]
    class_weights = torch.tensor(
        [
            min(2.5, max(0.5, (median_cnt / max(1, dir_counts.get(c, 0))) ** 0.35))
            for c in range(8)
        ],
        dtype=torch.float32,
        device=device,
    )
    unit_vecs = torch.tensor(_UNIT_VECTORS, dtype=torch.float32, device=device)

    move_pos = sum(int((span["directions"] >= 0).sum()) for span in train_spans)
    move_neg = sum(int((span["directions"] == -1).sum()) for span in train_spans)
    use_move_head = move_pos > 0 and move_neg > 0
    move_pos_weight = (
        torch.tensor([min(4.0, max(0.25, move_neg / max(1, move_pos)))], device=device)
        if use_move_head
        else None
    )

    chunks = _make_chunks(train_spans, _CHUNK_LEN)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    ce_loss = nn.CrossEntropyLoss(weight=class_weights, reduction="none")

    best_state = None
    best_rank = None
    best_epoch = epochs
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(chunks)))
        random.shuffle(order)
        loss_sum = 0.0
        steps = 0
        for start in range(0, len(order), batch_size):
            batch_specs = [chunks[i] for i in order[start : start + batch_size]]
            x_u8, dirs, turns, starts, valid = _collate_chunks(train_spans, batch_specs, _CHUNK_LEN)
            x = x_u8.to(device, dtype=torch.float32, non_blocking=True) / 255.0
            dirs = dirs.to(device, non_blocking=True)
            turns = turns.to(device, non_blocking=True)
            starts = starts.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            dir_logits, move_logits, _ = model(x, motion_drop_prob=0.25)
            dir_mask = valid & (dirs >= 0)
            if dir_mask.any():
                logits_flat = dir_logits[dir_mask]
                targets_flat = dirs[dir_mask]
                sample_w = torch.where(
                    turns[dir_mask] | starts[dir_mask],
                    torch.tensor(2.5, device=device, dtype=logits_flat.dtype),
                    torch.tensor(1.0, device=device, dtype=logits_flat.dtype),
                )
                ce = (ce_loss(logits_flat, targets_flat) * sample_w).sum() / sample_w.sum().clamp_min(1.0)
                probs = torch.softmax(logits_flat, dim=-1)
                pred_vec = probs @ unit_vecs
                true_vec = unit_vecs[targets_flat]
                ang_loss = ((1.0 - (pred_vec * true_vec).sum(dim=-1)) * sample_w).sum() / sample_w.sum().clamp_min(1.0)
                loss = ce + 0.25 * ang_loss
            else:
                loss = dir_logits.sum() * 0.0
            if use_move_head:
                move_mask = valid & (dirs >= -1)
                if move_mask.any():
                    move_targets = (dirs[move_mask] >= 0).float()
                    bce = nn.functional.binary_cross_entropy_with_logits(
                        move_logits[move_mask],
                        move_targets,
                        pos_weight=move_pos_weight,
                    )
                    loss = loss + 0.35 * bce
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_sum += float(loss.detach().cpu().item())
            steps += 1
        scheduler.step()
        train_loss = loss_sum / max(1, steps)
        entry = dict(epoch=epoch, train_loss=round(train_loss, 4))
        if tuning_spans:
            tun_preds = _predict_spans(model, tuning_spans, device, static_only=False)
            tun_eval = _evaluate_predictions(tun_preds)
            w45 = tun_eval["all_moving"]["within45_accuracy"] or 0.0
            exact = tun_eval["all_moving"]["exact_accuracy"] or 0.0
            turn_w45 = tun_eval["turn_frames"]["within45_accuracy"]
            turn_score = turn_w45 if turn_w45 is not None else w45
            rank = 0.5 * w45 + 0.3 * exact + 0.2 * turn_score
            entry.update(
                tuning_exact=tun_eval["all_moving"]["exact_accuracy"],
                tuning_within45=tun_eval["all_moving"]["within45_accuracy"],
                tuning_turn_within45=turn_w45,
                tuning_rank=round(rank, 4),
            )
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            rank = -train_loss
            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(entry)

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    param_count = sum(p.numel() for p in model.parameters())
    return model, dict(
        majority_dir=majority_dir,
        best_epoch=best_epoch,
        epochs=epochs,
        param_count=param_count,
        selection_criterion="tuning_sessions_within45_exact_turn" if tuning_spans else "train_loss_fallback",
        epoch_history=history,
    )


def _auto_play_root(root, play_root):
    if play_root is not None:
        return Path(play_root)
    local_app = os.environ.get("LOCALAPPDATA")
    app_data = os.environ.get("APPDATA")
    if not local_app or not app_data:
        return None
    try:
        poe_local = (Path(local_app) / "Poe2Guide").resolve()
        if Path(root).resolve().is_relative_to(poe_local):
            return Path(app_data) / "Poe2Guide" / "play"
    except (OSError, ValueError):
        return None
    return None


def _inspect_play_evidence(play_dir):
    if play_dir is None:
        return dict(
            available=False,
            play_root=None,
            agent_zone_transitions=0,
            session_zone_transitions=0,
            flight_recorder_clips=0,
            click_move_samples_with_atlas=0,
            linked_training_area_transitions=0,
            zone_transition_examples=[],
            reason="No APPDATA play evidence directory inspected for this root.",
        )
    try:
        if not play_dir.is_dir():
            return dict(
                available=False,
                play_root=str(play_dir),
                agent_zone_transitions=0,
                session_zone_transitions=0,
                flight_recorder_clips=0,
                click_move_samples_with_atlas=0,
                linked_training_area_transitions=0,
                zone_transition_examples=[],
                reason="Play evidence directory does not exist.",
            )
        agent_rows = []
        atlas_moves = 0
        for path in sorted(play_dir.glob("agent.jsonl*")):
            if path.is_symlink() or not path.is_file():
                continue
            for line in path.read_bytes().splitlines():
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(row, dict):
                    continue
                if (
                    row.get("event") == "input"
                    and row.get("action") == "move"
                    and isinstance(row.get("atlas"), list)
                    and len(row["atlas"]) == 2
                ):
                    atlas_moves += 1
                zone = row.get("zone")
                ts_raw = row.get("time")
                if isinstance(zone, str) and zone and isinstance(ts_raw, str):
                    try:
                        ts = datetime.fromisoformat(ts_raw).timestamp()
                    except ValueError:
                        continue
                    agent_rows.append((ts, ts_raw, zone))
        agent_rows.sort(key=lambda item: item[0])
        agent_transitions = []
        for idx in range(1, len(agent_rows)):
            if agent_rows[idx][2] != agent_rows[idx - 1][2]:
                agent_transitions.append(
                    dict(
                        from_zone=agent_rows[idx - 1][2],
                        to_zone=agent_rows[idx][2],
                        time=agent_rows[idx][1],
                    )
                )

        session_rows = []
        for path in sorted(play_dir.glob("session.jsonl*")):
            if path.is_symlink() or not path.is_file():
                continue
            for line in path.read_bytes().splitlines():
                try:
                    row = json.loads(line)
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(row, dict):
                    continue
                zone = row.get("zone")
                ts_raw = row.get("time")
                if isinstance(zone, str) and zone and isinstance(ts_raw, str):
                    try:
                        ts = datetime.fromisoformat(ts_raw).timestamp()
                    except ValueError:
                        continue
                    session_rows.append((ts, ts_raw, zone))
        session_rows.sort(key=lambda item: item[0])
        session_transitions = []
        for idx in range(1, len(session_rows)):
            if session_rows[idx][2] != session_rows[idx - 1][2]:
                session_transitions.append(
                    dict(
                        from_zone=session_rows[idx - 1][2],
                        to_zone=session_rows[idx][2],
                        time=session_rows[idx][1],
                    )
                )

        fr_dir = play_dir / "flight_recorder"
        clips = 0
        if fr_dir.is_dir() and not fr_dir.is_symlink():
            clips = sum(
                1
                for p in fr_dir.iterdir()
                if p.is_dir() and not p.is_symlink() and (p / "frames.jsonl").is_file()
            )

        return dict(
            available=True,
            play_root=str(play_dir),
            agent_zone_transitions=len(agent_transitions),
            session_zone_transitions=len(session_transitions),
            flight_recorder_clips=clips,
            click_move_samples_with_atlas=atlas_moves,
            linked_training_area_transitions=0,
            zone_transition_examples=(agent_transitions + session_transitions)[:10],
            reason=(
                "Play logs are decoupled from offline WASD training/sessions manifests "
                "(no per-frame zone/atlas/route-completion labels exist in training/sessions), "
                "so area-transition or route-completion success cannot be proven offline."
            ),
        )
    except OSError as exc:
        return dict(
            available=False,
            play_root=str(play_dir),
            agent_zone_transitions=0,
            session_zone_transitions=0,
            flight_recorder_clips=0,
            click_move_samples_with_atlas=0,
            linked_training_area_transitions=0,
            zone_transition_examples=[],
            reason=f"Unable to read play evidence directory: {type(exc).__name__}",
        )


def run(
    root: Path,
    out: Path,
    device: str = "cuda",
    *,
    epochs: int = 16,
    batch_size: int = 16,
    seed: int = 42,
    play_root: Path | None = None,
) -> dict:
    started = time.time()
    root_path = Path(root).resolve(strict=True)
    out_path = Path(out).resolve()
    if out_path == root_path or out_path.is_relative_to(root_path):
        raise ValueError("Output directory must be outside training root")
    out_path.mkdir(parents=True, exist_ok=True)

    workers = min(8, os.cpu_count() or 4)
    v1_v2_hashes, v1_v2_sessions = _existing_fixed_exclusions(root_path)
    exam_dir = _child(out_path, "nav_exam")

    frozen_index = None
    frozen_sessions = None
    exam_hashes = set()
    exam_session_names = set()
    if exam_dir.exists():
        frozen_index, frozen_sessions = _load_frozen_nav_exam(exam_dir)
        exam_hashes = {
            v for k, v in frozen_index["files"].items() if k.lower().endswith(".jpg")
        }
        exam_session_names = {s["name"].casefold() for s in frozen_sessions}
        if exam_hashes & v1_v2_hashes:
            raise ValueError("Frozen nav exam overlaps vision_exam or vision_exam_v2")

    clean_sessions, scan_stats = _scan_wasd_sessions(
        root_path,
        v1_v2_hashes | exam_hashes,
        v1_v2_sessions | exam_session_names,
        workers,
    )

    if frozen_sessions is None:
        train_sessions, tuning_sessions, exam_sessions = _split_complete_sessions(
            clean_sessions,
            need_exam=True,
        )
        frozen_index = _freeze_nav_exam(exam_dir, exam_sessions)
        frozen_index, frozen_sessions = _load_frozen_nav_exam(exam_dir)
        exam_hashes = {
            v for k, v in frozen_index["files"].items() if k.lower().endswith(".jpg")
        }
        exam_session_names = {s["name"].casefold() for s in frozen_sessions}
    else:
        train_sessions, tuning_sessions, _ = _split_complete_sessions(
            clean_sessions,
            need_exam=False,
        )

    train_names = {s["name"].casefold() for s in train_sessions}
    tuning_names = {s["name"].casefold() for s in tuning_sessions}
    if (
        (train_names & exam_session_names)
        or (train_names & tuning_names)
        or (tuning_names & exam_session_names)
        or ((train_names | tuning_names | exam_session_names) & v1_v2_sessions)
    ):
        raise ValueError("Session overlap detected across splits or fixed exams")

    train_hashes = set().union(*(s["hashes"] for s in train_sessions)) if train_sessions else set()
    tuning_hashes = set().union(*(s["hashes"] for s in tuning_sessions)) if tuning_sessions else set()
    if (
        (train_hashes & exam_hashes)
        or (train_hashes & tuning_hashes)
        or (tuning_hashes & exam_hashes)
        or ((train_hashes | tuning_hashes | exam_hashes) & v1_v2_hashes)
    ):
        raise ValueError("Frame hash overlap detected across splits or fixed exams")

    exam_pixel_hashes = set()
    exam_spans, _ = _build_spans(
        frozen_sessions,
        workers,
        collect_pixel_hashes=exam_pixel_hashes,
    )
    tuning_pixel_hashes = set()
    tuning_spans, tuning_pixel_dups = _build_spans(
        tuning_sessions,
        workers,
        blocked_pixel_hashes=exam_pixel_hashes,
        collect_pixel_hashes=tuning_pixel_hashes,
    )
    train_spans, train_pixel_dups = _build_spans(
        train_sessions,
        workers,
        blocked_pixel_hashes=exam_pixel_hashes | tuning_pixel_hashes,
    )
    if not train_spans or not exam_spans:
        raise ValueError("Insufficient valid decoded spans after deduplication")

    resolved_device = _resolve_device(device)
    model, train_info = _train_model(
        train_spans,
        tuning_spans,
        resolved_device,
        epochs=int(epochs),
        batch_size=int(batch_size),
        seed=int(seed),
    )

    exam_preds = _predict_spans(model, exam_spans, resolved_device, static_only=False)
    exam_static_preds = _predict_spans(model, exam_spans, resolved_device, static_only=True)
    heldout_eval = _evaluate_predictions(exam_preds)
    static_eval = _evaluate_predictions(exam_static_preds)
    heldout_eval["static_visual_only"] = static_eval["all_moving"]
    baselines = _evaluate_baselines(exam_preds, train_info["majority_dir"])

    tuning_eval = None
    if tuning_spans:
        tun_preds = _predict_spans(model, tuning_spans, resolved_device, static_only=False)
        tuning_eval = _evaluate_predictions(tun_preds)

    play_evidence = _inspect_play_evidence(_auto_play_root(root_path, play_root))

    model_path = _child(out_path, "model.pt")
    checkpoint = dict(
        architecture="CompactNavNet",
        version=1,
        directions=list(DIRECTIONS),
        input_shape=[4, _FRAME_H, _FRAME_W],
        exam_id=frozen_index["exam_id"],
        majority_direction=DIRECTIONS[train_info["majority_dir"]],
        state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
    )
    _save_torch_atomic(model_path, checkpoint)
    model_sha256 = _digest(model_path.read_bytes())

    duration_s = round(time.time() - started, 2)
    summary = dict(
        status="evaluated",
        offline_only=True,
        device_requested=str(device),
        device_used=str(resolved_device),
        cuda_available=bool(torch.cuda.is_available()),
        duration_seconds=duration_s,
        exam_id=frozen_index["exam_id"],
        model_path=str(model_path),
        model_sha256=model_sha256,
        architecture=dict(
            name="CompactNavNet",
            input_channels=4,
            temporal_delta_channels=4,
            frame_size=[_FRAME_W, _FRAME_H],
            param_count=train_info["param_count"],
        ),
        exclusions=dict(
            v1_v2_excluded_hashes=len(v1_v2_hashes),
            v1_v2_excluded_sessions_known=len(v1_v2_sessions),
            excluded_v1_v2_sessions=scan_stats["excluded_v1_v2_sessions"],
            excluded_v1_v2_frames=scan_stats["excluded_v1_v2_frames"],
            removed_duplicate_sessions=scan_stats["removed_duplicate_sessions"],
            removed_duplicate_frames=scan_stats["removed_duplicate_frames"],
            removed_cross_split_pixel_duplicates=train_pixel_dups + tuning_pixel_dups,
            non_wasd_sessions_skipped=scan_stats["non_wasd_sessions_skipped"],
        ),
        splits=dict(
            disjoint_by_complete_sessions=True,
            disjoint_frame_hashes_verified=True,
            train_session_count=len(train_sessions),
            tuning_session_count=len(tuning_sessions),
            exam_session_count=len(frozen_sessions),
            train_frames=sum(len(s["directions"]) for s in train_spans),
            train_wasd_frames=sum(int((s["directions"] >= 0).sum()) for s in train_spans),
            tuning_frames=sum(len(s["directions"]) for s in tuning_spans),
            tuning_wasd_frames=sum(int((s["directions"] >= 0).sum()) for s in tuning_spans),
            exam_frames=sum(len(s["directions"]) for s in exam_spans),
            exam_wasd_frames=sum(int((s["directions"] >= 0).sum()) for s in exam_spans),
            train_sessions=[s["name"] for s in train_sessions],
            tuning_sessions=[s["name"] for s in tuning_sessions],
            exam_sessions=[s["name"] for s in frozen_sessions],
        ),
        training=dict(
            epochs=train_info["epochs"],
            best_epoch=train_info["best_epoch"],
            batch_size=int(batch_size),
            chunk_length=_CHUNK_LEN,
            seed=int(seed),
            selection_criterion=train_info["selection_criterion"],
            epoch_history=train_info["epoch_history"],
        ),
        baselines=baselines,
        heldout=heldout_eval,
        tuning=tuning_eval,
        play_evidence=play_evidence,
        task_success=dict(
            offline_imitation_only=True,
            conflates_imitation_with_task_success=False,
            actual_area_transition_success=dict(
                proven=False,
                rate=None,
                reason=(
                    "Offline WASD recordings contain no verified area-transition labels or "
                    "closed-loop game execution; direction imitation does not prove area transitions."
                ),
            ),
            actual_route_success=dict(
                proven=False,
                rate=None,
                reason=(
                    "Offline frame-level direction imitation does not execute closed-loop "
                    "navigation or verify obstacle avoidance and route completion."
                ),
            ),
        ),
    )

    eval_path = _child(out_path, "evaluation.json")
    _write_bytes_atomic(eval_path, _encode_json(summary))

    history_path = _child(out_path, "results.jsonl")
    history_row = dict(
        time=time.time(),
        exam_id=summary["exam_id"],
        model_sha256=model_sha256,
        device_used=summary["device_used"],
        heldout_exact=heldout_eval["all_moving"]["exact_accuracy"],
        heldout_within45=heldout_eval["all_moving"]["within45_accuracy"],
        heldout_mean_deg=heldout_eval["all_moving"]["mean_angular_error_deg"],
        heldout_turn_exact=heldout_eval["turn_frames"]["exact_accuracy"],
        heldout_turn_within45=heldout_eval["turn_frames"]["within45_accuracy"],
        heldout_static_within45=heldout_eval["static_visual_only"]["within45_accuracy"],
        baseline_majority_exact=baselines["majority_direction"]["exact_accuracy"],
        baseline_majority_within45=baselines["majority_direction"]["within45_accuracy"],
        actual_area_transition_proven=False,
        actual_route_success_proven=False,
    )
    with history_path.open("ab") as stream:
        stream.write(_encode_compact_json(history_row) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())

    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Offline local neural map navigation training and frozen exam evaluation."
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--play-root", type=Path, default=None)
    args = parser.parse_args()
    summary = run(
        args.root,
        args.out,
        args.device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        play_root=args.play_root,
    )
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
