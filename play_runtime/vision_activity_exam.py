from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import random
import re
import stat
import tempfile
import time
from typing import Any, Sequence

import cv2
import numpy as np
import torch
from torch import nn

SCHEMA_VERSION = 1
ARCHITECTURE_NAME = "ActivitySequenceNet"
IMG_W = 128
IMG_H = 72
SOURCE_W = 960
SOURCE_H = 576
WINDOW_LEN = 16
SPAN_GAP_SECONDS = 0.5
PRE_POST_CONTEXT_FRAMES = 3
MAX_MANIFEST_BYTES = 64 * 1024 * 1024
MAX_INDEX_BYTES = 16 * 1024 * 1024
MAX_RAM_FRAMES = 4096
DEFAULT_MAX_WINDOWS_PER_EPOCH = 512
UNCERTAIN_CONFIDENCE_THRESHOLD = 0.55

RECORDING_GROUPS = (
    "sessions",
    "ui_recordings",
    "activity_recordings",
    "town_recordings",
)

KNOWN_ACTIVITY_KINDS = (
    "inventory",
    "stash",
    "vendor",
    "passive",
    "skill",
    "quest",
    "map",
    "death",
    "transition",
    "field",
    "town",
    "hideout",
    "waypoint",
    "observation",
    "town_move",
    "waypoint_open",
    "waypoint_select",
    "area_transition",
)

INHERENTLY_ACTIVE_KINDS = frozenset(
    (
        "inventory",
        "stash",
        "inventory+stash",
        "vendor",
        "passive",
        "skill",
        "quest",
        "map",
        "death",
        "transition",
        "waypoint",
        "town_move",
        "waypoint_open",
        "waypoint_select",
        "area_transition",
        "loot_before",
        "loot_click",
        "loot_after",
        "field_move",
        "field_combat",
        "stationary_combat",
    )
)

AMBIENT_KINDS = frozenset(("field", "town", "hideout", "observation", "idle", ""))

ACTION_VOCAB = (
    "move_up",
    "move_down",
    "move_left",
    "move_right",
    "dodge",
    "mouse_left",
    "mouse_right",
    "mouse_middle",
    "mouse_x1",
    "mouse_x2",
    "skill_1",
    "skill_2",
    "skill_3",
    "skill_4",
    "skill_5",
    "skill_6",
    "skill_7",
    "skill_8",
    "ctrl",
)
ACTION_TO_IDX = {name: i for i, name in enumerate(ACTION_VOCAB)}

MOVE_ACTIONS = frozenset(("move_up", "move_down", "move_left", "move_right"))
COMBAT_ACTIONS = frozenset(
    (
        "dodge",
        "mouse_right",
        "mouse_middle",
        "mouse_x1",
        "mouse_x2",
        "skill_1",
        "skill_2",
        "skill_3",
        "skill_4",
        "skill_5",
        "skill_6",
        "skill_7",
        "skill_8",
        "skill_9",
        "skill_10",
        "skill_11",
        "skill_12",
    )
)
UI_BUTTONS = frozenset(("mouse_left", "mouse_right", "mouse_middle", "mouse_x1", "mouse_x2"))
ACTIVITY_TOKENS = frozenset(("cursor", "action", "scene", "context", "idle"))
ACTIVE_ACTIVITY_TOKENS = frozenset(("cursor", "action", "scene", "context"))

_ACTION_RE = re.compile(
    r"^(?:move_(?:up|down|left|right)|mouse_(?:left|right|middle|x1|x2)|dodge|skill_[0-9]{1,2})$"
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_TOKEN_RE = re.compile(r"^[a-z][a-z0-9_+-]{0,31}$")
_SENSITIVE_FOLDER_RE = re.compile(
    r"(?:^|[_\-\s])(?:chat|whisper|secret|password|passwd|token|credential|credentials|login|auth|unmasked|raw_chat|unsafe)(?:$|[_\-\s])",
    re.IGNORECASE,
)
_SENSITIVE_TEXT_RE = re.compile(
    r"(?:@[\w\-]{2,}|would\s+like\s+to\s+buy|wtb\b|wts\b|whisper|password|passwd|bearer\s+[a-z0-9]|secret[_\s:=]|token[_\s:=]|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|[\r\n\x00-\x1f])",
    re.IGNORECASE,
)

FORBIDDEN_ROW_KEYS = frozenset(
    (
        "chat",
        "chat_text",
        "chat_lines",
        "whisper",
        "message",
        "messages",
        "raw_text",
        "ocr_text",
        "freeform",
        "freeform_text",
        "prompt",
        "transcript",
        "password",
        "passwd",
        "token",
        "secret",
        "cookie",
        "email",
        "account",
        "account_name",
        "character_name",
        "player_name",
        "clipboard",
        "trade_whisper",
        "raw_log",
        "log_line",
        "raw_chat",
        "credentials",
        "auth",
    )
)

EXCLUSION_REASONS = {
    "pure_idle_sessions": "Entire recording had only pure idle frames with no actions, UI/event activity, or pre/post movement context.",
    "pure_idle_frames": "Frame was pure idle outside any movement, combat, UI/event activity, or pre/post movement context window.",
    "prior_frozen_exam_sessions": "Session folder or contents matched a prior frozen exam (vision_exam, vision_exam_v2, UI frozen_exam, or nav_exam).",
    "prior_frozen_exam_frames": "Frame hash matched a prior frozen exam and was excluded to prevent cross-exam leakage.",
    "unsafe_path_sessions": "Session path failed safety checks (symlink, reparse point, hard link, or unsafe path component).",
    "unsafe_path_frames": "Frame path failed safety checks (symlink, reparse point, hard link, traversal, or non-regular file).",
    "invalid_manifest_rows": "Manifest line was malformed JSON, wrong schema version, invalid action/kind/timestamp, or missing required fields.",
    "invalid_frames": "Frame file was missing, empty, unreadable JPEG, blank, or had invalid dimensions.",
    "sensitive_or_freeform_rows": "Row or folder contained chat, whisper, sensitive metadata, or unsanitized raw freeform text.",
    "unmasked_frames": "Frame failed bottom-left chat mask verification and was rejected to prevent chat leakage.",
    "reward_or_feedback_rows": "Row belonged to reward or RL feedback data rather than offline human activity recordings.",
    "synthetic_rows": "Row was marked synthetic and excluded from human activity archives.",
    "duplicate_sessions": "Session had identical frame hash sequence to an earlier included session.",
    "cross_split_overlap_frames": "Frame image hash or masked pixel hash overlapped heldout exam or tuning split and was removed.",
    "conservative_duplicate_frames": "Frame had identical image hash, kind, context, actions, ctrl flag, and quantized cursor to an earlier frame in the same split.",
}


@dataclass
class ParsedRow:
    group: str
    folder_name: str
    session_key: str
    order: int
    t: float
    segment: Any
    frame_rel: str
    frame_path: Path
    sha256: str
    kind: str
    context: tuple[str, ...]
    actions: tuple[str, ...]
    action_mask: tuple[bool, ...]
    cursor_xy: tuple[float, float] | None
    activity: tuple[str, ...]
    has_label: bool
    ctrl: bool | None
    raw_kind: str


@dataclass
class KeptFrame:
    session_key: str
    group: str
    folder_name: str
    order: int
    t: float
    frame_rel: str
    frame_path: Path
    sha256: str
    pixel_hash: str
    kind: str
    context: tuple[str, ...]
    actions: tuple[str, ...]
    action_mask: tuple[bool, ...]
    cursor_xy: tuple[float, float] | None
    ctrl: bool | None
    reset_diff: bool = False
    rgb_index: int = -1
    fit_frame_id: int = -1


class FrameTensorStore:
    def __init__(self, max_ram_frames: int = MAX_RAM_FRAMES) -> None:
        self._max_ram = max_ram_frames
        self._frame_bytes = 3 * IMG_H * IMG_W
        self._ram: list[np.ndarray] = []
        self._disk_dir: tempfile.TemporaryDirectory[str] | None = None
        self._disk_file: Any = None
        self._count = 0

    def add(self, rgb_chw: np.ndarray) -> int:
        arr = np.ascontiguousarray(rgb_chw, dtype=np.uint8)
        if self._disk_file is None and len(self._ram) < self._max_ram:
            idx = self._count
            self._ram.append(arr)
            self._count += 1
            return idx
        if self._disk_file is None:
            self._disk_dir = tempfile.TemporaryDirectory(prefix="poe2_act_cache_")
            bin_path = Path(self._disk_dir.name) / "frames.bin"
            self._disk_file = bin_path.open("w+b")
            for item in self._ram:
                self._disk_file.write(item.tobytes())
            self._ram.clear()
        idx = self._count
        self._disk_file.seek(0, os.SEEK_END)
        self._disk_file.write(arr.tobytes())
        self._count += 1
        return idx

    def get(self, idx: int) -> np.ndarray:
        if idx < 0 or idx >= self._count:
            raise IndexError(f"Frame index out of bounds: {idx}")
        if self._disk_file is None:
            return self._ram[idx]
        self._disk_file.seek(idx * self._frame_bytes)
        raw = self._disk_file.read(self._frame_bytes)
        if len(raw) != self._frame_bytes:
            raise IOError(f"Truncated frame cache read at index {idx}")
        return np.frombuffer(raw, dtype=np.uint8).reshape(3, IMG_H, IMG_W).copy()

    def close(self) -> None:
        self._ram.clear()
        self._count = 0
        if self._disk_file is not None:
            try:
                self._disk_file.close()
            finally:
                self._disk_file = None
        if self._disk_dir is not None:
            self._disk_dir.cleanup()
            self._disk_dir = None


class ActivitySequenceNet(nn.Module):
    def __init__(self, num_kinds: int, num_actions: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(4, 16),
            nn.SiLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(6, 48),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 4)),
            nn.Flatten(),
            nn.Linear(48 * 2 * 4, 64),
            nn.LayerNorm(64),
            nn.SiLU(inplace=True),
        )
        self.temporal = nn.GRU(input_size=66, hidden_size=64, batch_first=True)
        self.kind_head = nn.Linear(128, num_kinds)
        self.action_head = nn.Linear(128, num_actions)
        self.cursor_head = nn.Linear(128, 2)

    def forward(
        self,
        frames: torch.Tensor,
        meta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, ch, h, w = frames.shape
        vis = self.encoder(frames.reshape(bsz * seq_len, ch, h, w)).reshape(bsz, seq_len, 64)
        seq_in = torch.cat([vis, meta], dim=-1)
        hidden, _ = self.temporal(seq_in)
        fused = torch.cat([vis, hidden], dim=-1)
        kind_logits = self.kind_head(fused)
        action_logits = self.action_head(fused)
        cursor_pred = torch.sigmoid(self.cursor_head(fused))
        return kind_logits, action_logits, cursor_pred


def _is_reserved_name(name: str) -> bool:
    if hasattr(os.path, "isreserved"):
        return bool(os.path.isreserved(name))
    return PureWindowsPath(name).is_reserved()


def _safe_child(parent: Path, name: str) -> Path:
    if (
        not isinstance(name, str)
        or not name
        or name in (".", "..")
        or name.endswith((" ", "."))
        or any(ch in name for ch in '/\\:<>"|?*\0')
        or _is_reserved_name(name)
    ):
        raise ValueError(f"Unsafe path component: {name!r}")
    path = parent / name
    try:
        info = path.lstat()
    except FileNotFoundError:
        return path
    if (
        stat.S_ISLNK(info.st_mode)
        or bool(getattr(info, "st_file_attributes", 0) & 1024)
        or path.resolve(strict=True) != path
        or not (
            stat.S_ISDIR(info.st_mode)
            or (stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
        )
    ):
        raise ValueError(f"Redirected or shared path: {path}")
    return path


def _safe_existing_dir(path: Path) -> Path | None:
    if not os.path.lexists(path):
        return None
    try:
        info = path.lstat()
    except OSError:
        return None
    if (
        stat.S_ISLNK(info.st_mode)
        or bool(getattr(info, "st_file_attributes", 0) & 1024)
        or not stat.S_ISDIR(info.st_mode)
    ):
        raise ValueError(f"Unsafe directory: {path}")
    resolved = path.resolve(strict=True)
    if resolved != path:
        raise ValueError(f"Redirected directory: {path}")
    return resolved


def _safe_existing_file(path: Path, max_bytes: int = MAX_INDEX_BYTES) -> Path | None:
    if not os.path.lexists(path):
        return None
    info = path.lstat()
    if (
        stat.S_ISLNK(info.st_mode)
        or bool(getattr(info, "st_file_attributes", 0) & 1024)
        or not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
    ):
        raise ValueError(f"Unsafe file: {path}")
    resolved = path.resolve(strict=True)
    if resolved != path:
        raise ValueError(f"Redirected file: {path}")
    if info.st_size > max_bytes:
        raise ValueError(f"File exceeds max allowed bytes: {path}")
    return resolved


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")


def _pretty_json_bytes(value: Any) -> bytes:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_save_torch(path: Path, payload: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, tmp_path)
        with tmp_path.open("rb+") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        digest = _sha256_file(tmp_path)
        os.replace(tmp_path, path)
        return digest
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _strict_json_loads(raw: bytes) -> Any:
    def _reject(token: str) -> None:
        raise ValueError(f"Invalid JSON constant: {token}")

    return json.loads(raw.decode("utf-8"), parse_constant=_reject)


def _extract_exam_index_entries(
    index_path: Path,
    default_group: str | None,
) -> tuple[set[str], set[tuple[str, str]], set[str]]:
    safe_file = _safe_existing_file(index_path, max_bytes=MAX_INDEX_BYTES)
    if safe_file is None:
        return set(), set(), set()
    data = _strict_json_loads(safe_file.read_bytes())
    if not isinstance(data, dict):
        raise ValueError(f"Invalid exam index format: {index_path}")
    hashes: set[str] = set()
    group_folders: set[tuple[str, str]] = set()
    global_folders: set[str] = set()

    for key, group_hint in (
        ("validation_sessions", "sessions"),
        ("sessions", default_group or "sessions"),
        ("exam_sessions", default_group or "sessions"),
        ("exam_recordings", "ui_recordings"),
    ):
        names = data.get(key)
        if names is None:
            continue
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise ValueError(f"Invalid folder list in exam index: {index_path}")
        for name in names:
            clean = name.strip()
            if not clean:
                continue
            if "/" in clean:
                parts = clean.split("/", 1)
                group_folders.add((parts[0].casefold(), parts[1].casefold()))
                global_folders.add(parts[1].casefold())
            else:
                if group_hint:
                    group_folders.add((group_hint.casefold(), clean.casefold()))
                global_folders.add(clean.casefold())

    excl_hashes = data.get("excluded_image_hashes")
    if excl_hashes is not None:
        if not isinstance(excl_hashes, list):
            raise ValueError(f"Invalid excluded_image_hashes in {index_path}")
        for h in excl_hashes:
            if isinstance(h, str) and _SHA256_RE.fullmatch(h.lower()):
                hashes.add(h.lower())

    files_map = data.get("files")
    if files_map is not None:
        if not isinstance(files_map, dict):
            raise ValueError(f"Invalid files map in {index_path}")
        for rel, digest in files_map.items():
            if (
                isinstance(rel, str)
                and rel.lower().endswith(".jpg")
                and isinstance(digest, str)
                and _SHA256_RE.fullmatch(digest.lower())
            ):
                hashes.add(digest.lower())
    return hashes, group_folders, global_folders


def _collect_prior_frozen_exams(
    root: Path,
    out: Path,
    extra_exam_roots: Sequence[Path] | None = None,
) -> dict[str, Any]:
    hashes: set[str] = set()
    group_folders: set[tuple[str, str]] = set()
    global_folders: set[str] = set()
    sources: list[dict[str, Any]] = []
    seen_paths: set[Path] = set()

    def _record_source(path: Path, kind: str, h_set: set[str], f_count: int) -> None:
        if h_set or f_count:
            sources.append(
                {
                    "path": str(path),
                    "kind": kind,
                    "hash_count": len(h_set),
                    "folder_count": f_count,
                }
            )

    v1_dir = root / "vision_exam"
    if os.path.lexists(v1_dir):
        safe_v1 = _safe_existing_dir(v1_dir)
        if safe_v1 is not None:
            from . import vision_exam

            v1_hashes = {h.lower() for h in vision_exam.excluded(root) if _SHA256_RE.fullmatch(h.lower())}
            idx_h, idx_gf, idx_gl = _extract_exam_index_entries(safe_v1 / "index.json", "sessions")
            v1_all_h = v1_hashes | idx_h
            hashes.update(v1_all_h)
            group_folders.update(idx_gf)
            global_folders.update(idx_gl)
            seen_paths.add((safe_v1 / "index.json").resolve())
            _record_source(safe_v1 / "index.json", "vision_exam", v1_all_h, len(idx_gl))

    v2_dir = root / "vision_exam_v2"
    if os.path.lexists(v2_dir):
        safe_v2 = _safe_existing_dir(v2_dir)
        if safe_v2 is not None:
            from . import vision_exam_v2

            v2_hashes = {h.lower() for h in vision_exam_v2.excluded(root) if _SHA256_RE.fullmatch(h.lower())}
            sel_path = safe_v2 / "selection.json"
            safe_sel = _safe_existing_file(sel_path, max_bytes=MAX_INDEX_BYTES)
            v2_folders: set[str] = set()
            if safe_sel is not None:
                sel_data = _strict_json_loads(safe_sel.read_bytes())
                state = sel_data.get("state", {}) if isinstance(sel_data, dict) else {}
                for part in state.get("parts", ()):
                    if not isinstance(part, dict):
                        continue
                    for key in ("session", "source_session", "name"):
                        val = part.get(key)
                        if isinstance(val, str) and val.strip():
                            clean = val.strip().casefold()
                            group_folders.add(("sessions", clean))
                            global_folders.add(clean)
                            v2_folders.add(clean)
                    for h in part.get("excluded", ()):
                        if isinstance(h, str) and _SHA256_RE.fullmatch(h.lower()):
                            v2_hashes.add(h.lower())
                    p_index = part.get("index")
                    if isinstance(p_index, dict) and isinstance(p_index.get("files"), dict):
                        for rel, dig in p_index["files"].items():
                            if (
                                isinstance(rel, str)
                                and rel.lower().endswith(".jpg")
                                and isinstance(dig, str)
                                and _SHA256_RE.fullmatch(dig.lower())
                            ):
                                v2_hashes.add(dig.lower())
            hashes.update(v2_hashes)
            _record_source(sel_path, "vision_exam_v2", v2_hashes, len(v2_folders))

    candidate_indexes: list[tuple[Path, str, str | None]] = [
        (root / "frozen_exam" / "index.json", "ui_exam", "ui_recordings"),
        (root / "vision_ui" / "frozen_exam" / "index.json", "ui_exam", "ui_recordings"),
        (root / "ui_exam" / "frozen_exam" / "index.json", "ui_exam", "ui_recordings"),
        (root / "nav_exam" / "index.json", "nav_exam", "sessions"),
        (root / "vision_nav" / "nav_exam" / "index.json", "nav_exam", "sessions"),
        (root / "town_exam" / "index.json", "town_exam", "town_recordings"),
        (root / "vision_town" / "town_exam" / "index.json", "town_exam", "town_recordings"),
        (root.parent / "vision-ui" / "frozen_exam" / "index.json", "ui_exam", "ui_recordings"),
        (root.parent / "vision-nav" / "nav_exam" / "index.json", "nav_exam", "sessions"),
        (root.parent / "vision-town" / "town_exam" / "index.json", "town_exam", "town_recordings"),
    ]

    ui_nav_dirs: list[Path] = [
        root.parent / "ui-navigation",
        root.parent / "Poe2GuideExperiments" / "ui-navigation",
    ]
    if root.parent.name.casefold() == "poe2guide":
        ui_nav_dirs.append(root.parent.parent / "Poe2GuideExperiments" / "ui-navigation")
    if out.parent != root:
        ui_nav_dirs.append(out.parent)
    if extra_exam_roots:
        ui_nav_dirs.extend(Path(p).resolve() for p in extra_exam_roots)

    for base_dir in ui_nav_dirs:
        if not os.path.lexists(base_dir):
            continue
        try:
            safe_base = _safe_existing_dir(base_dir)
        except ValueError:
            continue
        if safe_base is None:
            continue
        for entry in sorted(safe_base.iterdir(), key=lambda p: p.name.casefold()):
            try:
                if entry.resolve() == out:
                    continue
            except OSError:
                continue
            if not entry.is_dir() or entry.is_symlink():
                continue
            candidate_indexes.append((entry / "frozen_exam" / "index.json", "ui_exam", "ui_recordings"))
            candidate_indexes.append((entry / "nav_exam" / "index.json", "nav_exam", "sessions"))
            candidate_indexes.append((entry / "town_exam" / "index.json", "town_exam", "town_recordings"))
            candidate_indexes.append((entry / "activity_exam" / "index.json", "other_exam", None))
            candidate_indexes.append((entry / "index.json", "other_exam", None))

    for idx_path, source_kind, default_group in candidate_indexes:
        if not os.path.lexists(idx_path):
            continue
        try:
            resolved_idx = idx_path.resolve(strict=True)
        except OSError as exc:
            raise ValueError(f"Unreadable prior exam index: {idx_path}") from exc
        if resolved_idx in seen_paths or resolved_idx.is_relative_to(out):
            continue
        seen_paths.add(resolved_idx)
        idx_h, idx_gf, idx_gl = _extract_exam_index_entries(idx_path, default_group)
        hashes.update(idx_h)
        group_folders.update(idx_gf)
        global_folders.update(idx_gl)
        _record_source(idx_path, source_kind, idx_h, len(idx_gl))

    return {
        "hashes": hashes,
        "group_folders": group_folders,
        "global_folders": global_folders,
        "sources": sources,
    }


def _is_sensitive_text(value: Any) -> bool:
    if value is None:
        return False
    if not isinstance(value, str):
        return True
    text = value.strip()
    if len(text) > 120:
        return True
    if _SENSITIVE_TEXT_RE.search(text):
        return True
    return False


def _sanitize_token_list(raw: Any, *, allowed: frozenset[str] | None = None) -> tuple[bool, bool, tuple[str, ...]]:
    if raw is None:
        return True, False, ()
    items: list[Any]
    if isinstance(raw, str):
        items = [raw]
    elif isinstance(raw, list):
        items = raw
    else:
        return False, False, ()
    tokens: list[str] = []
    for item in items:
        if not isinstance(item, str):
            return False, False, ()
        cleaned = item.strip().lower()
        if not cleaned:
            continue
        if _SENSITIVE_TEXT_RE.search(cleaned) or _SENSITIVE_FOLDER_RE.search(cleaned):
            return False, True, ()
        if not _TOKEN_RE.fullmatch(cleaned):
            return False, True, ()
        if allowed is not None and cleaned not in allowed:
            return False, False, ()
        tokens.append(cleaned)
    return True, False, tuple(sorted(set(tokens)))


def _parse_cursor(raw: Any) -> tuple[bool, tuple[float, float] | None]:
    if raw is None:
        return True, None
    if not isinstance(raw, list) or len(raw) != 2:
        return False, None
    vals: list[float] = []
    for item in raw:
        if type(item) not in (int, float) or not math.isfinite(float(item)):
            return False, None
        fv = float(item)
        if not (0.0 <= fv <= 1.0):
            return False, None
        vals.append(fv)
    return True, (vals[0], vals[1])


def _is_synthetic_row(folder_name: str, row: dict[str, Any]) -> bool:
    if row.get("synthetic") is True or row.get("is_synthetic") is True:
        return True
    for key in ("source", "origin", "data_source"):
        val = row.get(key)
        if isinstance(val, str) and "synthetic" in val.casefold():
            return True
    if "synthetic" in folder_name.casefold():
        return True
    return False


def _check_sensitive_row(row: dict[str, Any]) -> bool:
    for key in row:
        if isinstance(key, str) and key.strip().lower() in FORBIDDEN_ROW_KEYS:
            return True
    if (
        row.get("unsafe") is True
        or row.get("sensitive") is True
        or row.get("masked") is False
        or row.get("sanitized") is False
        or row.get("chat_open") is True
    ):
        return True
    for meta_key in ("zone", "target", "quest_target", "session_id"):
        if meta_key in row and row[meta_key] is not None:
            if _is_sensitive_text(row[meta_key]):
                return True
    return False


def _ui_kind_from_context(context_tokens: tuple[str, ...]) -> str:
    if not context_tokens:
        return "observation"
    joined = "+".join(context_tokens)
    if joined == "inventory+stash":
        return "inventory+stash"
    for preferred in (
        "vendor",
        "stash",
        "inventory",
        "passive",
        "skill",
        "quest",
        "map",
        "waypoint_select",
        "waypoint_open",
        "waypoint",
        "loot_click",
        "loot_before",
        "loot_after",
        "death",
        "area_transition",
        "transition",
        "town_move",
        "town",
        "hideout",
        "field",
    ):
        if preferred in context_tokens:
            return preferred
    return context_tokens[0]


def _action_mask_for_group(group: str, has_ctrl_field: bool) -> tuple[bool, ...]:
    if group == "ui_recordings":
        return tuple(name in UI_BUTTONS or (name == "ctrl" and has_ctrl_field) for name in ACTION_VOCAB)
    return tuple(name != "ctrl" or has_ctrl_field for name in ACTION_VOCAB)


def _derive_session_kind(actions: tuple[str, ...]) -> str:
    act_set = set(actions)
    has_move = bool(act_set & MOVE_ACTIONS)
    has_combat = bool(act_set & COMBAT_ACTIONS)
    if has_combat and has_move:
        return "field_combat"
    if has_combat:
        return "stationary_combat"
    if has_move or "mouse_left" in act_set:
        return "field_move"
    return "idle"


def _scan_manifest_metadata(
    root: Path,
    prior_exams: dict[str, Any],
    workers: int,
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, dict[str, int]]]:
    counts: dict[str, int] = {k: 0 for k in EXCLUSION_REASONS}
    source_stats: dict[str, dict[str, int]] = {
        g: {"discovered_sessions": 0, "usable_sessions": 0, "kept_frames": 0}
        for g in RECORDING_GROUPS
    }
    blocked_hashes: set[str] = prior_exams["hashes"]
    blocked_gf: set[tuple[str, str]] = prior_exams["group_folders"]
    blocked_gl: set[str] = prior_exams["global_folders"]

    tasks: list[tuple[str, Path, str]] = []
    for group in RECORDING_GROUPS:
        group_dir = root / group
        if not os.path.lexists(group_dir):
            continue
        try:
            safe_group = _safe_existing_dir(group_dir)
        except ValueError:
            counts["unsafe_path_sessions"] += 1
            continue
        if safe_group is None:
            continue
        for entry in sorted(safe_group.iterdir(), key=lambda p: p.name.casefold()):
            source_stats[group]["discovered_sessions"] += 1
            try:
                safe_folder = _safe_child(safe_group, entry.name)
            except ValueError:
                counts["unsafe_path_sessions"] += 1
                continue
            if not safe_folder.is_dir():
                continue
            tasks.append((group, safe_folder, entry.name))

    def _inspect_folder(task: tuple[str, Path, str]) -> dict[str, Any]:
        group, folder, folder_name = task
        local_counts: dict[str, int] = defaultdict(int)
        session_key = f"{group}/{folder_name}"

        if _SENSITIVE_FOLDER_RE.search(folder_name):
            local_counts["sensitive_or_freeform_rows"] += 1
            return {"session_key": session_key, "group": group, "skip": True, "counts": local_counts}

        try:
            manifest_path = _safe_child(folder, "manifest.jsonl")
            safe_manifest = _safe_existing_file(manifest_path, max_bytes=MAX_MANIFEST_BYTES)
        except ValueError:
            local_counts["unsafe_path_sessions"] += 1
            return {"session_key": session_key, "group": group, "skip": True, "counts": local_counts}

        if safe_manifest is None:
            local_counts["invalid_manifest_rows"] += 1
            return {"session_key": session_key, "group": group, "skip": True, "counts": local_counts}

        raw_manifest = safe_manifest.read_bytes()
        manifest_sha = _sha256_bytes(raw_manifest)
        raw_lines = [ln for ln in raw_manifest.splitlines() if ln.strip()]

        if (group.casefold(), folder_name.casefold()) in blocked_gf or folder_name.casefold() in blocked_gl:
            local_counts["prior_frozen_exam_sessions"] += 1
            local_counts["prior_frozen_exam_frames"] += max(1, len(raw_lines))
            return {"session_key": session_key, "group": group, "skip": True, "counts": local_counts}

        try:
            frames_dir = _safe_child(folder, "frames")
            safe_frames_dir = _safe_existing_dir(frames_dir)
        except ValueError:
            local_counts["unsafe_path_sessions"] += 1
            return {"session_key": session_key, "group": group, "skip": True, "counts": local_counts}

        if safe_frames_dir is None:
            local_counts["invalid_frames"] += max(1, len(raw_lines))
            return {"session_key": session_key, "group": group, "skip": True, "counts": local_counts}

        parsed_rows: list[ParsedRow] = []
        had_prior_exam_frame = False
        for order, line in enumerate(raw_lines):
            try:
                row = _strict_json_loads(line)
            except (ValueError, UnicodeError):
                local_counts["invalid_manifest_rows"] += 1
                continue
            if not isinstance(row, dict):
                local_counts["invalid_manifest_rows"] += 1
                continue
            if "reward" in row:
                local_counts["reward_or_feedback_rows"] += 1
                continue
            if _is_synthetic_row(folder_name, row):
                local_counts["synthetic_rows"] += 1
                continue
            if _check_sensitive_row(row):
                local_counts["sensitive_or_freeform_rows"] += 1
                continue

            frame_raw = row.get("frame")
            if not isinstance(frame_raw, str):
                local_counts["invalid_manifest_rows"] += 1
                continue
            parts = frame_raw.replace("\\", "/").split("/")
            if len(parts) != 2 or parts[0] != "frames" or not parts[1].lower().endswith(".jpg"):
                local_counts["unsafe_path_frames"] += 1
                continue
            try:
                frame_path = _safe_child(safe_frames_dir, parts[1])
                safe_frame = _safe_existing_file(frame_path, max_bytes=MAX_MANIFEST_BYTES)
            except ValueError:
                local_counts["unsafe_path_frames"] += 1
                continue
            if safe_frame is None or safe_frame.stat().st_size == 0:
                local_counts["invalid_frames"] += 1
                continue

            frame_sha = _sha256_file(safe_frame)
            if frame_sha in blocked_hashes:
                local_counts["prior_frozen_exam_frames"] += 1
                had_prior_exam_frame = True
                continue

            t_raw = row.get("t")
            if t_raw is None:
                if group == "ui_recordings":
                    t_val = float(order) * 0.1
                else:
                    local_counts["invalid_manifest_rows"] += 1
                    continue
            elif type(t_raw) in (int, float) and math.isfinite(float(t_raw)):
                t_val = float(t_raw)
            else:
                local_counts["invalid_manifest_rows"] += 1
                continue

            cursor_ok, cursor_xy = _parse_cursor(row.get("cursor"))
            if not cursor_ok:
                cursor_xy = None

            if group in ("activity_recordings", "town_recordings"):
                version = row.get("version")
                if version is not None and (type(version) is not int or version != 1):
                    local_counts["invalid_manifest_rows"] += 1
                    continue
                utc_ms = row.get("utc_ms")
                if utc_ms is not None and (
                    type(utc_ms) not in (int, float) or not math.isfinite(float(utc_ms)) or float(utc_ms) <= 0
                ):
                    local_counts["invalid_manifest_rows"] += 1
                    continue
                raw_kind = row.get("kind")
                if not isinstance(raw_kind, str):
                    local_counts["invalid_manifest_rows"] += 1
                    continue
                kind_norm = raw_kind.strip().lower()
                if _SENSITIVE_TEXT_RE.search(kind_norm) or _SENSITIVE_FOLDER_RE.search(kind_norm):
                    local_counts["sensitive_or_freeform_rows"] += 1
                    continue
                if kind_norm not in KNOWN_ACTIVITY_KINDS and kind_norm != "idle":
                    local_counts["invalid_manifest_rows"] += 1
                    continue
                raw_actions = row.get("actions", [])
                if not isinstance(raw_actions, list) or not all(
                    isinstance(a, str) and _ACTION_RE.fullmatch(a) for a in raw_actions
                ):
                    local_counts["invalid_manifest_rows"] += 1
                    continue
                actions_tuple = tuple(sorted(set(a for a in raw_actions if a in ACTION_TO_IDX)))
                ctx_ok, ctx_sens, ctx_tokens = _sanitize_token_list(row.get("context", []))
                if not ctx_ok:
                    if ctx_sens:
                        local_counts["sensitive_or_freeform_rows"] += 1
                    else:
                        local_counts["invalid_manifest_rows"] += 1
                    continue
                act_ok, act_sens, act_tokens = _sanitize_token_list(
                    row.get("activity", []),
                    allowed=ACTIVITY_TOKENS,
                )
                if not act_ok:
                    if act_sens:
                        local_counts["sensitive_or_freeform_rows"] += 1
                    else:
                        local_counts["invalid_manifest_rows"] += 1
                    continue
                has_ctrl = isinstance(row.get("ctrl"), bool)
                ctrl_val = bool(row["ctrl"]) if has_ctrl else None
                if ctrl_val:
                    actions_tuple = tuple(sorted(set(actions_tuple) | {"ctrl"}))
                parsed_rows.append(
                    ParsedRow(
                        group=group,
                        folder_name=folder_name,
                        session_key=session_key,
                        order=order,
                        t=t_val,
                        segment=row.get("segment"),
                        frame_rel=f"frames/{parts[1]}",
                        frame_path=safe_frame,
                        sha256=frame_sha,
                        kind=kind_norm,
                        context=ctx_tokens,
                        actions=actions_tuple,
                        action_mask=_action_mask_for_group(group, has_ctrl),
                        cursor_xy=cursor_xy,
                        activity=act_tokens,
                        has_label=False,
                        ctrl=ctrl_val,
                        raw_kind=kind_norm,
                    )
                )
            elif group == "ui_recordings":
                ctx_ok, ctx_sens, ctx_tokens = _sanitize_token_list(row.get("context"))
                if not ctx_ok:
                    if ctx_sens:
                        local_counts["sensitive_or_freeform_rows"] += 1
                    else:
                        local_counts["invalid_manifest_rows"] += 1
                    continue
                raw_buttons = row.get("buttons", [])
                if not isinstance(raw_buttons, list) or not all(
                    isinstance(b, str) and b in UI_BUTTONS for b in raw_buttons
                ):
                    local_counts["invalid_manifest_rows"] += 1
                    continue
                has_ctrl = isinstance(row.get("ctrl"), bool)
                ctrl_val = bool(row["ctrl"]) if has_ctrl else None
                ui_actions = set(raw_buttons)
                if ctrl_val:
                    ui_actions.add("ctrl")
                label_xywh = row.get("label_xywh")
                has_label = (
                    isinstance(label_xywh, list)
                    and len(label_xywh) == 4
                    and all(type(v) in (int, float) and math.isfinite(float(v)) for v in label_xywh)
                    and float(label_xywh[2]) > 0
                    and float(label_xywh[3]) > 0
                )
                kind_norm = _ui_kind_from_context(ctx_tokens)
                parsed_rows.append(
                    ParsedRow(
                        group=group,
                        folder_name=folder_name,
                        session_key=session_key,
                        order=order,
                        t=t_val,
                        segment=row.get("segment"),
                        frame_rel=f"frames/{parts[1]}",
                        frame_path=safe_frame,
                        sha256=frame_sha,
                        kind=kind_norm,
                        context=ctx_tokens,
                        actions=tuple(sorted(ui_actions)),
                        action_mask=_action_mask_for_group(group, has_ctrl),
                        cursor_xy=cursor_xy,
                        activity=(),
                        has_label=has_label,
                        ctrl=ctrl_val,
                        raw_kind=kind_norm,
                    )
                )
            else:
                raw_actions = row.get("actions")
                if not isinstance(raw_actions, list) or not all(
                    isinstance(a, str) and _ACTION_RE.fullmatch(a) for a in raw_actions
                ):
                    local_counts["invalid_manifest_rows"] += 1
                    continue
                actions_tuple = tuple(sorted(set(a for a in raw_actions if a in ACTION_TO_IDX)))
                derived_kind = _derive_session_kind(actions_tuple)
                ctx_tokens = (derived_kind,) if derived_kind != "idle" else ()
                parsed_rows.append(
                    ParsedRow(
                        group=group,
                        folder_name=folder_name,
                        session_key=session_key,
                        order=order,
                        t=t_val,
                        segment=row.get("segment"),
                        frame_rel=f"frames/{parts[1]}",
                        frame_path=safe_frame,
                        sha256=frame_sha,
                        kind=derived_kind,
                        context=ctx_tokens,
                        actions=actions_tuple,
                        action_mask=_action_mask_for_group(group, False),
                        cursor_xy=cursor_xy,
                        activity=(),
                        has_label=False,
                        ctrl=None,
                        raw_kind=derived_kind,
                    )
                )

        if not parsed_rows:
            if had_prior_exam_frame:
                local_counts["prior_frozen_exam_sessions"] += 1
            return {"session_key": session_key, "group": group, "skip": True, "counts": local_counts}

        parsed_rows.sort(key=lambda r: (r.t, r.order))
        return {
            "session_key": session_key,
            "group": group,
            "folder_name": folder_name,
            "folder": folder,
            "manifest_sha": manifest_sha,
            "rows": parsed_rows,
            "skip": False,
            "counts": local_counts,
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_inspect_folder, tasks))

    sessions: list[dict[str, Any]] = []
    for item in results:
        for k, v in item["counts"].items():
            counts[k] += v
        if not item["skip"]:
            sessions.append(item)

    sessions.sort(key=lambda s: s["session_key"].casefold())
    return sessions, counts, source_stats


def _compute_input_fingerprint(
    sessions: list[dict[str, Any]],
    prior_exams: dict[str, Any],
    exam_id: str | None,
    *,
    epochs: int,
    batch_size: int,
    seed: int,
    max_windows_per_epoch: int,
) -> str:
    descriptor = {
        "schema_version": SCHEMA_VERSION,
        "training_policy": "full_first_pass_v2",
        "architecture": ARCHITECTURE_NAME,
        "exam_id": exam_id,
        "hyperparams": {
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "seed": int(seed),
            "max_windows_per_epoch": int(max_windows_per_epoch),
        },
        "prior_exam_hashes_sha": _sha256_bytes(
            _canonical_json_bytes(sorted(prior_exams["hashes"]))
        ),
        "prior_exam_folders_sha": _sha256_bytes(
            _canonical_json_bytes(sorted(prior_exams["global_folders"]))
        ),
        "sessions": [
            {
                "key": s["session_key"],
                "manifest_sha": s["manifest_sha"],
                "frames": [r.sha256 for r in s["rows"]],
            }
            for s in sessions
        ],
    }
    return _sha256_bytes(_canonical_json_bytes(descriptor))


def _decode_and_sanitize_frame(
    row: ParsedRow,
) -> tuple[str | None, np.ndarray | None, str | None]:
    try:
        raw = row.frame_path.read_bytes()
    except OSError:
        return "invalid_frames", None, None
    if len(raw) < 4 or raw[:2] != b"\xff\xd8":
        return "invalid_frames", None, None
    try:
        bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return "invalid_frames", None, None
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        return "invalid_frames", None, None
    h, w = bgr.shape[:2]
    if row.group in ("activity_recordings", "town_recordings", "sessions"):
        if (h, w) != (SOURCE_H, SOURCE_W):
            return "invalid_frames", None, None
    elif h < 32 or w < 32:
        return "invalid_frames", None, None

    y_check = max(1, int(round(h * 256.0 / SOURCE_H)))
    x_check = max(1, int(round(w * 424.0 / SOURCE_W)))
    if row.kind == "waypoint":
        y_wp = max(1, int(round(h * 460.0 / SOURCE_H)))
        x_wp = max(1, int(round(w * 196.0 / SOURCE_W)))
        bottom_strip = bgr[y_wp:, :x_check]
        left_strip = bgr[y_check:, :x_wp]
        for region in (bottom_strip, left_strip):
            if region.size > 0 and (float(region.mean()) > 4.0 or float(np.percentile(region, 99)) > 16.0):
                return "unmasked_frames", None, None
        masked = bgr.copy()
        y_wp_mask = int(round(h * 448.0 / SOURCE_H))
        x_wp_mask = int(round(w * 208.0 / SOURCE_W))
        y_mask = int(round(h * 245.0 / SOURCE_H))
        x_mask = int(round(w * 435.0 / SOURCE_W))
        masked[y_wp_mask:, :x_mask] = 0
        masked[y_mask:, :x_wp_mask] = 0
    else:
        chat_region = bgr[y_check:, :x_check]
        if chat_region.size > 0:
            if float(chat_region.mean()) > 4.0 or float(np.percentile(chat_region, 99)) > 16.0:
                return "unmasked_frames", None, None
        masked = bgr.copy()
        y_mask = int(round(h * 245.0 / SOURCE_H))
        x_mask = int(round(w * 435.0 / SOURCE_W))
        masked[y_mask:, :x_mask] = 0

    if int((masked.max(axis=(0, 1)) - masked.min(axis=(0, 1))).max()) <= 1:
        return "invalid_frames", None, None

    resized = cv2.resize(masked, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1)).copy()
    pixel_hash = _sha256_bytes(chw.tobytes())
    return None, chw, pixel_hash


def _split_spans(rows: list[ParsedRow]) -> list[list[ParsedRow]]:
    if not rows:
        return []
    spans: list[list[ParsedRow]] = [[rows[0]]]
    for row in rows[1:]:
        prev = spans[-1][-1]
        dt = row.t - prev.t
        if row.segment != prev.segment or dt < 0.0 or dt > SPAN_GAP_SECONDS:
            spans.append([row])
        else:
            spans[-1].append(row)
    return spans


def _is_row_directly_active(
    row: ParsedRow,
    prev_cursor_xy: tuple[float, float] | None = None,
) -> bool:
    if row.actions or row.has_label or row.ctrl is True:
        return True
    if row.kind in INHERENTLY_ACTIVE_KINDS:
        return True
    if any(tok in INHERENTLY_ACTIVE_KINDS for tok in row.context):
        return True
    if row.kind in ("town", "hideout"):
        if any(tok in ACTIVE_ACTIVITY_TOKENS for tok in row.activity):
            return True
        return False
    if row.kind in ("field", "observation", "idle"):
        if (
            "cursor" in row.activity
            and row.cursor_xy is not None
            and prev_cursor_xy is not None
            and math.hypot(
                row.cursor_xy[0] - prev_cursor_xy[0],
                row.cursor_xy[1] - prev_cursor_xy[1],
            ) >= 0.015
        ):
            return True
        return False
    return False


def _filter_pure_idle_and_decode(
    raw_sessions: list[dict[str, Any]],
    counts: dict[str, int],
    source_stats: dict[str, dict[str, int]],
    store: FrameTensorStore,
    workers: int,
) -> list[dict[str, Any]]:
    usable_sessions: list[dict[str, Any]] = []
    seen_session_sigs: set[tuple[str, ...]] = set()

    for sess in raw_sessions:
        spans = _split_spans(sess["rows"])
        selected_rows: list[tuple[ParsedRow, bool]] = []
        pure_idle_in_session = 0

        for span in spans:
            active_flags: list[bool] = []
            prev_cur: tuple[float, float] | None = None
            for r in span:
                active_flags.append(_is_row_directly_active(r, prev_cur))
                if r.cursor_xy is not None:
                    prev_cur = r.cursor_xy
            n = len(span)
            for idx, row in enumerate(span):
                if active_flags[idx]:
                    selected_rows.append((row, idx == 0))
                    continue
                nearest_j: int | None = None
                nearest_dist = PRE_POST_CONTEXT_FRAMES + 1
                for j in range(max(0, idx - PRE_POST_CONTEXT_FRAMES), min(n, idx + PRE_POST_CONTEXT_FRAMES + 1)):
                    if active_flags[j]:
                        dist = abs(j - idx)
                        if dist < nearest_dist:
                            nearest_dist = dist
                            nearest_j = j
                if nearest_j is not None:
                    neighbor = span[nearest_j]
                    if row.group == "sessions" or row.kind == "idle":
                        n_acts = set(neighbor.actions)
                        is_move_neighbor = (
                            bool(n_acts & MOVE_ACTIONS)
                            or "mouse_left" in n_acts
                            or neighbor.kind in ("field_move", "field_combat", "town_move")
                        )
                        is_combat_neighbor = (
                            bool(n_acts & COMBAT_ACTIONS)
                            or neighbor.kind in ("stationary_combat", "field_combat")
                        )
                        if is_move_neighbor:
                            ctx_kind = "movement_context"
                        elif is_combat_neighbor:
                            ctx_kind = "combat_context"
                        else:
                            ctx_kind = "field"
                        side_tag = "pre_movement_context" if idx < nearest_j else "post_movement_context"
                        updated = ParsedRow(
                            group=row.group,
                            folder_name=row.folder_name,
                            session_key=row.session_key,
                            order=row.order,
                            t=row.t,
                            segment=row.segment,
                            frame_rel=row.frame_rel,
                            frame_path=row.frame_path,
                            sha256=row.sha256,
                            kind=ctx_kind,
                            context=tuple(sorted(set(row.context) | {ctx_kind, side_tag})),
                            actions=row.actions,
                            action_mask=row.action_mask,
                            cursor_xy=row.cursor_xy,
                            activity=row.activity,
                            has_label=row.has_label,
                            ctrl=row.ctrl,
                            raw_kind=row.raw_kind,
                        )
                        selected_rows.append((updated, idx == 0))
                    else:
                        selected_rows.append((row, idx == 0))
                else:
                    pure_idle_in_session += 1

        counts["pure_idle_frames"] += pure_idle_in_session
        if not selected_rows:
            if pure_idle_in_session > 0:
                counts["pure_idle_sessions"] += 1
            continue

        def _decode_item(pair: tuple[ParsedRow, bool]) -> tuple[ParsedRow, bool, str | None, np.ndarray | None, str | None]:
            row_item, is_start = pair
            err, chw, phash = _decode_and_sanitize_frame(row_item)
            return row_item, is_start, err, chw, phash

        with ThreadPoolExecutor(max_workers=workers) as pool:
            decoded = list(pool.map(_decode_item, selected_rows))

        kept: list[KeptFrame] = []
        gap = True
        for row_item, is_start, err, chw, phash in decoded:
            if err is not None or chw is None or phash is None:
                counts[err or "invalid_frames"] += 1
                gap = True
                continue
            rgb_idx = store.add(chw)
            kept.append(
                KeptFrame(
                    session_key=row_item.session_key,
                    group=row_item.group,
                    folder_name=row_item.folder_name,
                    order=row_item.order,
                    t=row_item.t,
                    frame_rel=row_item.frame_rel,
                    frame_path=row_item.frame_path,
                    sha256=row_item.sha256,
                    pixel_hash=phash,
                    kind=row_item.kind,
                    context=row_item.context,
                    actions=row_item.actions,
                    action_mask=row_item.action_mask,
                    cursor_xy=row_item.cursor_xy,
                    ctrl=row_item.ctrl,
                    reset_diff=gap or is_start,
                    rgb_index=rgb_idx,
                )
            )
            gap = False

        if not kept:
            continue

        sess_sig = tuple(f.sha256 for f in kept)
        if sess_sig in seen_session_sigs:
            counts["duplicate_sessions"] += 1
            continue
        seen_session_sigs.add(sess_sig)

        primary_kind = Counter(f.kind for f in kept).most_common(1)[0][0]
        source_stats[sess["group"]]["usable_sessions"] += 1
        usable_sessions.append(
            {
                "session_key": sess["session_key"],
                "group": sess["group"],
                "folder_name": sess["folder_name"],
                "primary_kind": primary_kind,
                "frames": kept,
                "hashes": {f.sha256 for f in kept},
                "pixel_hashes": {f.pixel_hash for f in kept},
            }
        )

    usable_sessions.sort(key=lambda s: s["session_key"].casefold())
    return usable_sessions


def _frozen_folder_id(session_key: str) -> str:
    return session_key.replace("/", "__")


def _scan_frozen_activity_exam(sessions_base: Path, session_keys: list[str]) -> dict[str, Any]:
    if (
        not isinstance(session_keys, list)
        or not session_keys
        or not all(isinstance(k, str) and "/" in k for k in session_keys)
        or len({k.casefold() for k in session_keys}) != len(session_keys)
    ):
        raise ValueError("Invalid frozen activity exam session list")
    files: dict[str, str] = {}
    excluded_hashes: set[str] = set()
    total_frames = 0
    for key in sorted(session_keys, key=str.casefold):
        folder_id = _frozen_folder_id(key)
        folder = _safe_child(sessions_base, folder_id)
        manifest = _safe_child(folder, "manifest.jsonl")
        raw_manifest = manifest.read_bytes()
        rel_m = manifest.relative_to(sessions_base).as_posix()
        files[rel_m] = _sha256_bytes(raw_manifest)
        lines = [ln for ln in raw_manifest.splitlines() if ln.strip()]
        if not lines:
            raise ValueError(f"Empty frozen activity exam manifest: {key}")
        frames_dir = _safe_child(folder, "frames")
        for line in lines:
            row = _strict_json_loads(line)
            rel_frame = row["frame"]
            parts = rel_frame.replace("\\", "/").split("/")
            if len(parts) != 2 or parts[0] != "frames" or not parts[1].lower().endswith(".jpg"):
                raise ValueError(f"Invalid frozen activity exam frame path: {key}")
            img_path = _safe_child(frames_dir, parts[1])
            rel_img = img_path.relative_to(sessions_base).as_posix()
            if rel_img not in files:
                digest = _sha256_bytes(img_path.read_bytes())
                files[rel_img] = digest
                excluded_hashes.add(digest)
            else:
                excluded_hashes.add(files[rel_img])
            total_frames += 1

    index: dict[str, Any] = {
        "version": SCHEMA_VERSION,
        "exam_sessions": sorted(session_keys, key=str.casefold),
        "session_count": len(session_keys),
        "frames": total_frames,
        "excluded_image_hashes": sorted(excluded_hashes),
        "files": dict(sorted(files.items())),
    }
    index["exam_id"] = _sha256_bytes(_canonical_json_bytes(index))
    return index


def _load_frozen_activity_exam(
    exam_dir: Path,
    store: FrameTensorStore,
    workers: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    safe_dir = _safe_existing_dir(exam_dir)
    if safe_dir is None:
        raise ValueError("Missing frozen activity exam directory")
    index_path = _safe_existing_file(safe_dir / "index.json", max_bytes=MAX_INDEX_BYTES)
    if index_path is None:
        raise ValueError("Missing frozen activity exam index.json")
    stored = _strict_json_loads(index_path.read_bytes())
    if not isinstance(stored, dict) or not isinstance(stored.get("exam_sessions"), list):
        raise ValueError("Invalid frozen activity exam index")
    sessions_base = _safe_child(safe_dir, "sessions")
    recomputed = _scan_frozen_activity_exam(sessions_base, stored["exam_sessions"])
    if recomputed != stored:
        raise ValueError("Frozen activity exam checksum mismatch")

    exam_sessions: list[dict[str, Any]] = []
    for key in stored["exam_sessions"]:
        group, folder_name = key.split("/", 1)
        folder = _safe_child(sessions_base, _frozen_folder_id(key))
        manifest = _safe_child(folder, "manifest.jsonl")
        frames_dir = _safe_child(folder, "frames")
        rows: list[ParsedRow] = []
        for order, line in enumerate(manifest.read_bytes().splitlines()):
            if not line.strip():
                continue
            row = _strict_json_loads(line)
            parts = row["frame"].replace("\\", "/").split("/")
            img_path = _safe_child(frames_dir, parts[1])
            mask_list = row["action_mask"]
            cur = row.get("cursor")
            cursor_xy = (float(cur[0]), float(cur[1])) if isinstance(cur, list) and len(cur) == 2 else None
            rows.append(
                ParsedRow(
                    group=group,
                    folder_name=folder_name,
                    session_key=key,
                    order=order,
                    t=float(row["t"]),
                    segment=row.get("segment"),
                    frame_rel=row["frame"],
                    frame_path=img_path,
                    sha256=str(row["sha256"]),
                    kind=str(row["kind"]),
                    context=tuple(row.get("context", ())),
                    actions=tuple(row.get("actions", ())),
                    action_mask=tuple(bool(x) for x in mask_list),
                    cursor_xy=cursor_xy,
                    activity=(),
                    has_label=False,
                    ctrl=row.get("ctrl"),
                    raw_kind=str(row["kind"]),
                )
            )
        kept: list[KeptFrame] = []
        for idx, row_item in enumerate(rows):
            err, chw, phash = _decode_and_sanitize_frame(row_item)
            if err is not None or chw is None or phash is None:
                raise ValueError(f"Corrupted frame in frozen activity exam: {key}")
            rgb_idx = store.add(chw)
            kept.append(
                KeptFrame(
                    session_key=key,
                    group=group,
                    folder_name=folder_name,
                    order=row_item.order,
                    t=row_item.t,
                    frame_rel=row_item.frame_rel,
                    frame_path=row_item.frame_path,
                    sha256=row_item.sha256,
                    pixel_hash=phash,
                    kind=row_item.kind,
                    context=row_item.context,
                    actions=row_item.actions,
                    action_mask=row_item.action_mask,
                    cursor_xy=row_item.cursor_xy,
                    ctrl=row_item.ctrl,
                    reset_diff=idx == 0 or bool(rows[idx].t - rows[idx - 1].t > SPAN_GAP_SECONDS),
                    rgb_index=rgb_idx,
                )
            )
        primary_kind = Counter(f.kind for f in kept).most_common(1)[0][0]
        exam_sessions.append(
            {
                "session_key": key,
                "group": group,
                "folder_name": folder_name,
                "primary_kind": primary_kind,
                "frames": kept,
                "hashes": {f.sha256 for f in kept},
                "pixel_hashes": {f.pixel_hash for f in kept},
            }
        )
    return stored, exam_sessions


def _verify_frozen_exam_metadata_only(exam_dir: Path) -> dict[str, Any] | None:
    if not os.path.lexists(exam_dir):
        return None
    safe_dir = _safe_existing_dir(exam_dir)
    if safe_dir is None:
        return None
    index_path = _safe_existing_file(safe_dir / "index.json", max_bytes=MAX_INDEX_BYTES)
    if index_path is None:
        raise ValueError("Missing frozen activity exam index.json")
    stored = _strict_json_loads(index_path.read_bytes())
    if not isinstance(stored, dict) or not isinstance(stored.get("exam_sessions"), list):
        raise ValueError("Invalid frozen activity exam index")
    sessions_base = _safe_child(safe_dir, "sessions")
    recomputed = _scan_frozen_activity_exam(sessions_base, stored["exam_sessions"])
    if recomputed != stored:
        raise ValueError("Frozen activity exam checksum mismatch")
    return stored


def _freeze_activity_exam(exam_dir: Path, exam_sessions: list[dict[str, Any]]) -> dict[str, Any]:
    keys = [s["session_key"] for s in exam_sessions]
    with tempfile.TemporaryDirectory(dir=exam_dir.parent) as tmp:
        stage = Path(tmp) / "activity_exam"
        sessions_base = stage / "sessions"
        sessions_base.mkdir(parents=True)
        for sess in exam_sessions:
            folder_id = _frozen_folder_id(sess["session_key"])
            s_dir = sessions_base / folder_id
            f_dir = s_dir / "frames"
            f_dir.mkdir(parents=True)
            manifest_lines: list[bytes] = []
            written: set[str] = set()
            for idx, frame in enumerate(sess["frames"]):
                raw = frame.frame_path.read_bytes()
                if _sha256_bytes(raw) != frame.sha256:
                    raise ValueError("Source frame changed during activity exam freeze")
                rel = f"frames/{idx + 1:08d}.jpg"
                if rel not in written:
                    (s_dir / rel).write_bytes(raw)
                    written.add(rel)
                entry = {
                    "t": frame.t,
                    "frame": rel,
                    "sha256": frame.sha256,
                    "kind": frame.kind,
                    "context": list(frame.context),
                    "actions": list(frame.actions),
                    "action_mask": list(frame.action_mask),
                    "cursor": list(frame.cursor_xy) if frame.cursor_xy is not None else None,
                    "ctrl": frame.ctrl,
                }
                manifest_lines.append(_canonical_json_bytes(entry))
            (s_dir / "manifest.jsonl").write_bytes(b"\n".join(manifest_lines) + b"\n")
        index = _scan_frozen_activity_exam(sessions_base, keys)
        (stage / "index.json").write_bytes(_pretty_json_bytes(index))
        stage.rename(exam_dir)
    return index


def _stratified_session_split(
    sessions: list[dict[str, Any]],
    ratio: float,
    salt: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sess in sessions:
        by_kind[sess["primary_kind"]].append(sess)

    train_out: list[dict[str, Any]] = []
    hold_out: list[dict[str, Any]] = []

    for kind in sorted(by_kind):
        group = sorted(
            by_kind[kind],
            key=lambda s: _sha256_bytes(f"{salt}:{s['session_key']}".encode("utf-8")),
        )
        if len(group) < 2:
            train_out.extend(group)
            continue
        n_hold = max(1, int(round(len(group) * ratio)))
        n_hold = min(n_hold, len(group) - 1)
        hold_out.extend(group[:n_hold])
        train_out.extend(group[n_hold:])

    if not hold_out and len(train_out) >= 2:
        ordered = sorted(
            train_out,
            key=lambda s: _sha256_bytes(f"{salt}:fallback:{s['session_key']}".encode("utf-8")),
        )
        hold_out = [ordered[0]]
        train_out = ordered[1:]

    train_out.sort(key=lambda s: s["session_key"].casefold())
    hold_out.sort(key=lambda s: s["session_key"].casefold())
    return train_out, hold_out


def _cursor_bin(cursor_xy: tuple[float, float] | None) -> tuple[int, int] | None:
    if cursor_xy is None:
        return None
    return (int(round(cursor_xy[0] * 100.0)), int(round(cursor_xy[1] * 100.0)))


def _deduplicate_split(
    sessions: list[dict[str, Any]],
    *,
    blocked_hashes: set[str],
    blocked_pixel_hashes: set[str],
    counts: dict[str, int],
) -> tuple[list[list[KeptFrame]], set[str], set[str], int]:
    sequences: list[list[KeptFrame]] = []
    kept_hashes: set[str] = set()
    kept_pixels: set[str] = set()
    seen_exact_sigs: set[tuple[Any, ...]] = set()
    seen_images_in_split: set[str] = set()
    preserved_contextual = 0

    for sess in sorted(sessions, key=lambda s: s["session_key"].casefold()):
        seq: list[KeptFrame] = []
        gap = True
        for frame in sess["frames"]:
            if frame.sha256 in blocked_hashes or frame.pixel_hash in blocked_pixel_hashes:
                counts["cross_split_overlap_frames"] += 1
                gap = True
                continue
            sig = (
                frame.sha256,
                frame.kind,
                frame.context,
                frame.actions,
                frame.ctrl,
                _cursor_bin(frame.cursor_xy),
            )
            if sig in seen_exact_sigs:
                counts["conservative_duplicate_frames"] += 1
                gap = True
                continue
            if frame.sha256 in seen_images_in_split:
                preserved_contextual += 1
            seen_exact_sigs.add(sig)
            seen_images_in_split.add(frame.sha256)
            kept_hashes.add(frame.sha256)
            kept_pixels.add(frame.pixel_hash)
            seq.append(
                KeptFrame(
                    session_key=frame.session_key,
                    group=frame.group,
                    folder_name=frame.folder_name,
                    order=frame.order,
                    t=frame.t,
                    frame_rel=frame.frame_rel,
                    frame_path=frame.frame_path,
                    sha256=frame.sha256,
                    pixel_hash=frame.pixel_hash,
                    kind=frame.kind,
                    context=frame.context,
                    actions=frame.actions,
                    action_mask=frame.action_mask,
                    cursor_xy=frame.cursor_xy,
                    ctrl=frame.ctrl,
                    reset_diff=gap or frame.reset_diff,
                    rgb_index=frame.rgb_index,
                )
            )
            gap = False
        if seq:
            sequences.append(seq)

    return sequences, kept_hashes, kept_pixels, preserved_contextual


def _build_windows(
    sequences: list[list[KeptFrame]],
    *,
    stride: int,
) -> list[list[KeptFrame]]:
    windows: list[list[KeptFrame]] = []
    for seq in sequences:
        n = len(seq)
        if n <= WINDOW_LEN:
            windows.append(seq)
            continue
        pos = 0
        while pos < n:
            end = min(n, pos + WINDOW_LEN)
            windows.append(seq[pos:end])
            if end == n:
                break
            pos += stride
    return windows


def _collate_windows(
    windows: list[list[KeptFrame]],
    store: FrameTensorStore,
    kind_to_idx: dict[str, int],
) -> dict[str, torch.Tensor]:
    bsz = len(windows)
    max_t = max(len(w) for w in windows)
    num_actions = len(ACTION_VOCAB)

    frames_np = np.zeros((bsz, max_t, 4, IMG_H, IMG_W), dtype=np.float32)
    meta_np = np.zeros((bsz, max_t, 2), dtype=np.float32)
    valid_np = np.zeros((bsz, max_t), dtype=np.bool_)
    kind_np = np.full((bsz, max_t), -100, dtype=np.int64)
    act_tgt_np = np.zeros((bsz, max_t, num_actions), dtype=np.float32)
    act_mask_np = np.zeros((bsz, max_t, num_actions), dtype=np.bool_)
    cur_tgt_np = np.zeros((bsz, max_t, 2), dtype=np.float32)
    cur_mask_np = np.zeros((bsz, max_t), dtype=np.bool_)

    for b, win in enumerate(windows):
        prev_gray: np.ndarray | None = None
        prev_t: float | None = None
        for t_idx, frame in enumerate(win):
            rgb = store.get(frame.rgb_index).astype(np.float32) / 255.0
            gray = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
            if prev_gray is None or frame.reset_diff or t_idx == 0:
                diff = np.zeros((IMG_H, IMG_W), dtype=np.float32)
                dt_norm = 0.0
                is_start = 1.0
            else:
                diff = np.abs(gray - prev_gray)
                dt = max(0.0, frame.t - (prev_t if prev_t is not None else frame.t))
                dt_norm = min(1.0, dt / SPAN_GAP_SECONDS)
                is_start = 0.0
            prev_gray = gray
            prev_t = frame.t

            frames_np[b, t_idx, :3] = rgb
            frames_np[b, t_idx, 3] = diff
            meta_np[b, t_idx, 0] = dt_norm
            meta_np[b, t_idx, 1] = is_start
            valid_np[b, t_idx] = True
            kind_np[b, t_idx] = kind_to_idx.get(frame.kind, -100)
            for a_name in frame.actions:
                a_idx = ACTION_TO_IDX.get(a_name)
                if a_idx is not None:
                    act_tgt_np[b, t_idx, a_idx] = 1.0
            act_mask_np[b, t_idx] = np.asarray(frame.action_mask, dtype=np.bool_)
            if frame.cursor_xy is not None:
                cur_tgt_np[b, t_idx, 0] = frame.cursor_xy[0]
                cur_tgt_np[b, t_idx, 1] = frame.cursor_xy[1]
                cur_mask_np[b, t_idx] = True

    return {
        "frames": torch.from_numpy(frames_np),
        "meta": torch.from_numpy(meta_np),
        "valid": torch.from_numpy(valid_np),
        "kind": torch.from_numpy(kind_np),
        "action_target": torch.from_numpy(act_tgt_np),
        "action_mask": torch.from_numpy(act_mask_np),
        "cursor_target": torch.from_numpy(cur_tgt_np),
        "cursor_mask": torch.from_numpy(cur_mask_np),
    }


def _resolve_device(requested: str) -> torch.device:
    req = str(requested or "cpu").strip().lower()
    if req == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(req)


def _compute_baselines(
    train_sequences: list[list[KeptFrame]],
    exam_sequences: list[list[KeptFrame]],
) -> dict[str, Any]:
    train_frames = [f for seq in train_sequences for f in seq]
    exam_frames = [f for seq in exam_sequences for f in seq]

    kind_counts = Counter(f.kind for f in train_frames)
    majority_kind = kind_counts.most_common(1)[0][0] if kind_counts else ""
    maj_hits = sum(1 for f in exam_frames if f.kind == majority_kind)
    maj_acc = maj_hits / max(1, len(exam_frames))

    train_cursors = [f.cursor_xy for f in train_frames if f.cursor_xy is not None]
    mean_cx = sum(c[0] for c in train_cursors) / len(train_cursors) if train_cursors else 0.5
    mean_cy = sum(c[1] for c in train_cursors) / len(train_cursors) if train_cursors else 0.5
    exam_cursors = [f.cursor_xy for f in exam_frames if f.cursor_xy is not None]
    if exam_cursors:
        mean_cur_mae = sum(
            (abs(c[0] - mean_cx) + abs(c[1] - mean_cy)) * 0.5 for c in exam_cursors
        ) / len(exam_cursors)
    else:
        mean_cur_mae = None

    return {
        "majority_kind": majority_kind,
        "majority_kind_accuracy": round(float(maj_acc), 5),
        "all_zero_action_f1": 0.0,
        "mean_cursor_xy": [round(float(mean_cx), 5), round(float(mean_cy), 5)],
        "mean_cursor_mae": round(float(mean_cur_mae), 5) if mean_cur_mae is not None else None,
    }


def _evaluate_model(
    model: ActivitySequenceNet,
    sequences: list[list[KeptFrame]],
    store: FrameTensorStore,
    kinds: list[str],
    device: torch.device,
) -> dict[str, Any]:
    kind_to_idx = {k: i for i, k in enumerate(kinds)}
    model.eval()
    total_frames = 0
    correct_kind = 0
    uncertain_count = 0
    tp_by_kind: Counter[str] = Counter()
    pred_by_kind: Counter[str] = Counter()
    true_by_kind: Counter[str] = Counter()

    act_tp = 0
    act_fp = 0
    act_fn = 0
    act_exact = 0
    act_sup_frames = 0

    cur_abs_sum = 0.0
    cur_sup_frames = 0

    per_kind_stats: dict[str, dict[str, Any]] = {}

    def _pk(k: str) -> dict[str, Any]:
        return per_kind_stats.setdefault(
            k,
            {
                "exam_frames": 0,
                "correct": 0,
                "act_tp": 0,
                "act_fp": 0,
                "act_fn": 0,
                "act_sup_frames": 0,
                "cur_abs_sum": 0.0,
                "cur_sup_frames": 0,
            },
        )

    with torch.inference_mode():
        for seq in sequences:
            windows = _build_windows([seq], stride=WINDOW_LEN)
            for win in windows:
                batch = _collate_windows([win], store, kind_to_idx)
                k_logits, a_logits, c_pred = model(
                    batch["frames"].to(device),
                    batch["meta"].to(device),
                )
                k_probs = torch.softmax(k_logits[0], dim=-1).cpu().numpy()
                a_probs = torch.sigmoid(a_logits[0]).cpu().numpy()
                c_np = c_pred[0].cpu().numpy()
                a_tgt = batch["action_target"][0].numpy()
                a_msk = batch["action_mask"][0].numpy()

                for i, frame in enumerate(win):
                    total_frames += 1
                    true_kind = frame.kind
                    true_by_kind[true_kind] += 1
                    pk = _pk(true_kind)
                    pk["exam_frames"] += 1

                    pred_idx = int(np.argmax(k_probs[i]))
                    pred_conf = float(k_probs[i, pred_idx])
                    pred_kind = kinds[pred_idx]
                    pred_by_kind[pred_kind] += 1
                    if pred_conf < UNCERTAIN_CONFIDENCE_THRESHOLD:
                        uncertain_count += 1
                    if pred_kind == true_kind:
                        correct_kind += 1
                        tp_by_kind[true_kind] += 1
                        pk["correct"] += 1

                    mask_row = a_msk[i]
                    if bool(mask_row.any()):
                        act_sup_frames += 1
                        pk["act_sup_frames"] += 1
                        pred_bin = a_probs[i][mask_row] >= 0.5
                        true_bin = a_tgt[i][mask_row] >= 0.5
                        tp_i = int(np.logical_and(pred_bin, true_bin).sum())
                        fp_i = int(np.logical_and(pred_bin, ~true_bin).sum())
                        fn_i = int(np.logical_and(~pred_bin, true_bin).sum())
                        act_tp += tp_i
                        act_fp += fp_i
                        act_fn += fn_i
                        pk["act_tp"] += tp_i
                        pk["act_fp"] += fp_i
                        pk["act_fn"] += fn_i
                        if bool(np.array_equal(pred_bin, true_bin)):
                            act_exact += 1

                    if frame.cursor_xy is not None:
                        cur_sup_frames += 1
                        pk["cur_sup_frames"] += 1
                        err = 0.5 * (
                            abs(float(c_np[i, 0]) - frame.cursor_xy[0])
                            + abs(float(c_np[i, 1]) - frame.cursor_xy[1])
                        )
                        cur_abs_sum += err
                        pk["cur_abs_sum"] += err

    ctx_acc = correct_kind / max(1, total_frames)
    present_true = [k for k, cnt in true_by_kind.items() if cnt > 0]
    f1s: list[float] = []
    for k in present_true:
        tp = tp_by_kind[k]
        denom = pred_by_kind[k] + true_by_kind[k]
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    macro_f1 = sum(f1s) / max(1, len(f1s))

    if act_sup_frames > 0:
        a_denom = 2 * act_tp + act_fp + act_fn
        action_micro_f1 = (2.0 * act_tp / a_denom) if a_denom > 0 else 1.0
        action_exact = act_exact / act_sup_frames
    else:
        action_micro_f1 = None
        action_exact = None

    cursor_mae = (cur_abs_sum / cur_sup_frames) if cur_sup_frames > 0 else None

    comp_num = 0.45 * ctx_acc + 0.20 * macro_f1
    comp_den = 0.65
    if action_micro_f1 is not None:
        comp_num += 0.20 * action_micro_f1
        comp_den += 0.20
    if cursor_mae is not None:
        comp_num += 0.15 * max(0.0, 1.0 - 2.0 * cursor_mae)
        comp_den += 0.15
    composite = comp_num / max(1e-9, comp_den)

    by_kind_eval: dict[str, dict[str, Any]] = {}
    for k, st in sorted(per_kind_stats.items()):
        a_f1: float | None = None
        if st["act_sup_frames"] > 0:
            d = 2 * st["act_tp"] + st["act_fp"] + st["act_fn"]
            a_f1 = round((2.0 * st["act_tp"] / d) if d > 0 else 1.0, 5)
        c_mae: float | None = None
        if st["cur_sup_frames"] > 0:
            c_mae = round(st["cur_abs_sum"] / st["cur_sup_frames"], 5)
        by_kind_eval[k] = {
            "exam_frames": st["exam_frames"],
            "context_accuracy": round(st["correct"] / max(1, st["exam_frames"]), 5),
            "action_f1": a_f1,
            "action_supervised_frames": st["act_sup_frames"],
            "cursor_mae": c_mae,
            "cursor_supervised_frames": st["cur_sup_frames"],
        }

    return {
        "composite_score": round(float(composite), 5),
        "context_accuracy": round(float(ctx_acc), 5),
        "context_macro_f1": round(float(macro_f1), 5),
        "action_micro_f1": round(float(action_micro_f1), 5) if action_micro_f1 is not None else None,
        "action_exact_match": round(float(action_exact), 5) if action_exact is not None else None,
        "action_supervised_frames": act_sup_frames,
        "cursor_mae": round(float(cursor_mae), 5) if cursor_mae is not None else None,
        "cursor_supervised_frames": cur_sup_frames,
        "uncertain_context_rate": round(float(uncertain_count / max(1, total_frames)), 5),
        "by_kind_eval": by_kind_eval,
    }


def _train_model(
    fit_sequences: list[list[KeptFrame]],
    tuning_sequences: list[list[KeptFrame]],
    store: FrameTensorStore,
    kinds: list[str],
    device: torch.device,
    *,
    epochs: int,
    batch_size: int,
    seed: int,
    max_windows_per_epoch: int,
) -> tuple[ActivitySequenceNet, dict[str, Any]]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    kind_to_idx = {k: i for i, k in enumerate(kinds)}
    total_fit_frames = 0
    for seq in fit_sequences:
        for frame in seq:
            frame.fit_frame_id = total_fit_frames
            total_fit_frames += 1

    first_pass_windows = _build_windows(fit_sequences, stride=WINDOW_LEN)
    if not first_pass_windows or total_fit_frames <= 0:
        raise ValueError("No training windows available")

    cap = max(1, int(max_windows_per_epoch))
    if len(first_pass_windows) <= cap:
        overlap_windows = _build_windows(fit_sequences, stride=max(1, WINDOW_LEN // 2))
        refinement_pool = overlap_windows if len(overlap_windows) <= cap else first_pass_windows
    else:
        refinement_pool = first_pass_windows

    kind_counts = Counter(f.kind for seq in fit_sequences for f in seq)
    weights = []
    total_f = sum(kind_counts.values())
    for k in kinds:
        cnt = kind_counts.get(k, 0)
        weights.append(math.sqrt(total_f / max(1, cnt)) if cnt > 0 else 0.0)
    w_mean = sum(w for w in weights if w > 0) / max(1, sum(1 for w in weights if w > 0))
    norm_weights = [min(5.0, w / max(1e-6, w_mean)) if w > 0 else 1.0 for w in weights]
    kind_weight_t = torch.tensor(norm_weights, dtype=torch.float32, device=device)

    pos_counts = np.zeros(len(ACTION_VOCAB), dtype=np.float64)
    sup_counts = np.zeros(len(ACTION_VOCAB), dtype=np.float64)
    for seq in fit_sequences:
        for frame in seq:
            mask_arr = np.asarray(frame.action_mask, dtype=np.bool_)
            sup_counts += mask_arr.astype(np.float64)
            for a_name in frame.actions:
                idx = ACTION_TO_IDX.get(a_name)
                if idx is not None and mask_arr[idx]:
                    pos_counts[idx] += 1.0
    neg_counts = np.maximum(0.0, sup_counts - pos_counts)
    pos_weight_arr = np.clip(
        np.where(pos_counts > 0, neg_counts / np.maximum(1.0, pos_counts), 1.0),
        1.0,
        6.0,
    )
    pos_weight_t = torch.tensor(pos_weight_arr, dtype=torch.float32, device=device)

    model = ActivitySequenceNet(num_kinds=len(kinds), num_actions=len(ACTION_VOCAB)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    fit_kinds = {f.kind for seq in fit_sequences for f in seq}
    tune_kinds = {f.kind for seq in tuning_sequences for f in seq}
    use_tuning_selection = bool(
        tuning_sequences and len(tune_kinds) >= max(1, math.ceil(len(fit_kinds) * 0.5))
    )

    if len(first_pass_windows) >= max(1, int(batch_size)) * 4:
        effective_batch = max(1, int(batch_size))
    else:
        effective_batch = max(1, min(int(batch_size), max(2, len(first_pass_windows) // 4)))

    rng = random.Random(seed)
    refinement_queue: list[list[KeptFrame]] = []
    best_state = deepcopy(model.state_dict())
    best_score = -1.0
    best_loss = float("inf")
    best_epoch = 1
    selected_epoch_unique = 0
    cumulative_seen_ids: set[int] = set()
    total_opt_windows = 0
    total_opt_steps = 0
    refinement_epochs_capped = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, max(1, epochs) + 1):
        model.train()
        if epoch == 1:
            epoch_windows = list(first_pass_windows)
            rng.shuffle(epoch_windows)
            pass_type = "full_first_pass"
        else:
            if len(refinement_pool) > cap:
                refinement_epochs_capped += 1
                pass_type = "capped_refinement"
                epoch_windows = []
                while len(epoch_windows) < cap:
                    if not refinement_queue:
                        refinement_queue = list(refinement_pool)
                        rng.shuffle(refinement_queue)
                    need = cap - len(epoch_windows)
                    epoch_windows.extend(refinement_queue[:need])
                    refinement_queue = refinement_queue[need:]
            else:
                pass_type = "full_refinement"
                epoch_windows = list(refinement_pool)
                rng.shuffle(epoch_windows)

        loss_sum = 0.0
        step_count = 0
        epoch_seen_ids: set[int] = set()
        for start in range(0, len(epoch_windows), effective_batch):
            chunk = epoch_windows[start : start + effective_batch]
            batch = _collate_windows(chunk, store, kind_to_idx)
            frames_t = batch["frames"].to(device)
            meta_t = batch["meta"].to(device)
            valid_t = batch["valid"].to(device)
            kind_t = batch["kind"].to(device)
            act_tgt_t = batch["action_target"].to(device)
            act_msk_t = batch["action_mask"].to(device)
            cur_tgt_t = batch["cursor_target"].to(device)
            cur_msk_t = batch["cursor_mask"].to(device)

            optimizer.zero_grad(set_to_none=True)
            k_logits, a_logits, c_pred = model(frames_t, meta_t)

            k_valid = valid_t & kind_t.ge(0)
            loss = torch.zeros((), dtype=torch.float32, device=device)
            if k_valid.any():
                loss = loss + nn.functional.cross_entropy(
                    k_logits[k_valid],
                    kind_t[k_valid],
                    weight=kind_weight_t,
                )

            a_valid = valid_t.unsqueeze(-1) & act_msk_t
            if a_valid.any():
                bce = nn.functional.binary_cross_entropy_with_logits(
                    a_logits,
                    act_tgt_t,
                    pos_weight=pos_weight_t,
                    reduction="none",
                )
                loss = loss + 0.75 * (bce[a_valid].mean())

            c_valid = valid_t & cur_msk_t
            if c_valid.any():
                loss = loss + 2.0 * nn.functional.smooth_l1_loss(
                    c_pred[c_valid],
                    cur_tgt_t[c_valid],
                    beta=0.05,
                )

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            loss_sum += float(loss.item())
            step_count += 1
            for win in chunk:
                for frame in win:
                    if frame.fit_frame_id >= 0:
                        epoch_seen_ids.add(frame.fit_frame_id)

        cumulative_seen_ids.update(epoch_seen_ids)
        total_opt_windows += len(epoch_windows)
        total_opt_steps += step_count
        scheduler.step()
        avg_loss = loss_sum / max(1, step_count)
        cum_cov = round(len(cumulative_seen_ids) / max(1, total_fit_frames), 6)
        row: dict[str, Any] = {
            "epoch": epoch,
            "pass_type": pass_type,
            "optimization_windows": len(epoch_windows),
            "optimization_steps": step_count,
            "unique_fit_frames_in_epoch": len(epoch_seen_ids),
            "cumulative_unique_fit_frames": len(cumulative_seen_ids),
            "cumulative_fit_coverage": cum_cov,
            "train_loss": round(avg_loss, 5),
        }

        if use_tuning_selection:
            tune_eval = _evaluate_model(model, tuning_sequences, store, kinds, device)
            score = tune_eval["composite_score"]
            row["tuning_score"] = score
            if score > best_score:
                best_score = score
                best_epoch = epoch
                selected_epoch_unique = len(cumulative_seen_ids)
                best_state = deepcopy(model.state_dict())
        else:
            if tuning_sequences:
                tune_eval = _evaluate_model(model, tuning_sequences, store, kinds, device)
                row["tuning_score"] = tune_eval["composite_score"]
            if avg_loss < best_loss:
                best_loss = avg_loss
                best_epoch = epoch
                selected_epoch_unique = len(cumulative_seen_ids)
                best_state = deepcopy(model.state_dict())
        history.append(row)

    model.load_state_dict(best_state)
    model.cpu().eval()
    return model, {
        "epochs": int(epochs),
        "best_epoch": int(best_epoch),
        "batch_size": int(batch_size),
        "effective_batch_size": int(effective_batch),
        "seed": int(seed),
        "full_first_pass_guaranteed": True,
        "max_windows_per_epoch": int(cap),
        "total_fit_frames": int(total_fit_frames),
        "unique_fit_frames_optimized": int(len(cumulative_seen_ids)),
        "fit_frame_coverage": round(len(cumulative_seen_ids) / max(1, total_fit_frames), 6),
        "selected_epoch_unique_fit_frames": int(selected_epoch_unique),
        "selected_epoch_fit_coverage": round(selected_epoch_unique / max(1, total_fit_frames), 6),
        "first_pass_windows": int(len(first_pass_windows)),
        "total_optimization_windows": int(total_opt_windows),
        "total_optimization_steps": int(total_opt_steps),
        "refinement_epochs_capped": int(refinement_epochs_capped),
        "selection_mode": "tuning_sessions" if use_tuning_selection else "best_train_loss",
        "param_count": sum(p.numel() for p in model.parameters()),
        "epoch_history": history,
    }


def _load_existing_evaluation(out_dir: Path) -> dict[str, Any] | None:
    eval_path = out_dir / "evaluation.json"
    if not os.path.lexists(eval_path):
        return None
    try:
        safe = _safe_existing_file(eval_path, max_bytes=MAX_INDEX_BYTES)
        if safe is None:
            return None
        data = _strict_json_loads(safe.read_bytes())
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _existing_model_sha(out_dir: Path) -> str | None:
    model_path = out_dir / "model.pt"
    if not os.path.lexists(model_path):
        return None
    try:
        safe = _safe_existing_file(model_path, max_bytes=512 * 1024 * 1024)
        if safe is None:
            return None
        return _sha256_file(safe)
    except (OSError, ValueError):
        return None


def _build_exclusions_block(
    counts: dict[str, int],
    prior_exams: dict[str, Any],
    preserved_contextual: int,
) -> dict[str, Any]:
    session_keys = (
        "pure_idle_sessions",
        "prior_frozen_exam_sessions",
        "unsafe_path_sessions",
        "duplicate_sessions",
    )
    frame_keys = (
        "pure_idle_frames",
        "prior_frozen_exam_frames",
        "unsafe_path_frames",
        "invalid_manifest_rows",
        "invalid_frames",
        "sensitive_or_freeform_rows",
        "unmasked_frames",
        "reward_or_feedback_rows",
        "synthetic_rows",
        "cross_split_overlap_frames",
        "conservative_duplicate_frames",
    )
    return {
        "total_excluded_sessions": sum(counts[k] for k in session_keys),
        "total_excluded_frames": sum(counts[k] for k in frame_keys),
        "counts": dict(sorted(counts.items())),
        "reasons": dict(sorted(EXCLUSION_REASONS.items())),
        "prior_frozen_exam_sources": prior_exams["sources"],
        "known_frozen_hashes_count": len(prior_exams["hashes"]),
        "known_frozen_folders_count": len(prior_exams["global_folders"]),
        "preserved_contextual_same_image_frames": int(preserved_contextual),
    }


def _build_by_kind_summary(
    fit_sequences: list[list[KeptFrame]],
    tuning_sequences: list[list[KeptFrame]],
    exam_sequences: list[list[KeptFrame]],
    by_kind_eval: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    train_counts = Counter(f.kind for seq in fit_sequences for f in seq)
    tuning_counts = Counter(f.kind for seq in tuning_sequences for f in seq)
    exam_counts = Counter(f.kind for seq in exam_sequences for f in seq)
    all_kinds = sorted(set(train_counts) | set(tuning_counts) | set(exam_counts))

    result: dict[str, dict[str, Any]] = {}
    for k in all_kinds:
        ev = by_kind_eval.get(k, {})
        result[k] = {
            "train_frames": int(train_counts.get(k, 0)),
            "tuning_frames": int(tuning_counts.get(k, 0)),
            "exam_frames": int(exam_counts.get(k, 0)),
            "context_accuracy": ev.get("context_accuracy"),
            "action_f1": ev.get("action_f1"),
            "action_supervised_frames": int(ev.get("action_supervised_frames", 0)),
            "cursor_mae": ev.get("cursor_mae"),
            "cursor_supervised_frames": int(ev.get("cursor_supervised_frames", 0)),
            "supported": bool(exam_counts.get(k, 0) > 0),
        }
    return result


@contextmanager
def _bounded_threads():
    prev_torch = torch.get_num_threads()
    prev_cv = cv2.getNumThreads()
    try:
        torch.set_num_threads(min(4, max(1, os.cpu_count() or 1)))
        cv2.setNumThreads(min(4, max(1, os.cpu_count() or 1)))
        yield
    finally:
        torch.set_num_threads(prev_torch)
        cv2.setNumThreads(prev_cv)


def run(
    root: Path,
    out: Path,
    device: str = "cpu",
    *,
    epochs: int = 12,
    batch_size: int = 8,
    seed: int = 42,
    max_windows_per_epoch: int = DEFAULT_MAX_WINDOWS_PER_EPOCH,
    extra_exam_roots: Sequence[Path] | None = None,
) -> dict[str, Any]:
    started = time.time()
    root_path = Path(root).resolve(strict=True)
    if not root_path.is_dir():
        raise ValueError(f"Training root is not a directory: {root_path}")
    out_path = Path(out).resolve()
    if out_path == root_path or out_path.is_relative_to(root_path):
        raise ValueError("Output directory must be outside training root")
    out_path.mkdir(parents=True, exist_ok=True)

    exam_dir = _safe_child(out_path, "activity_exam")
    frozen_meta = _verify_frozen_exam_metadata_only(exam_dir)
    prior_exams = _collect_prior_frozen_exams(root_path, out_path, extra_exam_roots=extra_exam_roots)

    if frozen_meta is not None:
        frozen_h = set(frozen_meta.get("excluded_image_hashes", ()))
        if frozen_h & prior_exams["hashes"]:
            raise ValueError("Frozen activity exam overlaps prior frozen exam hashes")

    workers = min(8, max(1, os.cpu_count() or 4))
    raw_sessions, counts, source_stats = _scan_manifest_metadata(root_path, prior_exams, workers)
    input_fingerprint = _compute_input_fingerprint(
        raw_sessions,
        prior_exams,
        frozen_meta["exam_id"] if frozen_meta is not None else None,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        max_windows_per_epoch=max_windows_per_epoch,
    )

    prev_eval = _load_existing_evaluation(out_path)
    prev_model_sha = _existing_model_sha(out_path)
    if (
        prev_eval is not None
        and prev_model_sha is not None
        and prev_eval.get("ready") is True
        and prev_eval.get("model_sha256") == prev_model_sha
        and prev_eval.get("input_fingerprint") == input_fingerprint
        and (frozen_meta is None or prev_eval.get("exam_id") == frozen_meta["exam_id"])
    ):
        skipped = dict(prev_eval)
        skipped["status"] = "skipped_unchanged"
        skipped["skipped_unchanged"] = True
        skipped["model_promoted"] = False
        skipped["previous_model_preserved"] = True
        skipped["elapsed_seconds"] = round(time.time() - started, 3)
        _atomic_write_bytes(_safe_child(out_path, "evaluation.json"), _pretty_json_bytes(skipped))
        return skipped

    store = FrameTensorStore()
    try:
        with _bounded_threads():
            usable_sessions = _filter_pure_idle_and_decode(
                raw_sessions,
                counts,
                source_stats,
                store,
                workers,
            )

            frozen_index: dict[str, Any] | None = None
            exam_sessions: list[dict[str, Any]] = []
            if frozen_meta is not None:
                frozen_index, exam_sessions = _load_frozen_activity_exam(exam_dir, store, workers)
                exam_key_set = {s["session_key"].casefold() for s in exam_sessions}
                train_pool = [
                    s for s in usable_sessions if s["session_key"].casefold() not in exam_key_set
                ]
            else:
                if len(usable_sessions) < 2:
                    summary = _insufficient_summary(
                        root_path=root_path,
                        out_path=out_path,
                        device_requested=device,
                        input_fingerprint=input_fingerprint,
                        prev_model_sha=prev_model_sha,
                        counts=counts,
                        prior_exams=prior_exams,
                        source_stats=source_stats,
                        started=started,
                    )
                    _atomic_write_bytes(
                        _safe_child(out_path, "evaluation.json"),
                        _pretty_json_bytes(summary),
                    )
                    return summary
                train_pool, exam_sessions = _stratified_session_split(
                    usable_sessions,
                    ratio=0.22,
                    salt="poe2_activity_frozen_exam_v1",
                )
                frozen_index = _freeze_activity_exam(exam_dir, exam_sessions)
                frozen_index, exam_sessions = _load_frozen_activity_exam(exam_dir, store, workers)

            if not train_pool or not exam_sessions:
                summary = _insufficient_summary(
                    root_path=root_path,
                    out_path=out_path,
                    device_requested=device,
                    input_fingerprint=input_fingerprint,
                    prev_model_sha=prev_model_sha,
                    counts=counts,
                    prior_exams=prior_exams,
                    source_stats=source_stats,
                    started=started,
                    exam_id=frozen_index["exam_id"] if frozen_index else None,
                )
                _atomic_write_bytes(
                    _safe_child(out_path, "evaluation.json"),
                    _pretty_json_bytes(summary),
                )
                return summary

            if len(train_pool) >= 6:
                fit_sessions, tuning_sessions = _stratified_session_split(
                    train_pool,
                    ratio=0.18,
                    salt="poe2_activity_tuning_split_v1",
                )
            else:
                fit_sessions = list(train_pool)
                tuning_sessions = []

            exam_sequences, exam_hashes, exam_pixels, exam_preserved = _deduplicate_split(
                exam_sessions,
                blocked_hashes=set(),
                blocked_pixel_hashes=set(),
                counts=counts,
            )
            tuning_sequences, tuning_hashes, tuning_pixels, tuning_preserved = _deduplicate_split(
                tuning_sessions,
                blocked_hashes=exam_hashes | set(frozen_index["excluded_image_hashes"]),
                blocked_pixel_hashes=exam_pixels,
                counts=counts,
            )
            fit_sequences, fit_hashes, fit_pixels, fit_preserved = _deduplicate_split(
                fit_sessions,
                blocked_hashes=exam_hashes | tuning_hashes | set(frozen_index["excluded_image_hashes"]),
                blocked_pixel_hashes=exam_pixels | tuning_pixels,
                counts=counts,
            )

            if not fit_sequences or not exam_sequences:
                summary = _insufficient_summary(
                    root_path=root_path,
                    out_path=out_path,
                    device_requested=device,
                    input_fingerprint=input_fingerprint,
                    prev_model_sha=prev_model_sha,
                    counts=counts,
                    prior_exams=prior_exams,
                    source_stats=source_stats,
                    started=started,
                    exam_id=frozen_index["exam_id"],
                )
                _atomic_write_bytes(
                    _safe_child(out_path, "evaluation.json"),
                    _pretty_json_bytes(summary),
                )
                return summary

            if (fit_hashes | tuning_hashes) & exam_hashes:
                raise RuntimeError("Cross-split hash overlap detected after deduplication")

            for seq in fit_sequences + tuning_sequences + exam_sequences:
                if seq:
                    source_stats[seq[0].group]["kept_frames"] += len(seq)

            all_observed_kinds = sorted(
                {f.kind for seq in (fit_sequences + tuning_sequences + exam_sequences) for f in seq}
            )
            resolved_device = _resolve_device(device)
            model, train_info = _train_model(
                fit_sequences,
                tuning_sequences,
                store,
                all_observed_kinds,
                resolved_device,
                epochs=epochs,
                batch_size=batch_size,
                seed=seed,
                max_windows_per_epoch=max_windows_per_epoch,
            )

            baselines = _compute_baselines(fit_sequences + tuning_sequences, exam_sequences)
            heldout_raw = _evaluate_model(model, exam_sequences, store, all_observed_kinds, torch.device("cpu"))
            by_kind_eval = heldout_raw.pop("by_kind_eval")
            by_kind = _build_by_kind_summary(fit_sequences, tuning_sequences, exam_sequences, by_kind_eval)

            final_fingerprint = _compute_input_fingerprint(
                raw_sessions,
                prior_exams,
                frozen_index["exam_id"],
                epochs=epochs,
                batch_size=batch_size,
                seed=seed,
                max_windows_per_epoch=max_windows_per_epoch,
            )

            prev_score: float | None = None
            has_comparable_prev = (
                prev_eval is not None
                and prev_model_sha is not None
                and prev_eval.get("ready") is True
                and prev_eval.get("model_sha256") == prev_model_sha
                and prev_eval.get("exam_id") == frozen_index["exam_id"]
                and isinstance(prev_eval.get("heldout"), dict)
                and type(prev_eval["heldout"].get("composite_score")) in (int, float)
            )
            if has_comparable_prev:
                prev_score = float(prev_eval["heldout"]["composite_score"])

            candidate_score = float(heldout_raw["composite_score"])
            regressed = prev_score is not None and candidate_score < prev_score - 1e-6

            model_path = _safe_child(out_path, "model.pt")
            if regressed and prev_model_sha is not None:
                model_sha = prev_model_sha
                model_promoted = False
                previous_model_preserved = True
                status = "kept_previous_model"
            else:
                checkpoint = {
                    "version": SCHEMA_VERSION,
                    "architecture": ARCHITECTURE_NAME,
                    "role": "offline_activity_classifier",
                    "combat_policy_isolated": True,
                    "img_size": [IMG_H, IMG_W],
                    "kinds": all_observed_kinds,
                    "actions": list(ACTION_VOCAB),
                    "exam_id": frozen_index["exam_id"],
                    "input_fingerprint": final_fingerprint,
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                }
                model_sha = _atomic_save_torch(model_path, checkpoint)
                model_promoted = True
                previous_model_preserved = False
                status = "evaluated"

            exclusions_block = _build_exclusions_block(
                counts,
                prior_exams,
                exam_preserved + tuning_preserved + fit_preserved,
            )

            fit_frames_total = sum(len(s) for s in fit_sequences)
            tuning_frames_total = sum(len(s) for s in tuning_sequences)
            exam_frames_total = sum(len(s) for s in exam_sequences)
            fit_session_names = sorted(s["session_key"] for s in fit_sessions)

            summary: dict[str, Any] = {
                "version": SCHEMA_VERSION,
                "module": "vision_activity_exam",
                "role": "offline_activity_classifier",
                "offline_only": True,
                "combat_policy_isolated": True,
                "status": status,
                "ready": True,
                "skipped_unchanged": False,
                "model_promoted": model_promoted,
                "previous_model_preserved": previous_model_preserved,
                "previous_composite_score": prev_score,
                "candidate_composite_score": candidate_score,
                "device_requested": str(device),
                "device_used": str(resolved_device),
                "source_root": str(root_path),
                "out_dir": str(out_path),
                "exam_id": frozen_index["exam_id"],
                "input_fingerprint": final_fingerprint,
                "model_path": str(model_path),
                "model_sha256": model_sha,
                "fit_frames": int(fit_frames_total),
                "train_frames": int(fit_frames_total),
                "tuning_frames": int(tuning_frames_total),
                "exam_frames": int(exam_frames_total),
                "heldout_exam_frames": int(exam_frames_total),
                "unique_fit_frames_optimized": int(train_info["unique_fit_frames_optimized"]),
                "fit_frame_coverage": float(train_info["fit_frame_coverage"]),
                "optimization_windows": int(train_info["total_optimization_windows"]),
                "by_kind": by_kind,
                "exclusions": exclusions_block,
                "sources": source_stats,
                "splits": {
                    "disjoint_by_complete_sessions": True,
                    "disjoint_frame_hashes_verified": True,
                    "fit_sessions": fit_session_names,
                    "train_sessions": fit_session_names,
                    "tuning_sessions": sorted(s["session_key"] for s in tuning_sessions),
                    "exam_sessions": sorted(s["session_key"] for s in exam_sessions),
                    "fit_frames": int(fit_frames_total),
                    "tuning_frames": int(tuning_frames_total),
                    "exam_frames": int(exam_frames_total),
                },
                "architecture": {
                    "name": ARCHITECTURE_NAME,
                    "input_channels": 4,
                    "frame_size": [IMG_W, IMG_H],
                    "temporal_model": "GRU",
                    "param_count": train_info["param_count"],
                    "kinds": all_observed_kinds,
                    "actions": list(ACTION_VOCAB),
                },
                "training": train_info,
                "baselines": baselines,
                "heldout": (
                    dict(prev_eval["heldout"])
                    if (status == "kept_previous_model" and prev_eval and isinstance(prev_eval.get("heldout"), dict))
                    else heldout_raw
                ),
                "candidate_heldout": heldout_raw,
                "task_success": {
                    "offline_imitation_only": True,
                    "fabricated_positives": False,
                    "actual_game_task_success": {
                        "proven": False,
                        "rate": None,
                        "reason": (
                            "Offline visual and action learning does not execute game controls "
                            "or verify in-game quest, trade, vendor, or transition completion."
                        ),
                    },
                },
                "elapsed_seconds": round(time.time() - started, 3),
            }

            _atomic_write_bytes(_safe_child(out_path, "evaluation.json"), _pretty_json_bytes(summary))
            return summary
    finally:
        store.close()


def _insufficient_summary(
    *,
    root_path: Path,
    out_path: Path,
    device_requested: str,
    input_fingerprint: str,
    prev_model_sha: str | None,
    counts: dict[str, int],
    prior_exams: dict[str, Any],
    source_stats: dict[str, dict[str, int]],
    started: float,
    exam_id: str | None = None,
) -> dict[str, Any]:
    return {
        "version": SCHEMA_VERSION,
        "module": "vision_activity_exam",
        "role": "offline_activity_classifier",
        "offline_only": True,
        "combat_policy_isolated": True,
        "status": "insufficient_data",
        "ready": False,
        "skipped_unchanged": False,
        "model_promoted": False,
        "previous_model_preserved": prev_model_sha is not None,
        "device_requested": str(device_requested),
        "device_used": "cpu",
        "source_root": str(root_path),
        "out_dir": str(out_path),
        "exam_id": exam_id,
        "input_fingerprint": input_fingerprint,
        "model_path": str(out_path / "model.pt"),
        "model_sha256": prev_model_sha,
        "fit_frames": 0,
        "train_frames": 0,
        "tuning_frames": 0,
        "exam_frames": 0,
        "heldout_exam_frames": 0,
        "unique_fit_frames_optimized": 0,
        "fit_frame_coverage": 0.0,
        "optimization_windows": 0,
        "by_kind": {},
        "exclusions": _build_exclusions_block(counts, prior_exams, 0),
        "sources": source_stats,
        "splits": {
            "disjoint_by_complete_sessions": True,
            "disjoint_frame_hashes_verified": True,
            "fit_sessions": [],
            "train_sessions": [],
            "tuning_sessions": [],
            "exam_sessions": [],
            "fit_frames": 0,
            "tuning_frames": 0,
            "exam_frames": 0,
        },
        "task_success": {
            "offline_imitation_only": True,
            "fabricated_positives": False,
            "actual_game_task_success": {
                "proven": False,
                "rate": None,
                "reason": "Insufficient non-idle sanitized sessions for disjoint offline train/exam evaluation.",
            },
        },
        "elapsed_seconds": round(time.time() - started, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline local neural visual and action activity learning and frozen exam."
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = run(
        args.root,
        args.out,
        args.device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
