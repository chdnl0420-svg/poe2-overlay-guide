import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import stat
import tempfile
import time
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn

IMG_WIDTH = 160
IMG_HEIGHT = 96
SOURCE_WIDTH = 960.0
SOURCE_HEIGHT = 576.0
LOOT_BOX_MARGIN_PX = 8.0
WINDOW_SIZE = 32
SEED = 20261223
BUTTON_CLASSES = ("none", "mouse_left", "mouse_right")
KNOWN_CONTEXTS = (
    "inventory",
    "inventory+stash",
    "loot_after",
    "loot_before",
    "loot_click",
    "observation",
)
_UI_ECONOMY_FILE = "vision_ui_economy_weights.json"
_ECONOMY_POINTS_PER_EXALTED = 1000
_ECONOMY_MAX_ABS_POINTS = 100_000
_ECONOMY_MAX_ABS_TOTAL = 1_000_000
_ECONOMY_MAX_ENTRIES = 16384
_ECONOMY_MAX_FILE_BYTES = 4 * 1024 * 1024
_ECONOMY_WEIGHT_MAX = 32.0
_ECONOMY_WEIGHT_SCALE = 1.5
_ECONOMY_NEG_LOSS_CAP = 8.0
_NON_CLICK_CONTEXTS = frozenset({"observation", "loot_before", "loot_after"})
_SHA256_RE = re.compile(r"[0-9a-f]{64}")


@dataclass
class FrameRecord:
    recording: str
    frame_rel: str
    image_path: Path
    sha256: str
    t: float | None
    order: int
    context: str
    has_interaction: bool
    button_index: int
    has_cursor: bool
    cursor_xy: tuple[float, float]
    ctrl: bool
    label_xywh: tuple[float, float, float, float] | None
    reset_diff: bool = False
    is_synthetic: bool = False


def _safe_child(parent: Path, name: str) -> Path:
    if (
        not isinstance(name, str)
        or not name
        or name in (".", "..")
        or name.endswith((" ", "."))
        or any(ch in name for ch in '/\\:<>"|?*\0')
        or PureWindowsPath(name).is_reserved()
    ):
        raise ValueError(f"Unsafe path component: {name!r}")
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
        raise ValueError(f"Redirected or shared path: {path}")
    return path


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")


def _unique_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("Duplicate JSON key")
        result[k] = v
    return result


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"Invalid JSON constant: {token}")


def _is_reparse_or_link(path: Path) -> bool:
    try:
        info = path.lstat()
    except OSError:
        return True
    return bool(stat.S_ISLNK(info.st_mode) or (getattr(info, "st_file_attributes", 0) & 1024))


def _canonical_economy_sha256(points_by_digest: dict[str, int]) -> str:
    payload = {
        "version": 1,
        "points_per_exalted": _ECONOMY_POINTS_PER_EXALTED,
        "points_by_digest": dict(sorted(points_by_digest.items())),
        "total_points": sum(points_by_digest.values()),
    }
    raw = json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _economy_weights_path(root: Path, rec_root: Path) -> Path:
    resolved_root = Path(root).resolve(strict=True)
    if rec_root != resolved_root:
        base = resolved_root
    elif rec_root.name.casefold() == "ui_recordings":
        base = rec_root.parent
    else:
        base = rec_root
    return _safe_child(base, _UI_ECONOMY_FILE)


def _load_ui_economy_weights(
    root: Path,
    rec_root: Path,
) -> tuple[dict[str, int], str, str | None]:
    try:
        path = _economy_weights_path(root, rec_root)
    except (OSError, ValueError):
        return {}, "invalid", None
    try:
        if not os.path.lexists(path):
            return {}, "missing", None
        if _is_reparse_or_link(path):
            return {}, "invalid", None
        info = path.lstat()
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or path.resolve(strict=True) != path
        ):
            return {}, "invalid", None
        if info.st_size == 0:
            return {}, "empty", None
        if info.st_size > _ECONOMY_MAX_FILE_BYTES:
            return {}, "invalid", None
        text = path.read_bytes().decode("utf-8")
        if not text.strip():
            return {}, "empty", None
        saved = json.loads(
            text,
            object_pairs_hook=_unique_json_pairs,
            parse_constant=_reject_json_constant,
        )
        if (
            not isinstance(saved, dict)
            or set(saved) != {"version", "points_per_exalted", "points_by_digest", "total_points"}
        ):
            return {}, "invalid", None
        if (
            type(saved["version"]) is not int
            or saved["version"] != 1
            or type(saved["points_per_exalted"]) is not int
            or saved["points_per_exalted"] != _ECONOMY_POINTS_PER_EXALTED
        ):
            return {}, "invalid", None
        raw_points = saved["points_by_digest"]
        total_points = saved["total_points"]
        if (
            not isinstance(raw_points, dict)
            or len(raw_points) > _ECONOMY_MAX_ENTRIES
            or type(total_points) is not int
            or abs(total_points) > _ECONOMY_MAX_ABS_TOTAL
            or total_points % _ECONOMY_POINTS_PER_EXALTED != 0
        ):
            return {}, "invalid", None
        parsed: dict[str, int] = {}
        running = 0
        for digest, value in raw_points.items():
            if (
                not isinstance(digest, str)
                or not _SHA256_RE.fullmatch(digest)
                or type(value) is not int
                or value == 0
                or value % _ECONOMY_POINTS_PER_EXALTED != 0
                or abs(value) > _ECONOMY_MAX_ABS_POINTS
            ):
                return {}, "invalid", None
            parsed[digest] = value
            running += value
        if running != total_points:
            return {}, "invalid", None
        if not parsed:
            return {}, "empty", None
        return parsed, "valid", _canonical_economy_sha256(parsed)
    except (OSError, ValueError, TypeError, RuntimeError, UnicodeDecodeError):
        return {}, "invalid", None


def _economy_weight(points: Any) -> Any:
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


def _click_economy_loss(
    click_logits: torch.Tensor,
    chosen_btn: torch.Tensor,
    econ_points: torch.Tensor,
    *,
    denom: float | torch.Tensor,
) -> torch.Tensor:
    mask = econ_points.ne(0) & chosen_btn.gt(0)
    if not mask.any():
        return click_logits.sum() * 0.0
    logits = click_logits[mask]
    targets = chosen_btn[mask]
    pts = econ_points[mask]
    chosen_logit = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    other_mask = torch.ones_like(logits, dtype=torch.bool)
    other_mask.scatter_(-1, targets.unsqueeze(-1), False)
    other_logits = logits.masked_select(other_mask).reshape(logits.shape[0], logits.shape[1] - 1)
    other_lse = torch.logsumexp(other_logits, dim=-1)
    delta = chosen_logit - other_lse
    pos_loss = nn.functional.softplus(-delta)
    neg_loss = _ECONOMY_NEG_LOSS_CAP * torch.tanh(
        nn.functional.softplus(delta) / _ECONOMY_NEG_LOSS_CAP
    )
    per_frame = torch.where(pts.gt(0), pos_loss, neg_loss)
    weights = _economy_weight(pts).to(logits.dtype)
    return (per_frame * weights).sum() / denom


def _load_prior_scored_digests(out_dir: Path, exam_id: str) -> set[str]:
    scored: set[str] = set()

    def _collect(block: Any) -> None:
        if not isinstance(block, dict):
            return
        for key in ("scored_digests", "applied_digests"):
            items = block.get(key)
            if isinstance(items, list):
                for digest in items:
                    if isinstance(digest, str) and _SHA256_RE.fullmatch(digest):
                        scored.add(digest)

    try:
        summary_path = _safe_child(out_dir, "summary.json")
        if summary_path.is_file() and not _is_reparse_or_link(summary_path):
            summary_data = json.loads(summary_path.read_bytes().decode("utf-8"))
            if isinstance(summary_data, dict):
                _collect(summary_data.get("economy"))
    except (OSError, ValueError, UnicodeDecodeError):
        pass

    try:
        frozen_dir = _safe_child(out_dir, "frozen_exam")
        history_path = _safe_child(frozen_dir, "results.jsonl")
        if history_path.is_file() and not _is_reparse_or_link(history_path):
            for line in history_path.read_bytes().splitlines():
                if not line.strip():
                    continue
                entry = json.loads(line.decode("utf-8"))
                if isinstance(entry, dict) and entry.get("exam_id") == exam_id:
                    _collect(entry.get("economy"))
    except (OSError, ValueError, UnicodeDecodeError):
        pass

    return scored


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
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    existing = path.read_bytes() if path.exists() else b""
    if existing and not existing.endswith(b"\n"):
        raise ValueError(f"Corrupted jsonl history: {path}")
    line = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8") + b"\n"
    _atomic_write_bytes(path, existing + line)


def _resolve_recordings_root(root: Path) -> Path:
    resolved = Path(root).resolve(strict=True)
    if not resolved.is_dir():
        raise ValueError(f"Recordings root is not a directory: {resolved}")
    if resolved.name.casefold() != "ui_recordings":
        nested = resolved / "ui_recordings"
        if nested.is_dir() and not (nested / "manifest.jsonl").is_file():
            nested_resolved = nested.resolve(strict=True)
            if nested_resolved == nested:
                return nested_resolved
    direct = [
        p for p in resolved.iterdir()
        if p.is_dir() and (p / "manifest.jsonl").is_file()
    ]
    if direct:
        return resolved
    return resolved


def _is_synthetic_row(folder_name: str, row: dict[str, Any], context: str) -> bool:
    if "synthetic" in folder_name.casefold() or "synthetic" in context.casefold():
        return True
    if row.get("synthetic") is True or row.get("is_synthetic") is True:
        return True
    for key in ("source", "origin", "kind", "data_source"):
        val = row.get(key)
        if isinstance(val, str) and "synthetic" in val.casefold():
            return True
    return False


def _is_blank_rgb(rgb: np.ndarray) -> bool:
    return bool(int((rgb.max(axis=(0, 1)) - rgb.min(axis=(0, 1))).max()) <= 1)


def _normalize_context(raw: Any) -> str:
    if isinstance(raw, str):
        token = raw.strip()
        return token
    if isinstance(raw, list):
        tokens = sorted({str(item).strip() for item in raw if isinstance(item, str) and item.strip()})
        return "+".join(tokens)
    return ""


def _button_index(buttons: list[Any]) -> int:
    clean = {str(b).strip() for b in buttons if isinstance(b, str)}
    if "mouse_left" in clean:
        return 1
    if "mouse_right" in clean:
        return 2
    return 0


def _parse_label_xywh(raw: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(raw, list) or len(raw) != 4:
        return None
    vals = []
    for item in raw:
        if type(item) not in (int, float) or not math.isfinite(float(item)):
            return None
        vals.append(float(item))
    if vals[2] <= 0 or vals[3] <= 0:
        return None
    return (vals[0], vals[1], vals[2], vals[3])


def _load_recording(folder: Path) -> list[FrameRecord]:
    manifest = _safe_child(folder, "manifest.jsonl")
    if not manifest.is_file():
        return []
    frames_dir = _safe_child(folder, "frames")
    if not frames_dir.is_dir():
        return []
    records: list[FrameRecord] = []
    raw_lines = manifest.read_bytes().splitlines()
    for idx, line in enumerate(raw_lines):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if not isinstance(row, dict):
            continue
        context = _normalize_context(row.get("context"))
        if not context:
            continue
        frame_rel = row.get("frame")
        if not isinstance(frame_rel, str):
            continue
        parts = frame_rel.replace("\\", "/").split("/")
        if len(parts) != 2 or parts[0] != "frames" or not parts[1].lower().endswith(".jpg"):
            continue
        try:
            image_path = _safe_child(frames_dir, parts[1])
            if not image_path.is_file():
                continue
            raw_bytes = image_path.read_bytes()
        except (OSError, ValueError):
            continue
        t_raw = row.get("t")
        t_val = float(t_raw) if type(t_raw) in (int, float) and math.isfinite(float(t_raw)) else None
        raw_buttons = row.get("buttons")
        has_interaction = isinstance(raw_buttons, list)
        btn_idx = _button_index(raw_buttons) if has_interaction else 0
        raw_cursor = row.get("cursor")
        has_cursor = (
            isinstance(raw_cursor, list)
            and len(raw_cursor) == 2
            and all(type(v) in (int, float) and 0.0 <= float(v) <= 1.0 for v in raw_cursor)
        )
        cursor_xy = (float(raw_cursor[0]), float(raw_cursor[1])) if has_cursor else (math.nan, math.nan)
        ctrl = bool(row.get("ctrl")) if "ctrl" in row else False
        label_xywh = _parse_label_xywh(row.get("label_xywh"))
        is_synthetic = _is_synthetic_row(folder.name, row, context)
        records.append(
            FrameRecord(
                recording=folder.name,
                frame_rel=f"frames/{parts[1]}",
                image_path=image_path,
                sha256=_sha256_bytes(raw_bytes),
                t=t_val,
                order=idx,
                context=context,
                has_interaction=has_interaction,
                button_index=btn_idx,
                has_cursor=has_cursor,
                cursor_xy=cursor_xy,
                ctrl=ctrl,
                label_xywh=label_xywh,
                is_synthetic=is_synthetic,
            )
        )
    if records and all(r.t is not None for r in records):
        records.sort(key=lambda r: (r.t, r.order))
    else:
        records.sort(key=lambda r: r.order)
    return records


def _discover_recordings(rec_root: Path) -> dict[str, tuple[Path, list[FrameRecord]]]:
    found: dict[str, tuple[Path, list[FrameRecord]]] = {}
    for entry in sorted(rec_root.iterdir(), key=lambda p: p.name.casefold()):
        if not entry.is_dir():
            continue
        folder = _safe_child(rec_root, entry.name)
        recs = _load_recording(folder)
        if recs:
            found[folder.name] = (folder, recs)
    return found


def _recording_stratum(records: list[FrameRecord]) -> tuple[tuple[str, ...], bool]:
    contexts = tuple(sorted({r.context for r in records}))
    has_click = any(r.has_interaction and r.button_index > 0 for r in records)
    return contexts, has_click


def _det_rank(name: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{name.casefold()}".encode("utf-8")).hexdigest()


def _stratified_split(
    recordings: dict[str, list[FrameRecord]],
    ratio: float,
    salt: str,
    *,
    prefer_larger_train: bool = False,
) -> tuple[list[str], list[str]]:
    if len(recordings) < 2:
        raise ValueError("Need at least 2 recordings to create a heldout split")
    by_stratum: dict[tuple[tuple[str, ...], bool], list[str]] = defaultdict(list)
    for name, recs in recordings.items():
        by_stratum[_recording_stratum(recs)].append(name)
    heldout: list[str] = []
    train: list[str] = []
    for stratum in sorted(by_stratum):
        if prefer_larger_train:
            names = sorted(
                by_stratum[stratum],
                key=lambda n: (len(recordings[n]), _det_rank(n, salt)),
            )
        else:
            names = sorted(by_stratum[stratum], key=lambda n: _det_rank(n, salt))
        if len(names) == 1:
            train.extend(names)
            continue
        k = max(1, int(round(len(names) * ratio)))
        k = min(k, len(names) - 1)
        heldout.extend(names[:k])
        train.extend(names[k:])
    if not heldout:
        ordered = sorted(recordings, key=lambda n: _det_rank(n, salt))
        heldout = [ordered[0]]
        train = ordered[1:]
    if not train:
        heldout.sort(key=lambda n: _det_rank(n, salt))
        train = [heldout.pop()]
    return sorted(train, key=str.casefold), sorted(heldout, key=str.casefold)


def _scan_frozen_recordings(base: Path, names: list[str], dest: Path | None = None) -> dict[str, Any]:
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(n, str) and n for n in names)
        or len({n.casefold() for n in names}) != len(names)
    ):
        raise ValueError("Invalid frozen exam recording list")
    files: dict[str, str] = {}
    excluded_hashes: set[str] = set()
    context_counts: Counter[str] = Counter()
    total_frames = 0

    def copy_or_hash(path: Path) -> bytes:
        raw = path.read_bytes()
        rel = path.relative_to(base).as_posix()
        files[rel] = _sha256_bytes(raw)
        if dest is not None:
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
        return raw

    for name in sorted(names, key=str.casefold):
        folder = _safe_child(base, name)
        manifest = _safe_child(folder, "manifest.jsonl")
        raw_manifest = copy_or_hash(manifest)
        lines = [ln for ln in raw_manifest.splitlines() if ln.strip()]
        if not lines:
            raise ValueError(f"Empty frozen exam manifest: {name}")
        frames_dir = _safe_child(folder, "frames")
        seen_rel: set[str] = set()
        for line in lines:
            row = json.loads(line)
            ctx = _normalize_context(row.get("context"))
            if not ctx:
                raise ValueError(f"Invalid context in exam recording: {name}")
            parts = str(row["frame"]).replace("\\", "/").split("/")
            if len(parts) != 2 or parts[0] != "frames" or not parts[1].lower().endswith(".jpg"):
                raise ValueError(f"Invalid frame path in exam recording: {name}")
            img_path = _safe_child(frames_dir, parts[1])
            rel = img_path.relative_to(base).as_posix()
            if rel not in seen_rel:
                raw_img = copy_or_hash(img_path)
                seen_rel.add(rel)
                excluded_hashes.add(_sha256_bytes(raw_img))
            else:
                excluded_hashes.add(files[rel])
            context_counts[ctx] += 1
            total_frames += 1

    index: dict[str, Any] = {
        "version": 1,
        "exam_recordings": sorted(names, key=str.casefold),
        "recording_count": len(names),
        "raw_frame_count": total_frames,
        "excluded_image_hashes": sorted(excluded_hashes),
        "context_counts": dict(sorted(context_counts.items())),
        "files": dict(sorted(files.items())),
    }
    index["exam_id"] = _sha256_bytes(_canonical_json_bytes(index))
    return index


def _load_or_create_frozen_exam(
    rec_root: Path,
    discovered: dict[str, tuple[Path, list[FrameRecord]]],
    out_dir: Path,
) -> tuple[dict[str, Any], dict[str, list[FrameRecord]], bool]:
    frozen_dir = _safe_child(out_dir, "frozen_exam")
    created = False
    if not frozen_dir.exists():
        raw_map = {name: recs for name, (_, recs) in discovered.items()}
        _, exam_names = _stratified_split(raw_map, ratio=0.2, salt="poe2_ui_frozen_exam_v1")
        with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
            stage = Path(tmp) / "frozen_exam"
            rec_dest = stage / "recordings"
            index = _scan_frozen_recordings(rec_root, exam_names, dest=rec_dest)
            _atomic_write_bytes(stage / "index.json", _canonical_json_bytes(index))
            stage.rename(frozen_dir)
        created = True

    index_path = _safe_child(frozen_dir, "index.json")
    if not index_path.is_file():
        raise ValueError("Missing frozen_exam/index.json")
    stored_index = json.loads(index_path.read_bytes())
    rec_base = _safe_child(frozen_dir, "recordings")
    recomputed = _scan_frozen_recordings(rec_base, stored_index["exam_recordings"])
    if recomputed != stored_index:
        raise ValueError("Frozen exam integrity check failed")

    history_path = _safe_child(frozen_dir, "results.jsonl")
    if history_path.exists():
        for line in history_path.read_bytes().splitlines():
            if not line:
                raise ValueError("Blank line in frozen exam results.jsonl")
            entry = json.loads(line)
            if entry.get("exam_id") != stored_index["exam_id"]:
                raise ValueError("Frozen exam history exam_id mismatch")

    exam_records: dict[str, list[FrameRecord]] = {}
    for name in stored_index["exam_recordings"]:
        folder = _safe_child(rec_base, name)
        recs = _load_recording(folder)
        if not recs:
            raise ValueError(f"Empty frozen exam recording: {name}")
        exam_records[name] = recs
    return stored_index, exam_records, created


def _filter_split_records(
    recordings: dict[str, list[FrameRecord]],
    exam_blocked_hashes: set[str],
    secondary_blocked_hashes: set[str] | None = None,
    deduplicate: bool = True,
) -> tuple[list[list[FrameRecord]], set[str], int, int, int, int]:
    kept_sequences: list[list[FrameRecord]] = []
    kept_hashes: set[str] = set()
    secondary = secondary_blocked_hashes or set()
    raw_count = 0
    exam_overlap_removed = 0
    secondary_overlap_removed = 0
    intra_removed = 0
    for name in sorted(recordings, key=str.casefold):
        seq: list[FrameRecord] = []
        gap = True
        for rec in recordings[name]:
            raw_count += 1
            if rec.sha256 in exam_blocked_hashes:
                exam_overlap_removed += 1
                gap = True
                continue
            if rec.sha256 in secondary:
                secondary_overlap_removed += 1
                gap = True
                continue
            if deduplicate and rec.sha256 in kept_hashes:
                intra_removed += 1
                gap = True
                continue
            kept_hashes.add(rec.sha256)
            seq.append(
                FrameRecord(
                    recording=rec.recording,
                    frame_rel=rec.frame_rel,
                    image_path=rec.image_path,
                    sha256=rec.sha256,
                    t=rec.t,
                    order=rec.order,
                    context=rec.context,
                    has_interaction=rec.has_interaction,
                    button_index=rec.button_index,
                    has_cursor=rec.has_cursor,
                    cursor_xy=rec.cursor_xy,
                    ctrl=rec.ctrl,
                    label_xywh=rec.label_xywh,
                    reset_diff=gap,
                    is_synthetic=rec.is_synthetic,
                )
            )
            gap = False
        if seq:
            kept_sequences.append(seq)
    return (
        kept_sequences,
        kept_hashes,
        raw_count,
        exam_overlap_removed,
        secondary_overlap_removed,
        intra_removed,
    )


def _decode_rgb(path: Path) -> np.ndarray:
    raw = np.fromfile(path, dtype=np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"Unreadable image: {path}")
    resized = cv2.resize(bgr, (IMG_WIDTH, IMG_HEIGHT), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return rgb


def _encode_sequence_tensors(
    sequences: list[list[FrameRecord]],
    context_to_id: dict[str, int],
    *,
    economy_weights: dict[str, int] | None = None,
    economy_stats: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    seen_applied: set[str] = set()
    for seq in sequences:
        decoded_rgb = [_decode_rgb(r.image_path) for r in seq]
        frames_rgb = np.stack(decoded_rgb, axis=0).astype(np.float32) / 255.0
        diffs = np.zeros_like(frames_rgb)
        for i in range(1, len(seq)):
            if not seq[i].reset_diff:
                diffs[i] = frames_rgb[i] - frames_rgb[i - 1]
        rgb_norm = (frames_rgb - 0.5) * 2.0
        diff_norm = diffs * 2.0
        stacked = np.concatenate([rgb_norm, diff_norm], axis=3)
        x = torch.from_numpy(stacked).permute(0, 3, 1, 2).contiguous()
        ctx_ids = torch.tensor([context_to_id[r.context] for r in seq], dtype=torch.long)
        btn_ids = torch.tensor([r.button_index for r in seq], dtype=torch.long)
        inter_mask = torch.tensor([r.has_interaction for r in seq], dtype=torch.bool)
        cursor_mask = torch.tensor([r.has_cursor for r in seq], dtype=torch.bool)
        cursor_xy = torch.tensor(
            [[r.cursor_xy[0], r.cursor_xy[1]] if r.has_cursor else [0.5, 0.5] for r in seq],
            dtype=torch.float32,
        )
        click_mask = inter_mask & (btn_ids > 0)
        econ_vals = [0.0] * len(seq)
        if economy_weights:
            for idx, (rec, rgb) in enumerate(zip(seq, decoded_rgb)):
                pts = economy_weights.get(rec.sha256, 0)
                if pts == 0:
                    continue
                if rec.sha256 in seen_applied:
                    if economy_stats is not None:
                        economy_stats["duplicate_skipped"] += 1
                    continue
                if rec.is_synthetic:
                    if economy_stats is not None:
                        economy_stats["synthetic"].add(rec.sha256)
                    continue
                if _is_blank_rgb(rgb):
                    if economy_stats is not None:
                        economy_stats["blank"].add(rec.sha256)
                    continue
                if not (rec.has_interaction and rec.button_index > 0 and rec.context not in _NON_CLICK_CONTEXTS):
                    if economy_stats is not None:
                        economy_stats["non_click"].add(rec.sha256)
                    continue
                seen_applied.add(rec.sha256)
                econ_vals[idx] = float(pts)
                if economy_stats is not None:
                    economy_stats["applied"][rec.sha256] = int(pts)
        encoded.append(
            {
                "recording": seq[0].recording,
                "records": seq,
                "x": x,
                "ctx": ctx_ids,
                "btn": btn_ids,
                "inter_mask": inter_mask,
                "cursor_mask": cursor_mask,
                "cursor_xy": cursor_xy,
                "click_mask": click_mask,
                "econ_points": torch.tensor(econ_vals, dtype=torch.float32),
            }
        )
    return encoded


class UIVisionSequenceNet(nn.Module):
    def __init__(self, num_contexts: int, num_buttons: int = 3):
        super().__init__()
        self.num_contexts = num_contexts
        self.num_buttons = num_buttons
        self.backbone = nn.Sequential(
            nn.Conv2d(8, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 24),
            nn.SiLU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
        )
        self.grid_pool = nn.AdaptiveAvgPool2d((2, 4))
        self.grid_proj = nn.Sequential(
            nn.Linear(96 * 8, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
        )
        self.spatial_attn = nn.Conv2d(96, 1, kernel_size=1)
        self.attn_norm = nn.Sequential(nn.LayerNorm(96), nn.SiLU())
        self.gru = nn.GRU(96 + 96 + 2, 128, batch_first=True)
        fused = 96 + 96 + 2 + 128
        self.context_head = nn.Linear(fused, num_contexts)
        self.click_head = nn.Linear(fused, num_buttons)
        self.target_head = nn.Linear(fused, 2)

        in_xs = torch.linspace(-1.0, 1.0, IMG_WIDTH)
        in_ys = torch.linspace(-1.0, 1.0, IMG_HEIGHT)
        in_gy, in_gx = torch.meshgrid(in_ys, in_xs, indexing="ij")
        self.register_buffer("in_coords", torch.stack([in_gx, in_gy], dim=0).unsqueeze(0))

        xs = torch.linspace(0.5 / 10.0, 1.0 - 0.5 / 10.0, 10)
        ys = torch.linspace(0.5 / 6.0, 1.0 - 0.5 / 6.0, 6)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        self.register_buffer("grid_x", grid_x.reshape(1, 60))
        self.register_buffer("grid_y", grid_y.reshape(1, 60))

    def forward(
        self,
        x: torch.Tensor,
        state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch, steps, channels, height, width = x.shape
        flat = x.reshape(batch * steps, channels, height, width)
        coords = self.in_coords.expand(batch * steps, -1, -1, -1)
        fmap = self.backbone(torch.cat([flat, coords], dim=1))
        grid = self.grid_pool(fmap).flatten(1)
        grid_emb = self.grid_proj(grid)

        attn_logits = self.spatial_attn(fmap).flatten(1)
        attn_weights = torch.softmax(attn_logits, dim=-1)
        soft_x = (attn_weights * self.grid_x).sum(dim=-1, keepdim=True)
        soft_y = (attn_weights * self.grid_y).sum(dim=-1, keepdim=True)
        soft_xy = torch.cat([soft_x, soft_y], dim=-1)

        fmap_flat = fmap.flatten(2)
        attn_feat = torch.bmm(fmap_flat, attn_weights.unsqueeze(-1)).squeeze(-1)
        attn_feat = self.attn_norm(attn_feat)

        frame_feat = torch.cat([grid_emb, attn_feat, soft_xy], dim=-1).reshape(batch, steps, -1)
        gru_out, next_state = self.gru(frame_feat, state)
        fused = torch.cat([frame_feat, gru_out], dim=-1)

        ctx_logits = self.context_head(fused)
        click_logits = self.click_head(fused)
        soft_xy_seq = soft_xy.reshape(batch, steps, 2)
        clamped = soft_xy_seq.clamp(1e-4, 1.0 - 1e-4)
        base_logit = torch.log(clamped / (1.0 - clamped))
        pred_xy = torch.sigmoid(base_logit + self.target_head(fused))
        return ctx_logits, click_logits, pred_xy, soft_xy_seq, next_state


def _build_windows(
    encoded: list[dict[str, Any]],
    window_size: int = WINDOW_SIZE,
    stride: int | None = None,
) -> dict[str, torch.Tensor]:
    step = window_size if stride is None else max(1, int(stride))
    xs, ctxs, btns, inters, cursors, xys, clicks, valids, econs = [], [], [], [], [], [], [], [], []
    credited_digests: set[str] = set()
    credited_positions: set[tuple[int, int]] = set()
    for item_idx, item in enumerate(encoded):
        n = item["x"].shape[0]
        item_econ = item.get("econ_points")
        item_records = item.get("records")
        for start in range(0, n, step):
            end = min(n, start + window_size)
            length = end - start
            pad = window_size - length
            wx = item["x"][start:end]
            wctx = item["ctx"][start:end]
            wbtn = item["btn"][start:end]
            winter = item["inter_mask"][start:end]
            wcur = item["cursor_mask"][start:end]
            wxy = item["cursor_xy"][start:end]
            wclk = item["click_mask"][start:end]
            wval = torch.ones(length, dtype=torch.bool)
            wecon = torch.zeros(length, dtype=torch.float32)
            if item_econ is not None:
                for offset in range(length):
                    frame_idx = start + offset
                    pts = float(item_econ[frame_idx].item())
                    if pts == 0.0 or not math.isfinite(pts):
                        continue
                    if not bool(wclk[offset].item()):
                        continue
                    pos_key = (item_idx, frame_idx)
                    if pos_key in credited_positions:
                        continue
                    digest = (
                        item_records[frame_idx].sha256
                        if item_records and frame_idx < len(item_records)
                        else None
                    )
                    if digest is not None:
                        if digest in credited_digests:
                            continue
                        credited_digests.add(digest)
                    credited_positions.add(pos_key)
                    wecon[offset] = pts
            if pad > 0:
                wx = nn.functional.pad(wx, (0, 0, 0, 0, 0, 0, 0, pad))
                wctx = nn.functional.pad(wctx, (0, pad))
                wbtn = nn.functional.pad(wbtn, (0, pad))
                winter = nn.functional.pad(winter, (0, pad))
                wcur = nn.functional.pad(wcur, (0, pad))
                wxy = nn.functional.pad(wxy, (0, 0, 0, pad), value=0.5)
                wclk = nn.functional.pad(wclk, (0, pad))
                wval = nn.functional.pad(wval, (0, pad))
                wecon = nn.functional.pad(wecon, (0, pad))
            xs.append(wx)
            ctxs.append(wctx)
            btns.append(wbtn)
            inters.append(winter)
            cursors.append(wcur)
            xys.append(wxy)
            clicks.append(wclk)
            valids.append(wval)
            econs.append(wecon)
            if end >= n:
                break
    return {
        "x": torch.stack(xs, dim=0),
        "ctx": torch.stack(ctxs, dim=0),
        "btn": torch.stack(btns, dim=0),
        "inter_mask": torch.stack(inters, dim=0),
        "cursor_mask": torch.stack(cursors, dim=0),
        "cursor_xy": torch.stack(xys, dim=0),
        "click_mask": torch.stack(clicks, dim=0),
        "valid": torch.stack(valids, dim=0),
        "econ_points": torch.stack(econs, dim=0),
    }


def _class_weights(counts: list[int], max_weight: float) -> torch.Tensor:
    total = sum(counts)
    weights = []
    for c in counts:
        if c <= 0 or total <= 0:
            weights.append(1.0)
        else:
            w = math.sqrt(total / (len(counts) * c))
            weights.append(min(max_weight, max(0.5, w)))
    return torch.tensor(weights, dtype=torch.float32)


def _select_device(request: str) -> torch.device:
    dev = torch.device(request)
    if dev.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return dev


@contextmanager
def _fixed_cpu_inference():
    torch_threads = torch.get_num_threads()
    cv_threads = cv2.getNumThreads()
    try:
        torch.set_num_threads(1)
        cv2.setNumThreads(1)
        with torch.inference_mode(), torch.autocast("cpu", enabled=False):
            yield
    finally:
        cv2.setNumThreads(cv_threads)
        torch.set_num_threads(torch_threads)


def _macro_f1(y_true: list[int], y_pred: list[int], labels: list[int]) -> tuple[float, dict[int, float]]:
    per_label: dict[int, float] = {}
    for lbl in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p == lbl)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != lbl and p == lbl)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == lbl and p != lbl)
        denom = 2 * tp + fp + fn
        per_label[lbl] = (2.0 * tp / denom) if denom > 0 else 0.0
    macro = float(sum(per_label.values()) / len(per_label)) if per_label else 0.0
    return macro, per_label


def _average_precision(y_true: list[int], y_score: list[float]) -> float | None:
    positives = sum(1 for v in y_true if v == 1)
    if positives == 0:
        return None
    pairs = sorted(zip(y_score, y_true), key=lambda pair: (-pair[0], -pair[1]))
    hits = 0
    precision_sum = 0.0
    for rank, (_, label) in enumerate(pairs, start=1):
        if label == 1:
            hits += 1
            precision_sum += hits / rank
    return float(precision_sum / positives)


def _l2_stats(preds: np.ndarray, targets: np.ndarray) -> dict[str, float]:
    dists = np.linalg.norm(preds - targets, axis=1)
    return {
        "mean_l2_error": round(float(dists.mean()), 5),
        "median_l2_error": round(float(np.median(dists)), 5),
        "within_005_rate": round(float((dists <= 0.05).mean()), 5),
        "within_010_rate": round(float((dists <= 0.10).mean()), 5),
    }


def _box_hit_rates(
    preds: np.ndarray,
    boxes: list[tuple[float, float, float, float]],
) -> tuple[float, float]:
    hits_margin = 0
    hits_strict = 0
    for (px, py), (lx, ly, lw, lh) in zip(preds, boxes):
        x_px = float(px) * SOURCE_WIDTH
        y_px = float(py) * SOURCE_HEIGHT
        if lx <= x_px <= lx + lw and ly <= y_px <= ly + lh:
            hits_strict += 1
        if (
            lx - LOOT_BOX_MARGIN_PX <= x_px <= lx + lw + LOOT_BOX_MARGIN_PX
            and ly - LOOT_BOX_MARGIN_PX <= y_px <= ly + lh + LOOT_BOX_MARGIN_PX
        ):
            hits_margin += 1
    n = len(boxes)
    return round(hits_margin / n, 5), round(hits_strict / n, 5)


def _compute_train_baselines(
    train_encoded: list[dict[str, Any]],
    contexts: list[str],
) -> dict[str, Any]:
    ctx_counts: Counter[int] = Counter()
    btn_counts: Counter[int] = Counter()
    click_xys: list[list[float]] = []
    loot_xys: list[list[float]] = []
    cursor_xys: list[list[float]] = []
    for item in train_encoded:
        ctx_counts.update(item["ctx"].tolist())
        for idx, rec in enumerate(item["records"]):
            if rec.has_interaction:
                btn_counts[rec.button_index] += 1
            if rec.has_cursor:
                xy = [rec.cursor_xy[0], rec.cursor_xy[1]]
                cursor_xys.append(xy)
                if rec.has_interaction and rec.button_index > 0:
                    click_xys.append(xy)
                if rec.context == "loot_click" and rec.label_xywh is not None:
                    loot_xys.append(xy)

    majority_ctx = ctx_counts.most_common(1)[0][0] if ctx_counts else 0
    majority_btn = btn_counts.most_common(1)[0][0] if btn_counts else 0

    def mean_xy(rows: list[list[float]]) -> list[float]:
        if not rows:
            return [0.5, 0.5]
        arr = np.asarray(rows, dtype=np.float64)
        return [float(arr[:, 0].mean()), float(arr[:, 1].mean())]

    return {
        "majority_ctx_id": majority_ctx,
        "majority_ctx_name": contexts[majority_ctx],
        "majority_btn_id": majority_btn,
        "majority_btn_name": BUTTON_CLASSES[majority_btn],
        "click_mean_xy": mean_xy(click_xys),
        "loot_click_mean_xy": mean_xy(loot_xys or click_xys),
        "cursor_mean_xy": mean_xy(cursor_xys),
    }


def _evaluate_model(
    model: UIVisionSequenceNet,
    encoded: list[dict[str, Any]],
    contexts: list[str],
    baselines: dict[str, Any],
) -> dict[str, Any]:
    eval_model = deepcopy(model).cpu().float().eval()
    ctx_true: list[int] = []
    ctx_pred: list[int] = []
    ctx_recs: set[str] = set()

    btn_true: list[int] = []
    btn_pred: list[int] = []
    any_click_true: list[int] = []
    any_click_score: list[float] = []

    click_preds: list[list[float]] = []
    click_targets: list[list[float]] = []
    loot_preds: list[list[float]] = []
    loot_targets: list[list[float]] = []
    loot_boxes: list[tuple[float, float, float, float]] = []
    cursor_preds: list[list[float]] = []
    cursor_targets: list[list[float]] = []

    with _fixed_cpu_inference():
        for item in encoded:
            state = None
            ctx_chunks, click_chunks, xy_chunks = [], [], []
            for chunk in item["x"].split(64):
                c_out, k_out, xy_out, _, state = eval_model(chunk.unsqueeze(0), state)
                ctx_chunks.append(c_out[0])
                click_chunks.append(k_out[0])
                xy_chunks.append(xy_out[0])
            c_logits = torch.cat(ctx_chunks, dim=0)
            k_logits = torch.cat(click_chunks, dim=0)
            pred_xy = torch.cat(xy_chunks, dim=0)
            c_hat = c_logits.argmax(dim=-1).tolist()
            k_probs = torch.softmax(k_logits, dim=-1)
            k_hat = k_logits.argmax(dim=-1).tolist()
            any_prob = (1.0 - k_probs[:, 0]).tolist()
            xy_list = pred_xy.tolist()

            ctx_recs.add(item["recording"])
            for i, rec in enumerate(item["records"]):
                ctx_true.append(int(item["ctx"][i].item()))
                ctx_pred.append(int(c_hat[i]))
                if rec.has_interaction:
                    btn_true.append(rec.button_index)
                    btn_pred.append(int(k_hat[i]))
                    any_click_true.append(1 if rec.button_index > 0 else 0)
                    any_click_score.append(float(any_prob[i]))
                if rec.has_cursor:
                    cursor_preds.append(xy_list[i])
                    cursor_targets.append([rec.cursor_xy[0], rec.cursor_xy[1]])
                    if rec.has_interaction and rec.button_index > 0:
                        click_preds.append(xy_list[i])
                        click_targets.append([rec.cursor_xy[0], rec.cursor_xy[1]])
                    if rec.context == "loot_click" and rec.label_xywh is not None:
                        loot_preds.append(xy_list[i])
                        loot_targets.append([rec.cursor_xy[0], rec.cursor_xy[1]])
                        loot_boxes.append(rec.label_xywh)

    present_ctx_ids = sorted(set(ctx_true))
    panel_acc = sum(1 for t, p in zip(ctx_true, ctx_pred) if t == p) / max(1, len(ctx_true))
    panel_macro_f1, panel_per_id_f1 = _macro_f1(ctx_true, ctx_pred, present_ctx_ids)
    base_ctx_pred = [baselines["majority_ctx_id"]] * len(ctx_true)
    base_panel_acc = sum(1 for t, p in zip(ctx_true, base_ctx_pred) if t == p) / max(1, len(ctx_true))
    base_panel_f1, _ = _macro_f1(ctx_true, base_ctx_pred, present_ctx_ids)
    per_class_counts = {contexts[cid]: sum(1 for t in ctx_true if t == cid) for cid in present_ctx_ids}
    per_class_f1 = {contexts[cid]: round(panel_per_id_f1[cid], 5) for cid in present_ctx_ids}

    panel_task = {
        "supported": len(ctx_true) > 0,
        "heldout_samples": len(ctx_true),
        "heldout_recordings": len(ctx_recs),
        "classes": [contexts[cid] for cid in present_ctx_ids],
        "per_class_counts": per_class_counts,
        "accuracy": round(float(panel_acc), 5),
        "macro_f1": round(float(panel_macro_f1), 5),
        "per_class_f1": per_class_f1,
        "baseline": {
            "strategy": "train_majority_class",
            "predicted_class": baselines["majority_ctx_name"],
            "accuracy": round(float(base_panel_acc), 5),
            "macro_f1": round(float(base_panel_f1), 5),
        },
        "beats_baseline_accuracy": bool(panel_acc > base_panel_acc),
        "beats_baseline_macro_f1": bool(panel_macro_f1 > base_panel_f1),
    }

    if btn_true:
        present_btn_ids = sorted(set(btn_true))
        btn_acc = sum(1 for t, p in zip(btn_true, btn_pred) if t == p) / len(btn_true)
        btn_macro_f1, _ = _macro_f1(btn_true, btn_pred, present_btn_ids)
        base_btn_pred = [baselines["majority_btn_id"]] * len(btn_true)
        base_btn_acc = sum(1 for t, p in zip(btn_true, base_btn_pred) if t == p) / len(btn_true)
        base_btn_f1, _ = _macro_f1(btn_true, base_btn_pred, present_btn_ids)

        pred_any = [1 if p > 0 else 0 for p in btn_pred]
        tp = sum(1 for t, p in zip(any_click_true, pred_any) if t == 1 and p == 1)
        fp = sum(1 for t, p in zip(any_click_true, pred_any) if t == 0 and p == 1)
        fn = sum(1 for t, p in zip(any_click_true, pred_any) if t == 1 and p == 0)
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        ap = _average_precision(any_click_true, any_click_score)
        pos_clicks = sum(any_click_true)
        base_any_f1 = 0.0 if baselines["majority_btn_id"] == 0 else (
            2.0 * pos_clicks / (pos_clicks + len(any_click_true))
        )
        base_ap = pos_clicks / len(any_click_true)
        click_task = {
            "supported": True,
            "heldout_samples": len(btn_true),
            "heldout_positive_clicks": pos_clicks,
            "heldout_button_counts": {
                BUTTON_CLASSES[bid]: sum(1 for t in btn_true if t == bid)
                for bid in range(len(BUTTON_CLASSES))
            },
            "button_accuracy": round(float(btn_acc), 5),
            "button_macro_f1": round(float(btn_macro_f1), 5),
            "any_click_precision": round(float(prec), 5),
            "any_click_recall": round(float(rec), 5),
            "any_click_f1": round(float(f1), 5),
            "any_click_ap": round(float(ap), 5) if ap is not None else None,
            "baseline": {
                "strategy": "train_majority_button",
                "predicted_button": baselines["majority_btn_name"],
                "button_accuracy": round(float(base_btn_acc), 5),
                "button_macro_f1": round(float(base_btn_f1), 5),
                "any_click_f1": round(float(base_any_f1), 5),
                "any_click_ap": round(float(base_ap), 5),
            },
            "beats_baseline_macro_f1": bool(btn_macro_f1 > base_btn_f1),
            "beats_baseline_any_click_ap": bool(ap is not None and ap > base_ap),
        }
    else:
        click_task = {"supported": False, "heldout_samples": 0, "baseline": None}

    if click_targets:
        c_pred_arr = np.asarray(click_preds, dtype=np.float64)
        c_tgt_arr = np.asarray(click_targets, dtype=np.float64)
        c_base_arr = np.tile(np.asarray(baselines["click_mean_xy"], dtype=np.float64), (len(click_targets), 1))
        model_stats = _l2_stats(c_pred_arr, c_tgt_arr)
        base_stats = _l2_stats(c_base_arr, c_tgt_arr)
        click_target_task = {
            "supported": True,
            "heldout_samples": len(click_targets),
            **model_stats,
            "baseline": {
                "strategy": "train_click_mean_xy",
                "target_xy": [round(v, 5) for v in baselines["click_mean_xy"]],
                **base_stats,
            },
            "beats_baseline": bool(model_stats["mean_l2_error"] < base_stats["mean_l2_error"]),
        }
    else:
        click_target_task = {"supported": False, "heldout_samples": 0, "baseline": None}

    if loot_targets:
        l_pred_arr = np.asarray(loot_preds, dtype=np.float64)
        l_tgt_arr = np.asarray(loot_targets, dtype=np.float64)
        l_base_arr = np.tile(
            np.asarray(baselines["loot_click_mean_xy"], dtype=np.float64),
            (len(loot_targets), 1),
        )
        l_model_stats = _l2_stats(l_pred_arr, l_tgt_arr)
        l_base_stats = _l2_stats(l_base_arr, l_tgt_arr)
        hit_margin, hit_strict = _box_hit_rates(l_pred_arr, loot_boxes)
        base_margin, base_strict = _box_hit_rates(l_base_arr, loot_boxes)
        loot_target_task = {
            "supported": True,
            "heldout_samples": len(loot_targets),
            **l_model_stats,
            "label_box_hit_rate": hit_margin,
            "label_box_strict_hit_rate": hit_strict,
            "baseline": {
                "strategy": "train_loot_click_mean_xy",
                "target_xy": [round(v, 5) for v in baselines["loot_click_mean_xy"]],
                **l_base_stats,
                "label_box_hit_rate": base_margin,
                "label_box_strict_hit_rate": base_strict,
            },
            "beats_baseline": bool(l_model_stats["mean_l2_error"] < l_base_stats["mean_l2_error"]),
        }
    else:
        loot_target_task = {"supported": False, "heldout_samples": 0, "baseline": None}

    if cursor_targets:
        u_pred_arr = np.asarray(cursor_preds, dtype=np.float64)
        u_tgt_arr = np.asarray(cursor_targets, dtype=np.float64)
        u_base_arr = np.tile(
            np.asarray(baselines["cursor_mean_xy"], dtype=np.float64),
            (len(cursor_targets), 1),
        )
        u_model_stats = _l2_stats(u_pred_arr, u_tgt_arr)
        u_base_stats = _l2_stats(u_base_arr, u_tgt_arr)
        cursor_task = {
            "supported": True,
            "heldout_samples": len(cursor_targets),
            **u_model_stats,
            "baseline": {
                "strategy": "train_cursor_mean_xy",
                "target_xy": [round(v, 5) for v in baselines["cursor_mean_xy"]],
                **u_base_stats,
            },
            "beats_baseline": bool(u_model_stats["mean_l2_error"] < u_base_stats["mean_l2_error"]),
        }
    else:
        cursor_task = {"supported": False, "heldout_samples": 0, "baseline": None}

    return {
        "panel_recognition": panel_task,
        "click_prediction": click_task,
        "click_target_prediction": click_target_task,
        "loot_target_prediction": loot_target_task,
        "cursor_tracking": cursor_task,
    }


def _tuning_composite_score(tasks: dict[str, Any]) -> float:
    parts: list[tuple[float, float]] = []
    panel = tasks["panel_recognition"]
    if panel["supported"]:
        parts.append((0.40, 0.5 * panel["accuracy"] + 0.5 * panel["macro_f1"]))
    click = tasks["click_prediction"]
    if click["supported"]:
        ap = click["any_click_ap"] if click["any_click_ap"] is not None else click["button_macro_f1"]
        parts.append((0.25, 0.5 * click["button_macro_f1"] + 0.5 * ap))
    click_t = tasks["click_target_prediction"]
    if click_t["supported"]:
        parts.append((0.20, max(0.0, 1.0 - click_t["mean_l2_error"])))
    cursor = tasks["cursor_tracking"]
    if cursor["supported"]:
        parts.append((0.15, max(0.0, 1.0 - cursor["mean_l2_error"])))
    if not parts:
        return 0.0
    total_w = sum(w for w, _ in parts)
    return float(sum(w * v for w, v in parts) / total_w)


def _train_model(
    fit_encoded: list[dict[str, Any]],
    tuning_encoded: list[dict[str, Any]],
    contexts: list[str],
    baselines: dict[str, Any],
    device: torch.device,
) -> tuple[UIVisionSequenceNet, dict[str, Any]]:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    windows = _build_windows(fit_encoded, WINDOW_SIZE)
    num_windows = int(windows["x"].shape[0])
    total_fit_frames = int(windows["valid"].sum().item())
    epochs = 22 if total_fit_frames >= 200 else 10
    batch_size = min(4, max(2, num_windows)) if total_fit_frames >= 200 else min(8, max(2, num_windows))

    ctx_counts = [0] * len(contexts)
    btn_counts = [0] * len(BUTTON_CLASSES)
    for item in fit_encoded:
        for cid in item["ctx"].tolist():
            ctx_counts[cid] += 1
        for rec in item["records"]:
            if rec.has_interaction:
                btn_counts[rec.button_index] += 1

    model = UIVisionSequenceNet(num_contexts=len(contexts), num_buttons=len(BUTTON_CLASSES)).to(device)
    ctx_weights = _class_weights(ctx_counts, max_weight=6.0).to(device)
    btn_weights = _class_weights(btn_counts, max_weight=5.0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-4)

    best_state = deepcopy(model.state_dict())
    best_epoch = epochs
    best_score = -1.0
    epoch_history: list[dict[str, Any]] = []
    rng = np.random.default_rng(SEED)

    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(num_windows)
        loss_sum = 0.0
        steps = 0
        for start in range(0, num_windows, batch_size):
            idx = torch.as_tensor(order[start:start + batch_size], dtype=torch.long)
            bx = windows["x"][idx].to(device)
            bctx = windows["ctx"][idx].to(device)
            bbtn = windows["btn"][idx].to(device)
            binter = windows["inter_mask"][idx].to(device)
            bcur = windows["cursor_mask"][idx].to(device)
            bxy = windows["cursor_xy"][idx].to(device)
            bclk = windows["click_mask"][idx].to(device)
            bval = windows["valid"][idx].to(device)
            becon = windows["econ_points"][idx].to(device)

            optimizer.zero_grad(set_to_none=True)
            ctx_logits, click_logits, pred_xy, soft_xy, _ = model(bx)

            loss = nn.functional.cross_entropy(
                ctx_logits[bval],
                bctx[bval],
                weight=ctx_weights,
            )
            inter_valid = bval & binter
            if inter_valid.any():
                econ_click = bval & bclk & becon.ne(0)
                neg_econ = econ_click & becon.lt(0)
                inter_bc = inter_valid & ~neg_econ
                if inter_bc.any():
                    click_loss = nn.functional.cross_entropy(
                        click_logits[inter_bc],
                        bbtn[inter_bc],
                        weight=btn_weights,
                    )
                    loss = loss + 0.85 * click_loss
                if econ_click.any():
                    econ_loss = _click_economy_loss(
                        click_logits,
                        bbtn,
                        torch.where(econ_click, becon, torch.zeros_like(becon)),
                        denom=inter_valid.sum().clamp_min(1).to(click_logits.dtype),
                    )
                    loss = loss + econ_loss
            cur_valid = bval & bcur
            if cur_valid.any():
                per_frame = nn.functional.smooth_l1_loss(
                    pred_xy[cur_valid],
                    bxy[cur_valid],
                    beta=0.05,
                    reduction="none",
                ).mean(dim=-1)
                frame_weights = torch.where(
                    bclk[cur_valid],
                    torch.full_like(per_frame, 3.0),
                    torch.ones_like(per_frame),
                )
                target_loss = (per_frame * frame_weights).sum() / frame_weights.sum().clamp_min(1.0)
                aux_loss = nn.functional.smooth_l1_loss(
                    soft_xy[cur_valid],
                    bxy[cur_valid],
                    beta=0.05,
                )
                loss = loss + 2.5 * target_loss + 0.5 * aux_loss

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            loss_sum += float(loss.item())
            steps += 1
        scheduler.step()

        avg_loss = loss_sum / max(1, steps)
        row: dict[str, Any] = {"epoch": epoch, "train_loss": round(avg_loss, 5)}
        if tuning_encoded:
            tune_tasks = _evaluate_model(model, tuning_encoded, contexts, baselines)
            score = _tuning_composite_score(tune_tasks)
            row["tuning_score"] = round(score, 5)
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = deepcopy(model.state_dict())
        else:
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
        epoch_history.append(row)

    model.load_state_dict(best_state)
    model.cpu().eval()
    return model, {
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_tuning_score": round(best_score, 5) if tuning_encoded else None,
        "selection_mode": "tuning_recordings" if tuning_encoded else "last_epoch_fallback",
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "history": epoch_history,
    }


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
        digest = _sha256_bytes(tmp_path.read_bytes())
        os.replace(tmp_path, path)
        return digest
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def run(root: Path, out: Path, device: str = "cpu") -> dict[str, Any]:
    started = time.time()
    rec_root = _resolve_recordings_root(Path(root))
    out_dir = Path(out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    torch_device = _select_device(device)

    discovered = _discover_recordings(rec_root)
    if len(discovered) < 2:
        raise ValueError(f"Need at least 2 valid UI recordings under {rec_root}")

    exam_index, exam_recordings_map, exam_created = _load_or_create_frozen_exam(
        rec_root,
        discovered,
        out_dir,
    )
    exam_name_set = {name.casefold() for name in exam_index["exam_recordings"]}
    exam_blocked_hashes = set(exam_index["excluded_image_hashes"])

    exam_sequences, exam_kept_hashes, exam_raw_frames, _, _, exam_intra_removed = _filter_split_records(
        exam_recordings_map,
        exam_blocked_hashes=set(),
        deduplicate=True,
    )
    if not exam_sequences:
        raise ValueError("Frozen exam contains no valid frames")

    train_candidates = {
        name: recs
        for name, (_, recs) in discovered.items()
        if name.casefold() not in exam_name_set
    }
    if not train_candidates:
        raise ValueError("No training recordings remain outside frozen exam")

    if len(train_candidates) >= 6:
        fit_names, tuning_names = _stratified_split(
            train_candidates,
            ratio=0.18,
            salt="poe2_ui_tuning_split_v1",
            prefer_larger_train=True,
        )
    else:
        fit_names = sorted(train_candidates, key=str.casefold)
        tuning_names = []

    tuning_map = {n: train_candidates[n] for n in tuning_names}
    fit_map = {n: train_candidates[n] for n in fit_names}

    tuning_sequences, tuning_kept_hashes, tuning_raw_frames, tuning_exam_overlaps, _, tuning_intra_removed = (
        _filter_split_records(tuning_map, exam_blocked_hashes=exam_blocked_hashes, deduplicate=True)
        if tuning_map
        else ([], set(), 0, 0, 0, 0)
    )
    fit_sequences, fit_kept_hashes, fit_raw_frames, fit_exam_overlaps, fit_tuning_overlaps, fit_intra_removed = (
        _filter_split_records(
            fit_map,
            exam_blocked_hashes=exam_blocked_hashes,
            secondary_blocked_hashes=tuning_kept_hashes,
            deduplicate=True,
        )
    )
    if not fit_sequences:
        raise ValueError("No non-overlapping training frames remain after deduplication")

    exact_overlap = len((fit_kept_hashes | tuning_kept_hashes) & exam_kept_hashes)
    if exact_overlap != 0:
        raise RuntimeError("Data leakage detected between training and frozen exam")

    all_contexts = sorted(
        set(KNOWN_CONTEXTS)
        | {rec.context for seq in (fit_sequences + tuning_sequences + exam_sequences) for rec in seq}
    )
    present_contexts = sorted(
        {rec.context for seq in (fit_sequences + tuning_sequences + exam_sequences) for rec in seq}
    )
    context_to_id = {name: i for i, name in enumerate(present_contexts)}

    raw_econ, sidecar_status, sidecar_sha256 = _load_ui_economy_weights(Path(root), rec_root)
    prior_scored = _load_prior_scored_digests(out_dir, exam_index["exam_id"])
    stale_econ = {d for d in raw_econ if d in prior_scored}
    remaining_econ = {d: v for d, v in raw_econ.items() if d not in prior_scored}
    tuning_all_hashes = {rec.sha256 for recs in tuning_map.values() for rec in recs}
    eval_hashes = exam_blocked_hashes | exam_kept_hashes | tuning_all_hashes
    heldout_econ = {d for d in remaining_econ if d in eval_hashes}
    candidate_econ = {d: v for d, v in remaining_econ.items() if d not in eval_hashes}
    fit_digest_counts = Counter(rec.sha256 for recs in fit_map.values() for rec in recs)
    econ_stats: dict[str, Any] = {
        "applied": {},
        "synthetic": set(),
        "blank": set(),
        "non_click": set(),
        "duplicate_skipped": 0,
    }

    fit_encoded = _encode_sequence_tensors(
        fit_sequences,
        context_to_id,
        economy_weights=candidate_econ if candidate_econ else None,
        economy_stats=econ_stats if candidate_econ else None,
    )
    tuning_encoded = _encode_sequence_tensors(tuning_sequences, context_to_id)
    exam_encoded = _encode_sequence_tensors(exam_sequences, context_to_id)

    applied_econ: dict[str, int] = econ_stats["applied"]
    for digest in applied_econ:
        extra_dups = max(0, fit_digest_counts.get(digest, 1) - 1)
        econ_stats["duplicate_skipped"] += extra_dups
    accounted_candidates = (
        set(applied_econ)
        | econ_stats["synthetic"]
        | econ_stats["blank"]
        | econ_stats["non_click"]
    )
    unseen_econ = set(candidate_econ) - accounted_candidates
    applied_points = list(applied_econ.values())
    net_points = sum(applied_points)
    gross_pos = sum(v for v in applied_points if v > 0)
    gross_neg = sum(v for v in applied_points if v < 0)
    scored_digests = sorted(prior_scored | set(applied_econ))
    economy_summary: dict[str, Any] = {
        "sidecar_file": _UI_ECONOMY_FILE,
        "sidecar_status": sidecar_status,
        "sidecar_sha256": sidecar_sha256,
        "points_per_exalted": _ECONOMY_POINTS_PER_EXALTED,
        "applied_events": len(applied_points),
        "positive_events": sum(1 for v in applied_points if v > 0),
        "negative_events": sum(1 for v in applied_points if v < 0),
        "net_points": net_points,
        "gross_positive_points": gross_pos,
        "gross_negative_points": gross_neg,
        "max_abs_points": max((abs(v) for v in applied_points), default=0),
        "net_exalted": net_points / float(_ECONOMY_POINTS_PER_EXALTED),
        "rejected_stale": len(stale_econ),
        "rejected_heldout": len(heldout_econ),
        "rejected_non_click": len(econ_stats["non_click"]),
        "rejected_synthetic": len(econ_stats["synthetic"]),
        "rejected_blank": len(econ_stats["blank"]),
        "rejected_unseen": len(unseen_econ),
        "duplicate_skipped": econ_stats["duplicate_skipped"],
        "applied_digests": sorted(applied_econ),
        "scored_digests": scored_digests,
    }

    train_for_baseline = fit_encoded + tuning_encoded
    baselines = _compute_train_baselines(train_for_baseline, present_contexts)
    model, train_info = _train_model(
        fit_encoded,
        tuning_encoded,
        present_contexts,
        baselines,
        torch_device,
    )
    tasks = _evaluate_model(model, exam_encoded, present_contexts, baselines)

    vendor_present = any(
        "vendor" in rec.context
        for seq in (fit_sequences + tuning_sequences + exam_sequences)
        for rec in seq
    )
    unsupported_tasks = {
        "vendor_panel": {
            "supported": vendor_present,
            "heldout_samples": sum(
                1 for seq in exam_sequences for rec in seq if "vendor" in rec.context
            ),
            "reason": (
                "vendor panel frames present"
                if vendor_present
                else "no vendor panel frames present in recordings"
            ),
        },
        "actual_sale_success": {
            "supported": False,
            "heldout_samples": 0,
            "is_actual_sale_success": False,
            "reason": "offline UI recordings do not log vendor sale or trade outcomes; metric intentionally omitted",
        },
    }

    model_path = out_dir / "model.pt"
    checkpoint = {
        "version": 1,
        "architecture": "UIVisionSequenceNet",
        "img_size": [IMG_HEIGHT, IMG_WIDTH],
        "contexts": present_contexts,
        "buttons": list(BUTTON_CLASSES),
        "exam_id": exam_index["exam_id"],
        "state_dict": model.state_dict(),
    }
    model_sha256 = _atomic_save_torch(model_path, checkpoint)

    train_recording_names = sorted(fit_names + tuning_names, key=str.casefold)
    summary: dict[str, Any] = {
        "version": 1,
        "mode": "offline_non_actuating_ui_exam",
        "device": str(torch_device),
        "source_root": str(rec_root),
        "out_dir": str(out_dir),
        "exam_id": exam_index["exam_id"],
        "frozen_exam_created": exam_created,
        "model_path": str(model_path),
        "model_sha256": model_sha256,
        "known_contexts": all_contexts,
        "observed_contexts": present_contexts,
        "splits": {
            "total_recordings": len(discovered),
            "train_recording_count": len(train_recording_names),
            "fit_recording_count": len(fit_names),
            "tuning_recording_count": len(tuning_names),
            "exam_recording_count": len(exam_index["exam_recordings"]),
            "train_recordings": train_recording_names,
            "fit_recordings": fit_names,
            "tuning_recordings": tuning_names,
            "exam_recordings": exam_index["exam_recordings"],
        },
        "deduplication": {
            "exam_raw_frames": exam_raw_frames,
            "exam_kept_frames": sum(len(s) for s in exam_sequences),
            "exam_intra_duplicates_removed": exam_intra_removed,
            "train_raw_frames": fit_raw_frames + tuning_raw_frames,
            "train_kept_frames": sum(len(s) for s in fit_sequences) + sum(len(s) for s in tuning_sequences),
            "fit_kept_frames": sum(len(s) for s in fit_sequences),
            "tuning_kept_frames": sum(len(s) for s in tuning_sequences),
            "train_exam_overlaps_removed": fit_exam_overlaps + tuning_exam_overlaps,
            "train_tuning_overlaps_removed": fit_tuning_overlaps,
            "train_intra_duplicates_removed": fit_intra_removed + tuning_intra_removed,
            "exact_overlap_after_cleanup": exact_overlap,
        },
        "training": train_info,
        "economy": economy_summary,
        "tasks": tasks,
        "unsupported_tasks": unsupported_tasks,
        "elapsed_seconds": round(time.time() - started, 3),
    }

    history_entry = {
        "time": time.time(),
        "exam_id": summary["exam_id"],
        "model_sha256": model_sha256,
        "device": str(torch_device),
        "train_recordings": summary["splits"]["train_recording_count"],
        "train_frames": summary["deduplication"]["train_kept_frames"],
        "exam_frames": summary["deduplication"]["exam_kept_frames"],
        "economy": {
            "sidecar_sha256": sidecar_sha256,
            "applied_events": economy_summary["applied_events"],
            "net_points": economy_summary["net_points"],
            "applied_digests": economy_summary["applied_digests"],
            "scored_digests": scored_digests,
        },
        "tasks": tasks,
    }
    _atomic_append_jsonl(out_dir / "frozen_exam" / "results.jsonl", history_entry)
    _atomic_write_bytes(
        out_dir / "summary.json",
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False).encode("utf-8"),
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    result = run(args.root, args.out, args.device)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
