import argparse
from collections import Counter, defaultdict
import hashlib
import hmac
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

from . import vision_exam, vision_exam_v2

SCHEMA_VERSION = 1
ALLOWED_INFER_KINDS = ("town_move", "waypoint_open", "waypoint_select")
ALL_RECORD_KINDS = ("town_move", "waypoint_open", "waypoint_select", "area_transition")
CANONICAL_WASD = ("move_up", "move_down", "move_left", "move_right")
WASD_SET = frozenset(CANONICAL_WASD)

FRAME_HEIGHT = 576
FRAME_WIDTH = 960
MASK_TOP = 245
MASK_RIGHT = 435
GRID_H = 9
GRID_W = 15
EDGE_H = 36
EDGE_W = 60

_UNMASKED_CELL_MASK = np.ones((GRID_H, GRID_W), dtype=bool)
_UNMASKED_CELL_MASK[3:, :7] = False
_UNMASKED_CELL_INDICES = np.flatnonzero(_UNMASKED_CELL_MASK.reshape(-1))
_NUM_CELLS = int(_UNMASKED_CELL_INDICES.size)
COLOR_DIM = _NUM_CELLS * 3
EDGE_DIM = _NUM_CELLS
FEATURE_DIM = COLOR_DIM + EDGE_DIM

MIN_COLOR_COS = 0.80
MIN_EDGE_COS = 0.65
MAX_COLOR_MAD = 0.10
MIN_VISUAL_SIM = 0.82
MOVE_MARGIN_MIN = 0.03
MOVE_VOTE_SHARE_MIN = 0.70
CLICK_NEIGHBOR_SIM_WINDOW = 0.04
CLICK_AMBIGUITY_RADIUS = 0.04
CLICK_COORD_TOLERANCE = 0.05
TOP_K = 5

MOVE_MIN_ACTION_ACC = 0.75
MOVE_MIN_PRED_ACC = 0.85
CLICK_MIN_ACTION_ACC = 0.80
CLICK_MIN_COORD_ACC = 0.80

MAX_ARTIFACT_BYTES = 64 * 1024 * 1024
MAX_MANIFEST_BYTES = 32 * 1024 * 1024

_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _is_reserved_name(name: str) -> bool:
    checker = getattr(os.path, "isreserved", None)
    if callable(checker):
        return bool(checker(name))
    return PureWindowsPath(name).is_reserved()


def _is_reparse_or_link(info: os.stat_result) -> bool:
    return bool(stat.S_ISLNK(info.st_mode) or (getattr(info, "st_file_attributes", 0) & 1024))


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
        _is_reparse_or_link(info)
        or path.resolve(strict=True) != path.resolve(strict=False)
        or not (
            stat.S_ISDIR(info.st_mode)
            or (stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
        )
    ):
        raise ValueError(f"Redirected or shared path: {path}")
    return path


def _safe_existing_dir(path: Path) -> Path:
    raw = Path(path)
    info = raw.lstat()
    if _is_reparse_or_link(info) or not stat.S_ISDIR(info.st_mode):
        raise ValueError(f"Unsafe directory path: {path}")
    resolved = raw.resolve(strict=True)
    if resolved != raw.resolve(strict=False):
        raise ValueError(f"Redirected directory path: {path}")
    return resolved


def _read_safe_file_bytes(path: Path, *, max_bytes: int) -> bytes:
    info = path.lstat()
    if (
        _is_reparse_or_link(info)
        or not stat.S_ISREG(info.st_mode)
        or info.st_nlink != 1
        or info.st_size <= 0
        or info.st_size > max_bytes
    ):
        raise ValueError(f"Unsafe regular file: {path}")
    if path.resolve(strict=True) != path.resolve(strict=False):
        raise ValueError(f"Redirected file path: {path}")
    return path.read_bytes()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _unique_json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, val in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        out[key] = val
    return out


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"Invalid JSON constant: {token}")


def _loads_strict(raw: bytes) -> Any:
    return json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=_unique_json_pairs,
        parse_constant=_reject_json_constant,
    )


def _encode_json(value: Any) -> bytes:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")


def _encode_compact_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")


def _write_bytes_atomic(path: Path, data: bytes) -> None:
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


def _is_finite_number(val: Any) -> bool:
    return type(val) in (int, float) and math.isfinite(float(val))


def _is_exact_zone_name(val: Any) -> bool:
    return isinstance(val, str) and bool(val) and val == val.strip()


def _canonical_wasd(actions: Any) -> list[str] | None:
    if not isinstance(actions, list) or not actions or not all(type(a) is str for a in actions):
        return None
    seen = set(actions)
    if len(seen) != len(actions) or not seen <= WASD_SET:
        return None
    if {"move_up", "move_down"} <= seen or {"move_left", "move_right"} <= seen:
        return None
    return [k for k in CANONICAL_WASD if k in seen]


def _parse_cursor(raw: Any) -> tuple[float, float] | None:
    if not isinstance(raw, list) or len(raw) != 2:
        return None
    if not (_is_finite_number(raw[0]) and _is_finite_number(raw[1])):
        return None
    u = float(raw[0])
    v = float(raw[1])
    if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
        return None
    return (u, v)


def _route_key(zone: str, target: str) -> str:
    return f"{zone}\u2192{target}"


def _bucket_key(kind: str, zone: str, target: str) -> str:
    return f"{kind}|{zone}|{target}"


def _mask_frame(frame_bgr: np.ndarray) -> np.ndarray:
    work = frame_bgr.copy()
    work[MASK_TOP:, :MASK_RIGHT] = 0
    return work


def _is_blank_frame(masked_bgr: np.ndarray) -> bool:
    return bool(int((masked_bgr.max(axis=(0, 1)) - masked_bgr.min(axis=(0, 1))).max()) <= 1)


def _validate_bgr_frame(frame_bgr: Any) -> np.ndarray | None:
    if (
        not isinstance(frame_bgr, np.ndarray)
        or frame_bgr.shape != (FRAME_HEIGHT, FRAME_WIDTH, 3)
        or frame_bgr.dtype != np.uint8
    ):
        return None
    masked = _mask_frame(frame_bgr)
    if _is_blank_frame(masked):
        return None
    return masked


def _extract_feature_from_masked(masked_bgr: np.ndarray) -> np.ndarray:
    color_small = cv2.resize(masked_bgr, (GRID_W, GRID_H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    color_flat = color_small.reshape(GRID_H * GRID_W, 3)[_UNMASKED_CELL_INDICES].reshape(-1)
    gray = cv2.cvtColor(masked_bgr, cv2.COLOR_BGR2GRAY)
    gray_mid = cv2.resize(gray, (EDGE_W, EDGE_H), interpolation=cv2.INTER_AREA).astype(np.float32)
    gx = np.abs(np.diff(gray_mid, axis=1, prepend=gray_mid[:, :1]))
    gy = np.abs(np.diff(gray_mid, axis=0, prepend=gray_mid[:1, :]))
    grad = np.clip((gx + gy) / 255.0, 0.0, 1.0)
    mask_row_edge = int(math.floor(MASK_TOP * EDGE_H / FRAME_HEIGHT)) - 1
    mask_col_edge = int(math.ceil(MASK_RIGHT * EDGE_W / FRAME_WIDTH)) + 1
    grad[max(0, mask_row_edge):, : min(EDGE_W, mask_col_edge)] = 0.0
    edge_small = cv2.resize(grad, (GRID_W, GRID_H), interpolation=cv2.INTER_AREA).astype(np.float32)
    edge_flat = edge_small.reshape(GRID_H * GRID_W)[_UNMASKED_CELL_INDICES]
    vec = np.concatenate([color_flat, edge_flat], axis=0)
    return np.round(vec, 4).astype(np.float32)


def _decode_frame_bytes(raw: bytes) -> tuple[np.ndarray, str] | None:
    buf = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    masked = _validate_bgr_frame(bgr)
    if masked is None:
        return None
    pixel_sha = _sha256_bytes(masked.tobytes())
    feat = _extract_feature_from_masked(masked)
    return feat, pixel_sha


def _centered_cosine(q: np.ndarray, p: np.ndarray) -> np.ndarray:
    q_c = q - float(np.mean(q))
    q_norm = float(np.linalg.norm(q_c))
    p_c = p - np.mean(p, axis=1, keepdims=True)
    p_norms = np.linalg.norm(p_c, axis=1)
    if q_norm < 1e-6:
        return np.zeros(p.shape[0], dtype=np.float32)
    denom = np.maximum(p_norms * q_norm, 1e-8)
    return np.where(p_norms > 1e-6, (p_c @ q_c) / denom, 0.0).astype(np.float32)


def _visual_similarity(
    query: np.ndarray,
    proto_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    q = query.astype(np.float32)
    p = proto_matrix.astype(np.float32)
    q_col, q_edge = q[:COLOR_DIM], q[COLOR_DIM:]
    p_col, p_edge = p[:, :COLOR_DIM], p[:, COLOR_DIM:]

    color_mad = np.mean(np.abs(p_col - q_col[None, :]), axis=1)
    color_cos = _centered_cosine(q_col, p_col)

    edge_mad = np.mean(np.abs(p_edge - q_edge[None, :]), axis=1)
    q_edge_std = float(np.std(q_edge))
    p_edge_std = np.std(p_edge, axis=1)
    raw_edge_cos = _centered_cosine(q_edge, p_edge)
    flat_edge_sim = np.clip(1.0 - edge_mad / 0.08, 0.0, 1.0)
    edge_cos = np.where((q_edge_std < 1e-4) & (p_edge_std < 1e-4), flat_edge_sim, raw_edge_cos).astype(np.float32)

    l1_sim = np.clip(1.0 - color_mad / 0.15, 0.0, 1.0)
    sim = (
        0.45 * np.clip(color_cos, 0.0, 1.0)
        + 0.25 * np.clip(edge_cos, 0.0, 1.0)
        + 0.30 * l1_sim
    ).astype(np.float32)
    return sim, color_cos, edge_cos, color_mad


def _resolve_rec_and_exclusion_roots(root: Path) -> tuple[Path, Path]:
    resolved = _safe_existing_dir(root)
    if resolved.name.casefold() == "town_recordings":
        return resolved, resolved.parent
    return _safe_child(resolved, "town_recordings"), resolved


def _existing_old_exam_exclusions(base_root: Path) -> tuple[set[str], set[str]]:
    hashes: set[str] = set()
    sessions: set[str] = set()
    try:
        v1_dir = _safe_child(base_root, "vision_exam")
    except ValueError:
        v1_dir = None
    if v1_dir is not None and v1_dir.is_dir():
        hashes.update(vision_exam.excluded(base_root))
        index_path = _safe_child(v1_dir, "index.json")
        if index_path.is_file():
            index = _loads_strict(_read_safe_file_bytes(index_path, max_bytes=MAX_ARTIFACT_BYTES))
            for name in index.get("validation_sessions", ()):
                if isinstance(name, str) and name:
                    sessions.add(name.casefold())

    try:
        v2_dir = _safe_child(base_root, "vision_exam_v2")
    except ValueError:
        v2_dir = None
    if v2_dir is not None and v2_dir.is_dir():
        hashes.update(vision_exam_v2.excluded(base_root))
        sel_path = _safe_child(v2_dir, "selection.json")
        if sel_path.is_file():
            record = _loads_strict(_read_safe_file_bytes(sel_path, max_bytes=MAX_ARTIFACT_BYTES))
            for part in record.get("state", {}).get("parts", ()):
                name = part.get("session")
                if isinstance(name, str) and name:
                    sessions.add(name.casefold())

    for extra_name, sub_file in (("nav_exam", "index.json"), ("frozen_exam", "index.json")):
        try:
            extra_dir = _safe_child(base_root, extra_name)
        except ValueError:
            continue
        if extra_dir.is_dir():
            idx_path = _safe_child(extra_dir, sub_file)
            if idx_path.is_file():
                try:
                    idx = _loads_strict(_read_safe_file_bytes(idx_path, max_bytes=MAX_ARTIFACT_BYTES))
                except (OSError, ValueError):
                    continue
                for k, v in idx.get("files", {}).items():
                    if isinstance(k, str) and k.lower().endswith(".jpg") and isinstance(v, str) and _SHA256_RE.fullmatch(v):
                        hashes.add(v)
                for h in idx.get("excluded_image_hashes", ()):
                    if isinstance(h, str) and _SHA256_RE.fullmatch(h):
                        hashes.add(h)
                for key in ("sessions", "exam_recordings"):
                    for name in idx.get(key, ()):
                        if isinstance(name, str) and name:
                            sessions.add(name.casefold())
    return hashes, sessions


def _parse_frame_rel(raw_frame: Any, frames_dir: Path) -> tuple[str, Path] | None:
    if not isinstance(raw_frame, str) or not raw_frame:
        return None
    parts = raw_frame.replace("\\", "/").split("/")
    if len(parts) != 2 or parts[0] != "frames" or not parts[1].lower().endswith(".jpg"):
        return None
    try:
        img_path = _safe_child(frames_dir, parts[1])
    except ValueError:
        return None
    if not img_path.is_file():
        return None
    return f"frames/{parts[1]}", img_path


def _parse_manifest_session(folder: Path, session_id: str) -> dict[str, Any] | None:
    try:
        manifest_path = _safe_child(folder, "manifest.jsonl")
    except ValueError:
        return None
    if not manifest_path.is_file():
        return None
    try:
        raw_manifest = _read_safe_file_bytes(manifest_path, max_bytes=MAX_MANIFEST_BYTES)
    except (OSError, ValueError):
        return None
    try:
        frames_dir = _safe_child(folder, "frames")
    except ValueError:
        return None

    parsed_rows: list[dict[str, Any]] = []
    rejected_rows = 0
    unverified_transitions = 0
    raw_lines = raw_manifest.splitlines()
    for line_idx, line in enumerate(raw_lines):
        if not line.strip():
            continue
        try:
            row = _loads_strict(line)
        except (ValueError, UnicodeError):
            rejected_rows += 1
            continue
        if not isinstance(row, dict):
            rejected_rows += 1
            continue
        if type(row.get("version")) is not int or row["version"] != SCHEMA_VERSION:
            rejected_rows += 1
            continue
        if row.get("session_id") != session_id:
            rejected_rows += 1
            continue
        t_raw = row.get("t")
        utc_raw = row.get("utc_ms")
        zone = row.get("zone")
        kind = row.get("kind")
        if (
            not _is_finite_number(t_raw)
            or not _is_finite_number(utc_raw)
            or float(utc_raw) <= 0.0
            or not _is_exact_zone_name(zone)
            or kind not in ALL_RECORD_KINDS
        ):
            rejected_rows += 1
            continue
        quest_target = row.get("quest_target")
        if quest_target is not None and not _is_exact_zone_name(quest_target):
            rejected_rows += 1
            continue

        frame_rel: str | None = None
        img_path: Path | None = None
        img_sha: str | None = None
        pixel_sha: str | None = None
        feat: np.ndarray | None = None

        raw_frame = row.get("frame")
        if kind != "area_transition" or raw_frame is not None:
            if not frames_dir.is_dir():
                rejected_rows += 1
                continue
            parsed_frame = _parse_frame_rel(raw_frame, frames_dir)
            if parsed_frame is None:
                rejected_rows += 1
                continue
            frame_rel, img_path = parsed_frame
            try:
                raw_img = _read_safe_file_bytes(img_path, max_bytes=MAX_ARTIFACT_BYTES)
            except (OSError, ValueError):
                rejected_rows += 1
                continue
            decoded = _decode_frame_bytes(raw_img)
            if decoded is None:
                rejected_rows += 1
                continue
            feat, pixel_sha = decoded
            img_sha = _sha256_bytes(raw_img)

        if kind == "town_move":
            actions = _canonical_wasd(row.get("actions"))
            if actions is None or row.get("target") is not None:
                rejected_rows += 1
                continue
            raw_cur = row.get("cursor")
            cursor = None if raw_cur is None else _parse_cursor(raw_cur)
            if raw_cur is not None and cursor is None:
                rejected_rows += 1
                continue
            parsed_rows.append(
                dict(
                    line_idx=line_idx,
                    raw_row=row,
                    t=float(t_raw),
                    utc_ms=float(utc_raw),
                    zone=zone,
                    kind=kind,
                    frame=frame_rel,
                    path=img_path,
                    sha256=img_sha,
                    pixel_sha256=pixel_sha,
                    feature=feat,
                    actions=actions,
                    cursor=None,
                    target=None,
                    quest_target=quest_target,
                )
            )
        elif kind == "waypoint_open":
            if row.get("actions") not in (["mouse_left"], []) or row.get("target") is not None:
                rejected_rows += 1
                continue
            cursor = _parse_cursor(row.get("cursor"))
            if cursor is None:
                rejected_rows += 1
                continue
            parsed_rows.append(
                dict(
                    line_idx=line_idx,
                    raw_row=row,
                    t=float(t_raw),
                    utc_ms=float(utc_raw),
                    zone=zone,
                    kind=kind,
                    frame=frame_rel,
                    path=img_path,
                    sha256=img_sha,
                    pixel_sha256=pixel_sha,
                    feature=feat,
                    actions=["mouse_left"],
                    cursor=cursor,
                    target=None,
                    quest_target=quest_target,
                )
            )
        elif kind == "waypoint_select":
            target = row.get("target")
            if row.get("actions") != ["mouse_left"] or not _is_exact_zone_name(target) or target == zone:
                rejected_rows += 1
                continue
            cursor = _parse_cursor(row.get("cursor"))
            if cursor is None:
                rejected_rows += 1
                continue
            parsed_rows.append(
                dict(
                    line_idx=line_idx,
                    raw_row=row,
                    t=float(t_raw),
                    utc_ms=float(utc_raw),
                    zone=zone,
                    kind=kind,
                    frame=frame_rel,
                    path=img_path,
                    sha256=img_sha,
                    pixel_sha256=pixel_sha,
                    feature=feat,
                    actions=["mouse_left"],
                    cursor=cursor,
                    target=target,
                    quest_target=quest_target,
                )
            )
        else:
            verified = row.get("verified") is True
            target = row.get("target")
            from_zone = row.get("from_zone")
            open_t = row.get("open_t")
            select_t = row.get("select_t")
            if not verified:
                unverified_transitions += 1
            parsed_rows.append(
                dict(
                    line_idx=line_idx,
                    raw_row=row,
                    t=float(t_raw),
                    utc_ms=float(utc_raw),
                    zone=zone,
                    kind=kind,
                    frame=frame_rel,
                    path=img_path,
                    sha256=img_sha,
                    pixel_sha256=pixel_sha,
                    feature=feat,
                    verified=verified,
                    target=target if _is_exact_zone_name(target) else None,
                    from_zone=from_zone if _is_exact_zone_name(from_zone) else None,
                    open_t=float(open_t) if _is_finite_number(open_t) else None,
                    select_t=float(select_t) if _is_finite_number(select_t) else None,
                    quest_target=quest_target,
                )
            )

    if not parsed_rows:
        return dict(
            session_id=session_id,
            folder=folder,
            rows=[],
            transitions=[],
            raw_hashes=set(),
            pixel_hashes=set(),
            rejected_rows=rejected_rows,
            unverified_transitions=unverified_transitions,
            earliest_utc_ms=0.0,
        )

    parsed_rows.sort(key=lambda r: (r["t"], r["line_idx"]))
    transitions = _extract_proven_transitions(parsed_rows, session_id)
    all_raw_hashes = {r["sha256"] for r in parsed_rows if r.get("sha256")}
    all_pixel_hashes = {r["pixel_sha256"] for r in parsed_rows if r.get("pixel_sha256")}
    return dict(
        session_id=session_id,
        folder=folder,
        rows=parsed_rows,
        transitions=transitions,
        raw_hashes=all_raw_hashes,
        pixel_hashes=all_pixel_hashes,
        rejected_rows=rejected_rows,
        unverified_transitions=unverified_transitions,
        earliest_utc_ms=min(r["utc_ms"] for r in parsed_rows),
    )


def _extract_proven_transitions(rows: list[dict[str, Any]], session_id: str) -> list[dict[str, Any]]:
    transitions: list[dict[str, Any]] = []
    consumed_indices: set[int] = set()
    last_boundary_pos = -1

    for tr_pos, tr in enumerate(rows):
        if tr["kind"] != "area_transition":
            continue
        if (
            not tr["verified"]
            or tr["target"] is None
            or tr["from_zone"] is None
            or tr["open_t"] is None
            or tr["select_t"] is None
            or tr["zone"] != tr["target"]
            or tr["from_zone"] == tr["zone"]
            or not (tr["open_t"] <= tr["select_t"] <= tr["t"])
        ):
            last_boundary_pos = tr_pos
            continue

        open_matches = [
            pos
            for pos in range(last_boundary_pos + 1, tr_pos)
            if pos not in consumed_indices
            and rows[pos]["kind"] == "waypoint_open"
            and rows[pos]["zone"] == tr["from_zone"]
            and rows[pos]["line_idx"] < tr["line_idx"]
            and math.isclose(rows[pos]["t"], tr["open_t"], rel_tol=0.0, abs_tol=1e-6)
        ]
        if len(open_matches) != 1:
            last_boundary_pos = tr_pos
            continue
        open_pos = open_matches[0]
        open_row = rows[open_pos]

        select_matches = [
            pos
            for pos in range(open_pos + 1, tr_pos)
            if pos not in consumed_indices
            and rows[pos]["kind"] == "waypoint_select"
            and rows[pos]["zone"] == tr["from_zone"]
            and rows[pos]["target"] == tr["target"]
            and open_row["line_idx"] < rows[pos]["line_idx"] < tr["line_idx"]
            and open_row["t"] <= rows[pos]["t"] <= tr["t"]
            and math.isclose(rows[pos]["t"], tr["select_t"], rel_tol=0.0, abs_tol=1e-6)
        ]
        if len(select_matches) != 1:
            last_boundary_pos = tr_pos
            continue
        select_pos = select_matches[0]
        select_row = rows[select_pos]

        move_start = open_pos
        while move_start > last_boundary_pos + 1:
            prev_row = rows[move_start - 1]
            if prev_row["kind"] == "area_transition" or prev_row["zone"] != tr["from_zone"]:
                break
            move_start -= 1

        move_positions = [
            pos
            for pos in range(move_start, open_pos)
            if pos not in consumed_indices
            and rows[pos]["kind"] == "town_move"
            and rows[pos]["zone"] == tr["from_zone"]
            and rows[pos]["line_idx"] < open_row["line_idx"]
            and rows[pos]["t"] <= open_row["t"]
        ]

        consumed_indices.add(open_pos)
        consumed_indices.add(select_pos)
        consumed_indices.update(move_positions)

        move_rows = [rows[pos] for pos in move_positions]
        transitions.append(
            dict(
                session_id=session_id,
                source_zone=tr["from_zone"],
                target_zone=tr["target"],
                open_row=open_row,
                select_row=select_row,
                move_rows=move_rows,
                transition_row=tr,
            )
        )
        last_boundary_pos = tr_pos

    return transitions


def _scan_frozen_town_exam(base: Path, session_ids: list[str], dest: Path | None = None) -> dict[str, Any]:
    if (
        not isinstance(session_ids, list)
        or not session_ids
        or not all(isinstance(s, str) and _HEX32_RE.fullmatch(s) for s in session_ids)
        or len(set(session_ids)) != len(session_ids)
    ):
        raise ValueError("Invalid frozen town exam sessions")
    files: dict[str, str] = {}
    total_transitions = 0
    ordered_ids = sorted(session_ids)

    def copy_or_hash(path: Path) -> bytes:
        raw = _read_safe_file_bytes(path, max_bytes=MAX_ARTIFACT_BYTES)
        rel = path.relative_to(base).as_posix()
        files[rel] = _sha256_bytes(raw)
        if dest is not None:
            out_file = dest / rel
            out_file.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(out_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
        return raw

    for sid in ordered_ids:
        folder = _safe_child(base, sid)
        manifest_path = _safe_child(folder, "manifest.jsonl")
        raw_manifest = copy_or_hash(manifest_path)
        lines = [ln for ln in raw_manifest.splitlines() if ln.strip()]
        if not lines:
            raise ValueError(f"Empty frozen town exam manifest: {sid}")
        frames_dir = _safe_child(folder, "frames")
        seen_frames: set[str] = set()
        for line in lines:
            row = _loads_strict(line)
            if not isinstance(row, dict) or row.get("session_id") != sid:
                raise ValueError(f"Invalid frozen town exam row: {sid}")
            raw_frame = row.get("frame")
            if raw_frame is not None:
                parsed = _parse_frame_rel(raw_frame, frames_dir)
                if parsed is None:
                    raise ValueError(f"Invalid frozen town exam frame: {sid}")
                rel_name, img_path = parsed
                rel_key = f"{sid}/{rel_name}"
                if rel_key not in seen_frames:
                    copy_or_hash(img_path)
                    seen_frames.add(rel_key)
        parsed_sess = _parse_manifest_session(folder, sid)
        if parsed_sess is None or not parsed_sess["transitions"]:
            raise ValueError(f"Frozen town exam session lacks proven transitions: {sid}")
        total_transitions += len(parsed_sess["transitions"])

    index: dict[str, Any] = dict(
        version=SCHEMA_VERSION,
        sessions=ordered_ids,
        transitions=total_transitions,
        files=dict(sorted(files.items())),
    )
    index["exam_id"] = _sha256_bytes(_encode_compact_json(index))
    return index


def _freeze_town_exam(exam_dir: Path, exam_sessions: list[dict[str, Any]]) -> dict[str, Any]:
    sids = sorted(s["session_id"] for s in exam_sessions)
    by_id = {s["session_id"]: s for s in exam_sessions}
    with tempfile.TemporaryDirectory(dir=exam_dir.parent) as tmp:
        stage = Path(tmp) / "town_exam"
        dest_sessions = stage / "sessions"
        dest_sessions.mkdir(parents=True)
        for sid in sids:
            src_folder = by_id[sid]["folder"]
            dst_folder = dest_sessions / sid
            dst_frames = dst_folder / "frames"
            dst_frames.mkdir(parents=True)
            src_manifest = _safe_child(src_folder, "manifest.jsonl")
            raw_manifest = _read_safe_file_bytes(src_manifest, max_bytes=MAX_MANIFEST_BYTES)
            (dst_folder / "manifest.jsonl").write_bytes(raw_manifest)
            src_frames = _safe_child(src_folder, "frames")
            copied: set[str] = set()
            for line in raw_manifest.splitlines():
                if not line.strip():
                    continue
                try:
                    row = _loads_strict(line)
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(row, dict):
                    continue
                raw_frame = row.get("frame")
                if raw_frame is not None and src_frames.is_dir():
                    parsed = _parse_frame_rel(raw_frame, src_frames)
                    if parsed is not None:
                        rel_name, img_path = parsed
                        if rel_name not in copied:
                            (dst_folder / rel_name).write_bytes(_read_safe_file_bytes(img_path, max_bytes=MAX_ARTIFACT_BYTES))
                            copied.add(rel_name)
        index = _scan_frozen_town_exam(dest_sessions, sids)
        _write_bytes_atomic(stage / "index.json", _encode_json(index))
        stage.rename(exam_dir)
    return index


def _load_frozen_town_exam(exam_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    index_path = _safe_child(exam_dir, "index.json")
    if not index_path.is_file():
        raise ValueError("Missing frozen town exam index.json")
    stored = _loads_strict(_read_safe_file_bytes(index_path, max_bytes=MAX_ARTIFACT_BYTES))
    if not isinstance(stored, dict):
        raise ValueError("Invalid frozen town exam index")
    sessions_base = _safe_child(exam_dir, "sessions")
    if not sessions_base.is_dir():
        raise ValueError("Missing frozen town exam sessions directory")
    sids = stored.get("sessions")
    recomputed = _scan_frozen_town_exam(sessions_base, sids)
    if recomputed != stored:
        raise ValueError("Frozen town exam checksum mismatch")
    actual_entries = sorted(p.name for p in sessions_base.iterdir())
    if actual_entries != sorted(sids):
        raise ValueError("Unexpected entries in frozen town exam")

    loaded: list[dict[str, Any]] = []
    for sid in sorted(sids):
        folder = _safe_child(sessions_base, sid)
        sess = _parse_manifest_session(folder, sid)
        if sess is None or not sess["transitions"]:
            raise ValueError(f"Corrupted frozen town exam session: {sid}")
        loaded.append(sess)
    return stored, loaded


def _det_rank(session_id: str, salt: str) -> str:
    return _sha256_bytes(f"{salt}:{session_id}".encode("utf-8"))


def _split_sessions_for_exam(clean_sessions: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if len(clean_sessions) < 2:
        return clean_sessions, []
    by_stratum: dict[tuple[tuple[str, str], ...], list[dict[str, Any]]] = defaultdict(list)
    for sess in clean_sessions:
        routes = tuple(sorted({(t["source_zone"], t["target_zone"]) for t in sess["transitions"]}))
        by_stratum[routes].append(sess)

    train: list[dict[str, Any]] = []
    exam: list[dict[str, Any]] = []
    for stratum in sorted(by_stratum):
        group = sorted(by_stratum[stratum], key=lambda s: _det_rank(s["session_id"], "poe2_town_exam_v1"))
        if len(group) == 1:
            train.extend(group)
            continue
        k = max(1, int(round(len(group) * 0.25)))
        k = min(k, len(group) - 1)
        exam.extend(group[:k])
        train.extend(group[k:])

    if not exam:
        ordered = sorted(clean_sessions, key=lambda s: _det_rank(s["session_id"], "poe2_town_exam_v1"))
        exam = [ordered[0]]
        train = ordered[1:]
    if not train:
        exam.sort(key=lambda s: _det_rank(s["session_id"], "poe2_town_exam_v1"))
        train = [exam.pop()]

    train.sort(key=lambda s: s["session_id"])
    exam.sort(key=lambda s: s["session_id"])
    return train, exam


def _build_training_buckets(train_sessions: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[tuple[str, str], int]]:
    move_protos: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    open_protos: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    select_protos: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    wasd_sequences: dict[tuple[str, str], list[list[list[str]]]] = defaultdict(list)
    wasd_transitions: dict[tuple[str, str], dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    route_train_transitions: Counter[tuple[str, str]] = Counter()

    for sess in train_sessions:
        for tr in sess["transitions"]:
            pair = (tr["source_zone"], tr["target_zone"])
            route_train_transitions[pair] += 1

            seq_actions: list[list[str]] = []
            prev_key = "__start__"
            move_rows = tr["move_rows"]
            total_moves = max(1, len(move_rows))
            for idx, mrow in enumerate(move_rows):
                act = mrow["actions"]
                act_key = "+".join(act)
                seq_actions.append(act)
                wasd_transitions[pair][prev_key][act_key] += 1
                move_protos[pair].append(
                    dict(
                        feature=[round(float(x), 4) for x in mrow["feature"].tolist()],
                        actions=act,
                        step_norm=round(float(idx) / float(max(1, total_moves - 1)), 4) if total_moves > 1 else 0.0,
                        prev_action=prev_key,
                    )
                )
                prev_key = act_key
            if seq_actions:
                wasd_sequences[pair].append(seq_actions)

            orow = tr["open_row"]
            open_protos[pair].append(
                dict(
                    feature=[round(float(x), 4) for x in orow["feature"].tolist()],
                    cursor=[round(float(orow["cursor"][0]), 4), round(float(orow["cursor"][1]), 4)],
                )
            )

            srow = tr["select_row"]
            select_protos[pair].append(
                dict(
                    feature=[round(float(x), 4) for x in srow["feature"].tolist()],
                    cursor=[round(float(srow["cursor"][0]), 4), round(float(srow["cursor"][1]), 4)],
                )
            )

    buckets: dict[str, dict[str, Any]] = {}
    for pair in sorted(route_train_transitions):
        zone, target = pair
        if move_protos[pair]:
            trans_probs: dict[str, dict[str, float]] = {}
            for prev_k, counts in sorted(wasd_transitions[pair].items()):
                tot = float(sum(counts.values()))
                trans_probs[prev_k] = {ak: round(cnt / tot, 4) for ak, cnt in sorted(counts.items())}
            buckets[_bucket_key("town_move", zone, target)] = dict(
                kind="town_move",
                zone=zone,
                target=target,
                train_transitions=route_train_transitions[pair],
                prototypes=move_protos[pair],
                wasd_sequences=wasd_sequences[pair],
                transition_probs=trans_probs,
            )
        if open_protos[pair]:
            buckets[_bucket_key("waypoint_open", zone, target)] = dict(
                kind="waypoint_open",
                zone=zone,
                target=target,
                train_transitions=route_train_transitions[pair],
                prototypes=open_protos[pair],
            )
        if select_protos[pair]:
            buckets[_bucket_key("waypoint_select", zone, target)] = dict(
                kind="waypoint_select",
                zone=zone,
                target=target,
                train_transitions=route_train_transitions[pair],
                prototypes=select_protos[pair],
            )
    return buckets, dict(route_train_transitions)


def _predict_from_bucket(
    bucket: dict[str, Any],
    query_feat: np.ndarray,
    *,
    prev_action: str | None = None,
) -> dict[str, Any] | None:
    protos = bucket.get("prototypes")
    if not isinstance(protos, list) or not protos:
        return None
    kind = bucket["kind"]
    zone = bucket["zone"]
    target = bucket["target"]

    mat = np.asarray([p["feature"] for p in protos], dtype=np.float32)
    if mat.ndim != 2 or mat.shape[1] != FEATURE_DIM:
        return None
    sim, color_cos, edge_cos, color_mad = _visual_similarity(query_feat, mat)
    valid_mask = (
        (color_cos >= MIN_COLOR_COS)
        & (edge_cos >= MIN_EDGE_COS)
        & (color_mad <= MAX_COLOR_MAD)
        & (sim >= MIN_VISUAL_SIM)
    )
    valid_idx = np.flatnonzero(valid_mask)
    if valid_idx.size == 0:
        return None

    order = valid_idx[np.argsort(-sim[valid_idx])]
    best_sim = float(sim[order[0]])
    top = order[:TOP_K]

    if kind == "town_move":
        window_idx = [int(i) for i in top if float(sim[i]) >= best_sim - 0.06]
        if not window_idx:
            return None
        trans_probs = bucket.get("transition_probs") or {}
        prev_map = trans_probs.get(prev_action) if prev_action is not None else None

        scores: dict[tuple[str, ...], float] = defaultdict(float)
        best_by_action: dict[tuple[str, ...], float] = {}
        for i in window_idx:
            act = tuple(protos[i]["actions"])
            s_val = float(sim[i])
            w = math.exp((s_val - best_sim) / 0.03)
            if isinstance(prev_map, dict):
                prior = float(prev_map.get("+".join(act), 0.15))
                w *= 0.75 + 0.25 * prior
            scores[act] += w
            if act not in best_by_action or s_val > best_by_action[act]:
                best_by_action[act] = s_val

        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        chosen_act, chosen_score = ranked[0]
        total_score = sum(scores.values())
        vote_share = chosen_score / max(total_score, 1e-8)
        chosen_sim = best_by_action[chosen_act]

        competing_sims = [
            float(sim[i])
            for i in range(len(protos))
            if tuple(protos[i]["actions"]) != chosen_act
        ]
        runner_up_sim = max(competing_sims) if competing_sims else -1.0
        if runner_up_sim >= chosen_sim - MOVE_MARGIN_MIN:
            return None
        if vote_share < MOVE_VOTE_SHARE_MIN:
            return None

        margin_factor = 1.0 if runner_up_sim < 0.0 else min(1.0, max(0.0, (chosen_sim - runner_up_sim) / 0.08))
        conf = chosen_sim * (0.70 + 0.20 * vote_share + 0.10 * margin_factor)
        conf = round(float(min(1.0, max(0.0, conf))), 4)
        return dict(
            kind=kind,
            zone=zone,
            target=target,
            actions=list(chosen_act),
            cursor=None,
            confidence=conf,
        )

    if kind in ("waypoint_open", "waypoint_select"):
        close_idx = [int(i) for i in top if float(sim[i]) >= best_sim - CLICK_NEIGHBOR_SIM_WINDOW]
        if not close_idx:
            return None
        weights = [math.exp((float(sim[i]) - best_sim) / 0.025) for i in close_idx]
        w_sum = sum(weights)
        u_hat = sum(w * float(protos[i]["cursor"][0]) for w, i in zip(weights, close_idx)) / max(w_sum, 1e-8)
        v_hat = sum(w * float(protos[i]["cursor"][1]) for w, i in zip(weights, close_idx)) / max(w_sum, 1e-8)

        max_spread = 0.0
        for i in close_idx:
            du = float(protos[i]["cursor"][0]) - u_hat
            dv = float(protos[i]["cursor"][1]) - v_hat
            dist = math.hypot(du, dv)
            if dist > max_spread:
                max_spread = dist
        if max_spread > CLICK_AMBIGUITY_RADIUS:
            return None

        u_out = round(float(min(1.0, max(0.0, u_hat))), 4)
        v_out = round(float(min(1.0, max(0.0, v_hat))), 4)
        consistency = max(0.0, 1.0 - max_spread / max(CLICK_AMBIGUITY_RADIUS, 1e-6))
        conf = best_sim * (0.80 + 0.20 * consistency)
        conf = round(float(min(1.0, max(0.0, conf))), 4)
        return dict(
            kind=kind,
            zone=zone,
            target=target,
            actions=["mouse_left"],
            cursor=[u_out, v_out],
            confidence=conf,
        )

    return None


def _metrics_meet_approval(kind: str, metric: dict[str, Any]) -> bool:
    if not isinstance(metric, dict):
        return False
    train_samples = metric.get("train_samples")
    train_transitions = metric.get("train_transitions")
    exam_samples = metric.get("exam_samples")
    exam_transitions = metric.get("exam_transitions")
    predicted_samples = metric.get("predicted_samples")
    action_acc = metric.get("action_accuracy")
    pred_action_acc = metric.get("predicted_action_accuracy")
    if not all(type(v) is int and v >= 1 for v in (train_samples, train_transitions, exam_samples, exam_transitions, predicted_samples)):
        return False
    if not (_is_finite_number(action_acc) and _is_finite_number(pred_action_acc)):
        return False
    if kind == "town_move":
        return float(action_acc) >= MOVE_MIN_ACTION_ACC and float(pred_action_acc) >= MOVE_MIN_PRED_ACC
    if kind in ("waypoint_open", "waypoint_select"):
        coord_acc = metric.get("click_coord_accuracy")
        mean_err = metric.get("mean_cursor_error")
        if not (_is_finite_number(coord_acc) and _is_finite_number(mean_err)):
            return False
        return (
            float(action_acc) >= CLICK_MIN_ACTION_ACC
            and float(coord_acc) >= CLICK_MIN_COORD_ACC
            and float(mean_err) <= CLICK_COORD_TOLERANCE
        )
    return False


def _empty_kind_metric(kind: str, *, train_samples: int = 0, train_transitions: int = 0) -> dict[str, Any]:
    base: dict[str, Any] = dict(
        train_samples=train_samples,
        train_transitions=train_transitions,
        exam_samples=0,
        exam_transitions=0,
        predicted_samples=0,
        coverage=0.0,
        action_accuracy=0.0,
        predicted_action_accuracy=0.0,
        approved=False,
    )
    if kind == "town_move":
        base["sequence_accuracy"] = 0.0
        base["click_coord_accuracy"] = None
    else:
        base["click_coord_accuracy"] = 0.0
        base["click_coord_tolerance"] = CLICK_COORD_TOLERANCE
        base["mean_cursor_error"] = None
        base["max_cursor_error"] = None
    return base


def _summarize_eval_records(
    kind: str,
    records: list[dict[str, Any]],
    *,
    train_samples: int,
    train_transitions: int,
    exam_transitions: int,
) -> dict[str, Any]:
    if not records:
        return _empty_kind_metric(kind, train_samples=train_samples, train_transitions=train_transitions)
    n = len(records)
    pred_recs = [r for r in records if r["predicted"]]
    n_pred = len(pred_recs)
    action_hits = sum(1 for r in records if r["action_correct"])
    coverage = round(n_pred / n, 4)
    action_acc = round(action_hits / n, 4)
    pred_action_acc = round(action_hits / n_pred, 4) if n_pred else 0.0

    metric: dict[str, Any] = dict(
        train_samples=train_samples,
        train_transitions=train_transitions,
        exam_samples=n,
        exam_transitions=exam_transitions,
        predicted_samples=n_pred,
        coverage=coverage,
        action_accuracy=action_acc,
        predicted_action_accuracy=pred_action_acc,
    )
    if kind == "town_move":
        seq_hits = sum(1 for r in records if r["seq_action_correct"])
        metric["sequence_accuracy"] = round(seq_hits / n, 4)
        metric["click_coord_accuracy"] = None
    else:
        coord_hits = sum(1 for r in records if r["coord_correct"])
        errs = [r["cursor_error"] for r in pred_recs if r["cursor_error"] is not None]
        metric["click_coord_accuracy"] = round(coord_hits / n, 4)
        metric["click_coord_tolerance"] = CLICK_COORD_TOLERANCE
        metric["mean_cursor_error"] = round(sum(errs) / len(errs), 4) if errs else None
        metric["max_cursor_error"] = round(max(errs), 4) if errs else None

    metric["approved"] = _metrics_meet_approval(kind, metric)
    return metric


def _evaluate_on_exam(
    buckets: dict[str, dict[str, Any]],
    route_train_transitions: dict[tuple[str, str], int],
    exam_sessions: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], list[str], list[dict[str, str]]]:
    records_by_kind: dict[str, list[dict[str, Any]]] = {k: [] for k in ALLOWED_INFER_KINDS}
    records_by_route_kind: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: {k: [] for k in ALLOWED_INFER_KINDS}
    )
    exam_transitions_by_route: Counter[tuple[str, str]] = Counter()
    exam_transitions_by_route_kind: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    exam_transitions_by_kind: Counter[str] = Counter()

    for sess in exam_sessions:
        for tr in sess["transitions"]:
            pair = (tr["source_zone"], tr["target_zone"])
            zone, target = pair
            exam_transitions_by_route[pair] += 1

            move_bucket = buckets.get(_bucket_key("town_move", zone, target))
            if tr["move_rows"]:
                exam_transitions_by_kind["town_move"] += 1
                exam_transitions_by_route_kind[pair]["town_move"] += 1
                prev_pred_act = "__start__"
                for mrow in tr["move_rows"]:
                    pred = _predict_from_bucket(move_bucket, mrow["feature"]) if move_bucket else None
                    seq_pred = (
                        _predict_from_bucket(move_bucket, mrow["feature"], prev_action=prev_pred_act)
                        if move_bucket
                        else None
                    )
                    act_ok = bool(pred is not None and pred["actions"] == mrow["actions"])
                    seq_ok = bool(seq_pred is not None and seq_pred["actions"] == mrow["actions"])
                    if seq_pred is not None:
                        prev_pred_act = "+".join(seq_pred["actions"])
                    rec = dict(predicted=pred is not None, action_correct=act_ok, seq_action_correct=seq_ok)
                    records_by_kind["town_move"].append(rec)
                    records_by_route_kind[pair]["town_move"].append(rec)

            for kind, row in (("waypoint_open", tr["open_row"]), ("waypoint_select", tr["select_row"])):
                exam_transitions_by_kind[kind] += 1
                exam_transitions_by_route_kind[pair][kind] += 1
                b = buckets.get(_bucket_key(kind, zone, target))
                pred = _predict_from_bucket(b, row["feature"]) if b else None
                if pred is not None and isinstance(pred.get("cursor"), list) and len(pred["cursor"]) == 2:
                    err = math.hypot(
                        float(pred["cursor"][0]) - float(row["cursor"][0]),
                        float(pred["cursor"][1]) - float(row["cursor"][1]),
                    )
                    act_ok = pred["actions"] == ["mouse_left"]
                    coord_ok = bool(act_ok and err <= CLICK_COORD_TOLERANCE)
                    rec = dict(predicted=True, action_correct=act_ok, coord_correct=coord_ok, cursor_error=err)
                else:
                    rec = dict(predicted=False, action_correct=False, coord_correct=False, cursor_error=None)
                records_by_kind[kind].append(rec)
                records_by_route_kind[pair][kind].append(rec)

    all_pairs = sorted(set(route_train_transitions.keys()) | set(exam_transitions_by_route.keys()))
    metrics_by_route: dict[str, dict[str, Any]] = {}
    approved_routes: list[dict[str, str]] = []
    approved_kinds_set: set[str] = set()

    for pair in all_pairs:
        zone, target = pair
        rkey = _route_key(zone, target)
        by_kind: dict[str, dict[str, Any]] = {}
        for kind in ALLOWED_INFER_KINDS:
            b = buckets.get(_bucket_key(kind, zone, target))
            t_samples = len(b["prototypes"]) if b else 0
            t_trans = int(b["train_transitions"]) if b else 0
            e_trans = int(exam_transitions_by_route_kind[pair][kind])
            m = _summarize_eval_records(
                kind,
                records_by_route_kind[pair][kind],
                train_samples=t_samples,
                train_transitions=t_trans,
                exam_transitions=e_trans,
            )
            by_kind[kind] = m
            if m["approved"]:
                approved_routes.append(dict(kind=kind, zone=zone, target=target))
                approved_kinds_set.add(kind)
        metrics_by_route[rkey] = dict(
            zone=zone,
            target=target,
            train_transitions=int(route_train_transitions.get(pair, 0)),
            exam_transitions=int(exam_transitions_by_route.get(pair, 0)),
            by_kind=by_kind,
        )

    metrics_by_kind: dict[str, dict[str, Any]] = {}
    for kind in ALLOWED_INFER_KINDS:
        t_samples = sum(len(b["prototypes"]) for b in buckets.values() if b["kind"] == kind)
        t_trans = sum(int(b["train_transitions"]) for b in buckets.values() if b["kind"] == kind)
        e_trans = int(exam_transitions_by_kind[kind])
        m = _summarize_eval_records(
            kind,
            records_by_kind[kind],
            train_samples=t_samples,
            train_transitions=t_trans,
            exam_transitions=e_trans,
        )
        m["approved"] = bool(m["approved"] and kind in approved_kinds_set)
        metrics_by_kind[kind] = m

    final_approved_routes = [
        r for r in approved_routes if metrics_by_kind[r["kind"]]["approved"]
    ]
    approved_kinds = [k for k in ALLOWED_INFER_KINDS if metrics_by_kind[k]["approved"]]
    return metrics_by_kind, metrics_by_route, approved_kinds, final_approved_routes


def _route_kind_metrics_digest(kind_metric: dict[str, Any], route_metric: dict[str, Any]) -> str:
    payload = dict(kind_metric=kind_metric, route_metric=route_metric)
    return _sha256_bytes(_encode_compact_json(payload))


def _write_waiting_artifacts(
    out_path: Path,
    *,
    reason: str,
    device: str,
    exam_id: str | None,
    train_sessions: list[dict[str, Any]],
    exam_sessions: list[dict[str, Any]],
    exclusions: dict[str, Any],
    metrics_by_kind: dict[str, dict[str, Any]] | None = None,
    metrics_by_route: dict[str, dict[str, Any]] | None = None,
    started: float,
) -> dict[str, Any]:
    inf_payload = dict(
        version=SCHEMA_VERSION,
        status="waiting",
        reason=reason,
        exam_id=exam_id,
        allow_actions=False,
        torch_used=False,
        pickle_used=False,
        feature_spec=dict(
            frame_height=FRAME_HEIGHT,
            frame_width=FRAME_WIDTH,
            mask_top=MASK_TOP,
            mask_right=MASK_RIGHT,
            grid_h=GRID_H,
            grid_w=GRID_W,
            feature_dim=FEATURE_DIM,
        ),
        approved_kinds=[],
        approved_routes=[],
        buckets={},
    )
    inf_bytes = _encode_json(inf_payload)
    inf_path = _safe_child(out_path, "inference.json")
    _write_bytes_atomic(inf_path, inf_bytes)
    model_sha256 = _sha256_bytes(inf_bytes)

    mk = metrics_by_kind if metrics_by_kind is not None else {k: _empty_kind_metric(k) for k in ALLOWED_INFER_KINDS}
    mr = metrics_by_route if metrics_by_route is not None else {}
    exam_frames = sum(int(mk[k].get("exam_samples", 0)) for k in ALLOWED_INFER_KINDS if isinstance(mk.get(k), dict))

    summary = dict(
        version=SCHEMA_VERSION,
        status="waiting",
        reason=reason,
        allow_actions=False,
        passed=False,
        device_requested=str(device),
        device_used="cpu",
        torch_used=False,
        pickle_used=False,
        duration_seconds=round(time.time() - started, 3),
        train_sessions=len(train_sessions),
        exam_sessions=len(exam_sessions),
        train_transitions=sum(len(s["transitions"]) for s in train_sessions),
        exam_transitions=sum(len(s["transitions"]) for s in exam_sessions),
        exam_frames=exam_frames,
        model_path="inference.json",
        model_sha256=model_sha256,
        exam_id=exam_id,
        approved_kinds=[],
        approved_routes=[],
        metrics_by_kind=mk,
        metrics_by_route=mr,
        heldout=dict(independent=True, disjoint=True, passed=False, samples=exam_frames),
        leakage_check=dict(train_exam_overlap=0, used_fixed_heldouts_for_training=False),
        exclusions=exclusions,
        splits=dict(
            disjoint_by_complete_sessions=True,
            disjoint_frame_hashes_verified=True,
            train_sessions=[s["session_id"] for s in train_sessions],
            exam_sessions=[s["session_id"] for s in exam_sessions],
        ),
    )
    eval_path = _safe_child(out_path, "evaluation.json")
    _write_bytes_atomic(eval_path, _encode_json(summary))
    return summary


def run(root: Path, out: Path, device: str = "cpu") -> dict[str, Any]:
    started = time.time()
    rec_root, exclusion_root = _resolve_rec_and_exclusion_roots(Path(root))
    out_path = Path(out).resolve(strict=False)
    root_resolved = Path(root).resolve(strict=True)
    if out_path == root_resolved or out_path.is_relative_to(root_resolved):
        raise ValueError("Output directory must be outside training root")
    out_path.mkdir(parents=True, exist_ok=True)
    out_path = _safe_existing_dir(out_path)

    exam_dir = _safe_child(out_path, "town_exam")

    frozen_index: dict[str, Any] | None = None
    frozen_sessions: list[dict[str, Any]] = []
    exam_session_ids: set[str] = set()
    exam_raw_hashes: set[str] = set()
    exam_pixel_hashes: set[str] = set()

    if exam_dir.exists():
        frozen_index, frozen_sessions = _load_frozen_town_exam(exam_dir)
        exam_session_ids = {s["session_id"] for s in frozen_sessions}
        exam_raw_hashes = set().union(*(s["raw_hashes"] for s in frozen_sessions))
        exam_pixel_hashes = set().union(*(s["pixel_hashes"] for s in frozen_sessions))

    exclusions = dict(
        old_exam_known_hashes=0,
        old_exam_known_sessions=0,
        excluded_old_exam_sessions=0,
        excluded_old_exam_frames=0,
        removed_duplicate_sessions=0,
        removed_duplicate_frames=0,
        sessions_without_proven_transitions=0,
        rejected_rows=0,
        unverified_transitions=0,
    )

    if not rec_root.is_dir():
        return _write_waiting_artifacts(
            out_path,
            reason="missing_town_recordings_dir",
            device=device,
            exam_id=frozen_index["exam_id"] if frozen_index else None,
            train_sessions=[],
            exam_sessions=frozen_sessions,
            exclusions=exclusions,
            started=started,
        )

    old_exam_hashes, old_exam_sessions = _existing_old_exam_exclusions(exclusion_root)
    exclusions["old_exam_known_hashes"] = len(old_exam_hashes)
    exclusions["old_exam_known_sessions"] = len(old_exam_sessions)
    if exam_raw_hashes & old_exam_hashes:
        raise ValueError("Frozen town exam overlaps old fixed exam hashes")

    candidates: list[dict[str, Any]] = []
    for entry in sorted(rec_root.iterdir(), key=lambda p: p.name):
        if not _HEX32_RE.fullmatch(entry.name):
            continue
        try:
            folder = _safe_child(rec_root, entry.name)
        except ValueError:
            continue
        if not folder.is_dir():
            continue
        sess = _parse_manifest_session(folder, entry.name)
        if sess is None:
            continue
        exclusions["rejected_rows"] += sess["rejected_rows"]
        exclusions["unverified_transitions"] += sess["unverified_transitions"]
        if not sess["transitions"]:
            exclusions["sessions_without_proven_transitions"] += 1
            continue
        if (
            sess["session_id"].casefold() in old_exam_sessions
            or (sess["raw_hashes"] & old_exam_hashes)
        ):
            exclusions["excluded_old_exam_sessions"] += 1
            exclusions["excluded_old_exam_frames"] += len(sess["raw_hashes"])
            continue
        if (
            sess["session_id"] in exam_session_ids
            or (sess["raw_hashes"] & exam_raw_hashes)
            or (sess["pixel_hashes"] & exam_pixel_hashes)
        ):
            continue
        candidates.append(sess)

    candidates.sort(key=lambda s: (s["earliest_utc_ms"], s["session_id"]))
    clean_sessions: list[dict[str, Any]] = []
    seen_raw: set[str] = set(exam_raw_hashes)
    seen_pixel: set[str] = set(exam_pixel_hashes)
    for sess in candidates:
        if (sess["raw_hashes"] & seen_raw) or (sess["pixel_hashes"] & seen_pixel):
            exclusions["removed_duplicate_sessions"] += 1
            exclusions["removed_duplicate_frames"] += len(sess["raw_hashes"])
            continue
        seen_raw.update(sess["raw_hashes"])
        seen_pixel.update(sess["pixel_hashes"])
        clean_sessions.append(sess)

    if frozen_index is None:
        if len(clean_sessions) < 2:
            return _write_waiting_artifacts(
                out_path,
                reason="insufficient_proven_sessions",
                device=device,
                exam_id=None,
                train_sessions=clean_sessions,
                exam_sessions=[],
                exclusions=exclusions,
                started=started,
            )
        train_sessions, selected_exam = _split_sessions_for_exam(clean_sessions)
        frozen_index = _freeze_town_exam(exam_dir, selected_exam)
        frozen_index, frozen_sessions = _load_frozen_town_exam(exam_dir)
        exam_session_ids = {s["session_id"] for s in frozen_sessions}
        exam_raw_hashes = set().union(*(s["raw_hashes"] for s in frozen_sessions))
        exam_pixel_hashes = set().union(*(s["pixel_hashes"] for s in frozen_sessions))
    else:
        train_sessions = clean_sessions
        if not train_sessions:
            return _write_waiting_artifacts(
                out_path,
                reason="insufficient_train_sessions",
                device=device,
                exam_id=frozen_index["exam_id"],
                train_sessions=[],
                exam_sessions=frozen_sessions,
                exclusions=exclusions,
                started=started,
            )

    train_ids = {s["session_id"] for s in train_sessions}
    train_raw_hashes = set().union(*(s["raw_hashes"] for s in train_sessions)) if train_sessions else set()
    train_pixel_hashes = set().union(*(s["pixel_hashes"] for s in train_sessions)) if train_sessions else set()
    if (
        (train_ids & exam_session_ids)
        or (train_raw_hashes & exam_raw_hashes)
        or (train_pixel_hashes & exam_pixel_hashes)
        or ((train_raw_hashes | exam_raw_hashes) & old_exam_hashes)
    ):
        raise ValueError("Data leakage detected between train, frozen exam, or old fixed exams")

    buckets, route_train_transitions = _build_training_buckets(train_sessions)
    metrics_by_kind, metrics_by_route, approved_kinds, approved_routes = _evaluate_on_exam(
        buckets,
        route_train_transitions,
        frozen_sessions,
    )

    if not approved_routes or not approved_kinds:
        return _write_waiting_artifacts(
            out_path,
            reason="no_approved_route_or_kind",
            device=device,
            exam_id=frozen_index["exam_id"],
            train_sessions=train_sessions,
            exam_sessions=frozen_sessions,
            exclusions=exclusions,
            metrics_by_kind=metrics_by_kind,
            metrics_by_route=metrics_by_route,
            started=started,
        )

    approved_key_set = {
        _bucket_key(item["kind"], item["zone"], item["target"]) for item in approved_routes
    }
    exported_buckets: dict[str, dict[str, Any]] = {}
    for bkey, bval in sorted(buckets.items()):
        if bkey not in approved_key_set:
            continue
        kind = bval["kind"]
        zone = bval["zone"]
        target = bval["target"]
        rkey = _route_key(zone, target)
        km = metrics_by_kind[kind]
        rm = metrics_by_route[rkey]["by_kind"][kind]
        exported = dict(bval)
        exported["approved"] = True
        exported["metrics_sha256"] = _route_kind_metrics_digest(km, rm)
        exported_buckets[bkey] = exported

    inf_payload = dict(
        version=SCHEMA_VERSION,
        status="ready",
        reason=None,
        exam_id=frozen_index["exam_id"],
        allow_actions=True,
        torch_used=False,
        pickle_used=False,
        feature_spec=dict(
            frame_height=FRAME_HEIGHT,
            frame_width=FRAME_WIDTH,
            mask_top=MASK_TOP,
            mask_right=MASK_RIGHT,
            grid_h=GRID_H,
            grid_w=GRID_W,
            feature_dim=FEATURE_DIM,
        ),
        approved_kinds=approved_kinds,
        approved_routes=approved_routes,
        buckets=exported_buckets,
    )
    inf_bytes = _encode_json(inf_payload)
    inf_path = _safe_child(out_path, "inference.json")
    _write_bytes_atomic(inf_path, inf_bytes)
    model_sha256 = _sha256_bytes(inf_bytes)

    exam_frames = sum(int(metrics_by_kind[k].get("exam_samples", 0)) for k in ALLOWED_INFER_KINDS)
    summary = dict(
        version=SCHEMA_VERSION,
        status="ready",
        reason=None,
        allow_actions=True,
        passed=True,
        device_requested=str(device),
        device_used="cpu",
        torch_used=False,
        pickle_used=False,
        duration_seconds=round(time.time() - started, 3),
        train_sessions=len(train_sessions),
        exam_sessions=len(frozen_sessions),
        train_transitions=sum(len(s["transitions"]) for s in train_sessions),
        exam_transitions=sum(len(s["transitions"]) for s in frozen_sessions),
        exam_frames=exam_frames,
        model_path="inference.json",
        model_sha256=model_sha256,
        exam_id=frozen_index["exam_id"],
        approved_kinds=approved_kinds,
        approved_routes=approved_routes,
        metrics_by_kind=metrics_by_kind,
        metrics_by_route=metrics_by_route,
        heldout=dict(independent=True, disjoint=True, passed=True, samples=exam_frames),
        leakage_check=dict(train_exam_overlap=0, used_fixed_heldouts_for_training=False),
        exclusions=exclusions,
        splits=dict(
            disjoint_by_complete_sessions=True,
            disjoint_frame_hashes_verified=True,
            train_sessions=[s["session_id"] for s in train_sessions],
            exam_sessions=[s["session_id"] for s in frozen_sessions],
        ),
    )
    eval_path = _safe_child(out_path, "evaluation.json")
    _write_bytes_atomic(eval_path, _encode_json(summary))
    return summary


def infer(
    artifact_dir: Path,
    frame_bgr: np.ndarray,
    current_zone: str,
    target_zone: str,
    *,
    kind: str,
) -> dict[str, Any] | None:
    if (
        kind not in ALLOWED_INFER_KINDS
        or not _is_exact_zone_name(current_zone)
        or not _is_exact_zone_name(target_zone)
        or current_zone == target_zone
    ):
        return None

    masked = _validate_bgr_frame(frame_bgr)
    if masked is None:
        return None

    try:
        base = _safe_existing_dir(Path(artifact_dir))
        eval_path = _safe_child(base, "evaluation.json")
        inf_path = _safe_child(base, "inference.json")
        eval_bytes = _read_safe_file_bytes(eval_path, max_bytes=MAX_ARTIFACT_BYTES)
        inf_bytes = _read_safe_file_bytes(inf_path, max_bytes=MAX_ARTIFACT_BYTES)
        eval_doc = _loads_strict(eval_bytes)
        inf_doc = _loads_strict(inf_bytes)
    except (OSError, ValueError, TypeError, UnicodeError):
        return None

    if not isinstance(eval_doc, dict) or not isinstance(inf_doc, dict):
        return None
    if (
        eval_doc.get("version") != SCHEMA_VERSION
        or inf_doc.get("version") != SCHEMA_VERSION
        or eval_doc.get("status") != "ready"
        or inf_doc.get("status") != "ready"
        or eval_doc.get("allow_actions") is not True
        or inf_doc.get("allow_actions") is not True
    ):
        return None

    expected_sha = eval_doc.get("model_sha256")
    if not isinstance(expected_sha, str) or not _SHA256_RE.fullmatch(expected_sha):
        return None
    actual_sha = _sha256_bytes(inf_bytes)
    if not hmac.compare_digest(actual_sha, expected_sha):
        return None

    exam_id = eval_doc.get("exam_id")
    if (
        not isinstance(exam_id, str)
        or not _SHA256_RE.fullmatch(exam_id)
        or inf_doc.get("exam_id") != exam_id
    ):
        return None

    if not all(
        type(eval_doc.get(field)) is int and eval_doc[field] >= 1
        for field in ("train_sessions", "exam_sessions", "train_transitions", "exam_transitions")
    ):
        return None

    metrics_by_kind = eval_doc.get("metrics_by_kind")
    metrics_by_route = eval_doc.get("metrics_by_route")
    if not isinstance(metrics_by_kind, dict) or not isinstance(metrics_by_route, dict):
        return None

    kind_metric = metrics_by_kind.get(kind)
    if not isinstance(kind_metric, dict) or kind_metric.get("approved") is not True:
        return None
    if not _metrics_meet_approval(kind, kind_metric):
        return None

    rkey = _route_key(current_zone, target_zone)
    route_entry = metrics_by_route.get(rkey)
    if (
        not isinstance(route_entry, dict)
        or route_entry.get("zone") != current_zone
        or route_entry.get("target") != target_zone
    ):
        return None
    route_by_kind = route_entry.get("by_kind")
    if not isinstance(route_by_kind, dict):
        return None
    route_metric = route_by_kind.get(kind)
    if not isinstance(route_metric, dict) or route_metric.get("approved") is not True:
        return None
    if not _metrics_meet_approval(kind, route_metric):
        return None

    buckets = inf_doc.get("buckets")
    if not isinstance(buckets, dict):
        return None
    bkey = _bucket_key(kind, current_zone, target_zone)
    bucket = buckets.get(bkey)
    if (
        not isinstance(bucket, dict)
        or bucket.get("approved") is not True
        or bucket.get("kind") != kind
        or bucket.get("zone") != current_zone
        or bucket.get("target") != target_zone
    ):
        return None

    expected_msha = _route_kind_metrics_digest(kind_metric, route_metric)
    bucket_msha = bucket.get("metrics_sha256")
    if not isinstance(bucket_msha, str) or not hmac.compare_digest(bucket_msha, expected_msha):
        return None

    query_feat = _extract_feature_from_masked(masked)
    pred = _predict_from_bucket(bucket, query_feat)
    if pred is None:
        return None

    if pred["kind"] == "town_move":
        canon = _canonical_wasd(pred.get("actions"))
        if canon is None or pred.get("cursor") is not None:
            return None
        pred["actions"] = canon
    else:
        cursor = _parse_cursor(pred.get("cursor"))
        if pred.get("actions") != ["mouse_left"] or cursor is None:
            return None
        pred["cursor"] = [float(cursor[0]), float(cursor[1])]

    conf = pred.get("confidence")
    if not _is_finite_number(conf) or not (0.0 <= float(conf) <= 1.0):
        return None
    pred["confidence"] = float(conf)
    return pred


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Local goal-conditioned visual town navigation retrieval classifier and frozen exam."
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    summary = run(args.root, args.out, args.device)
    print(json.dumps(summary, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
