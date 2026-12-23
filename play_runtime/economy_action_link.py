from __future__ import annotations

from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path, PureWindowsPath
import re
import stat
from tempfile import NamedTemporaryFile
import threading

import cv2
import numpy as np


SCHEMA_VERSION = 1
ACTION_REFS_FILENAME = "economy_action_refs.jsonl"
MAX_ACTION_REFS = 4096
MAX_ACTION_REFS_BYTES = 4 * 1024 * 1024
MAX_MANIFEST_BYTES = 32 * 1024 * 1024
MAX_FRAME_BYTES = 10 * 1024 * 1024
MAX_ACTION_REF_AGE_SEC = 86400.0
HOLD_WINDOW_SEC = 0.5
TIME_TOLERANCE_SEC = 0.005

ALLOWED_DATASETS = frozenset({"ui_recordings", "sessions"})
ALLOWED_ACTION_KINDS = frozenset({"loot_click", "panel_click"})
ALLOWED_CONTEXT_TOKENS = frozenset({"loot_click", "panel_click", "inventory", "stash", "vendor"})
CLICK_BUTTONS = frozenset({"mouse_left", "mouse_right"})
ALLOWED_CONFIRMATION_SOURCES = frozenset({"direct_user_confirmation", "user_manual_confirmation"})
ALLOWED_RECEIPT_SOURCES = frozenset({"direct_user_receipt", "user_confirmed_receipt"})
ALLOWED_DIRECTIONS = frozenset({"gain", "spend"})
ALLOWED_GAIN_SOURCE_KINDS = frozenset({
    "monster_drop",
    "quest_or_chest_drop",
    "finalized_sale",
    "one_way_conversion",
})
ALLOWED_SPEND_SOURCE_KINDS = frozenset({
    "trade_purchase",
    "crafting",
    "currency_exchange",
    "npc_purchase",
    "map_device",
    "other_verified_spend",
})
FORBIDDEN_SOURCE_KINDS = frozenset({
    "withdrawal",
    "redeposit",
    "deposit",
    "internal_transfer",
    "tab_transfer",
    "stash_move",
    "character_shift",
    "cross_char_transfer",
    "cross_character_transfer",
    "purchased_resale",
    "resale",
    "repurchase",
    "exchange_loop",
    "round_trip",
    "recirculation",
    "preexisting",
    "preexisting_sale",
    "gift",
    "loan",
    "unobserved",
    "estimated_price",
    "initial_baseline",
})
FORBIDDEN_TRUE_FLAGS = frozenset({
    "auto_confirmed",
    "auto_scored",
    "from_ocr_only",
    "estimated",
    "partial_only",
    "generate_fake_audit",
    "is_withdrawal",
    "is_redeposit",
    "is_internal_transfer",
    "internal_move",
    "is_cross_character",
    "cross_character",
    "is_exchange_loop",
    "exchange_loop",
    "reversible",
    "is_resale",
    "is_recirculation",
    "is_preexisting",
    "from_own_stash",
    "from_other_character",
    "to_other_character",
    "returned_to_stash",
    "stale",
    "initial_number_only",
})
DISQUALIFYING_OBS_INSUFFICIENCIES = frozenset({
    "uncorroborated_single_read",
    "guild_stash_excluded",
    "stash_title_unverified",
    "navigation_only",
    "no_currency_count_observed",
    "non_exalted_currency",
    "estimated_price_excluded",
    "ground_label_only",
    "gold_receipt_not_exalted",
    "gear_changed_or_unverified",
})
DISQUALIFYING_ACTION_OBS_INSUFFICIENCIES = frozenset({
    "guild_stash_excluded",
    "stash_title_unverified",
    "navigation_only",
    "gold_receipt_not_exalted",
    "gear_changed_or_unverified",
    "non_exalted_currency",
    "estimated_price_excluded",
})
ALLOWED_PANEL_ACTION_EVENTS = frozenset({
    "currency_observation",
    "conversion_observation",
    "stash_deposit_observation",
})
ALLOWED_BALANCE_OBS_EVENTS = frozenset({"currency_observation", "conversion_observation"})
ALLOWED_RECEIPT_OBS_EVENTS = frozenset({
    "stash_observation",
    "currency_observation",
    "conversion_observation",
})

_HEX16_RE = re.compile(r"^[0-9a-f]{16}$")
_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_FOLDER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_FRAME_REL_RE = re.compile(r"^frames/([A-Za-z0-9][A-Za-z0-9._-]{0,63}\.jpg)$")

_WRITE_LOCK = threading.Lock()


def _is_reserved_name(name: str) -> bool:
    checker = getattr(os.path, "isreserved", None)
    if callable(checker):
        return bool(checker(name))
    return bool(PureWindowsPath(name).is_reserved())


def _is_safe_name(name: object) -> bool:
    if not isinstance(name, str) or not name or name in (".", "..") or name.endswith((" ", ".")):
        return False
    if any(ch in name for ch in '/\\:<>"|?*\0'):
        return False
    return not _is_reserved_name(name)


def _is_reparse_or_link(path: Path) -> bool:
    try:
        info = path.lstat()
    except OSError:
        return True
    if stat.S_ISLNK(info.st_mode):
        return True
    if getattr(info, "st_file_attributes", 0) & 0x400:
        return True
    return False


def _safe_dir(path: Path) -> Path | None:
    try:
        candidate = Path(path).absolute()
        if not os.path.lexists(candidate) or _is_reparse_or_link(candidate):
            return None
        info = candidate.lstat()
        if not stat.S_ISDIR(info.st_mode):
            return None
        resolved = candidate.resolve(strict=True)
        if resolved != candidate:
            return None
        return resolved
    except OSError:
        return None


def _safe_child(parent: Path, name: str) -> Path | None:
    if not _is_safe_name(name):
        return None
    target = parent / name
    if not os.path.lexists(target):
        return target
    try:
        if _is_reparse_or_link(target):
            return None
        info = target.lstat()
        if target.resolve(strict=True) != target:
            return None
        if stat.S_ISDIR(info.st_mode):
            return target
        if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
            return target
        return None
    except OSError:
        return None


def _safe_regular_file(parent: Path, name: str, *, max_bytes: int) -> Path | None:
    path = _safe_child(parent, name)
    if path is None or not os.path.lexists(path):
        return None
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            return None
        if info.st_size <= 0 or info.st_size > max_bytes:
            return None
        return path
    except OSError:
        return None


def _unique_pairs(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate JSON key")
    return result


def _reject_constant(token: str):
    raise ValueError(f"invalid JSON constant: {token}")


def _loads_strict(raw: bytes | str):
    text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
    return json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)


def _is_hex16(value: object) -> bool:
    return isinstance(value, str) and bool(_HEX16_RE.fullmatch(value))


def _is_hex32(value: object) -> bool:
    return isinstance(value, str) and bool(_HEX32_RE.fullmatch(value))


def _is_hex64(value: object) -> bool:
    return isinstance(value, str) and bool(_HEX64_RE.fullmatch(value))


def _is_finite_nonneg(value: object) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value)) and float(value) >= 0.0


def _is_strict_int(value: object) -> bool:
    return type(value) is int


def _parse_aware_iso(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw or ("T" not in raw and "t" not in raw and " " not in raw):
        return None
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None or dt.utcoffset() is None:
        return None
    return dt


def _clean_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _has_forbidden_flag(container: object) -> bool:
    if not isinstance(container, dict):
        return False
    return any(container.get(flag) is True for flag in FORBIDDEN_TRUE_FLAGS)


def jpeg_bytes_digest(raw: bytes) -> str:
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        raise ValueError("JPEG bytes must be non-empty")
    return hashlib.sha256(raw).hexdigest()


def manifest_row_digest(row: dict) -> str:
    if not isinstance(row, dict):
        raise ValueError("manifest row must be dict")
    encoded = json.dumps(
        row,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def normalize_context(raw: object) -> str | None:
    if isinstance(raw, str):
        tokens = [part.strip() for part in raw.split("+") if part.strip()]
    elif isinstance(raw, (list, tuple, set)):
        if not all(isinstance(item, str) for item in raw):
            return None
        tokens = [item.strip() for item in raw if item.strip()]
    else:
        return None
    if not tokens:
        return None
    unique = sorted(set(tokens))
    if not all(tok in ALLOWED_CONTEXT_TOKENS for tok in unique):
        return None
    return "+".join(unique)


def make_action_observation_id(
    *,
    recording_session_hash: str,
    dataset: str,
    folder: str,
    frame: str,
    action_frame_digest: str,
    manifest_row_digest_hex: str,
    action_kind: str,
    observation_id: str,
) -> str:
    payload = "|".join(
        (
            "poe2-action-ref-v1",
            recording_session_hash,
            dataset,
            folder,
            frame,
            action_frame_digest,
            manifest_row_digest_hex,
            action_kind,
            observation_id,
        )
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def make_action_meta(
    *,
    dataset: str,
    folder: str,
    frame: str,
    jpg_bytes: bytes,
    manifest_row: dict,
    action_kind: str,
    context: object,
    recording_t: float,
) -> dict | None:
    norm_ctx = normalize_context(context)
    if (
        dataset not in ALLOWED_DATASETS
        or action_kind not in ALLOWED_ACTION_KINDS
        or not isinstance(folder, str)
        or not _FOLDER_RE.fullmatch(folder)
        or not _is_safe_name(folder)
        or not isinstance(frame, str)
        or not _FRAME_REL_RE.fullmatch(frame)
        or norm_ctx is None
        or not _is_finite_nonneg(recording_t)
        or not isinstance(jpg_bytes, (bytes, bytearray))
        or len(jpg_bytes) < 4
        or jpg_bytes[:2] != b"\xff\xd8"
        or jpg_bytes[-2:] != b"\xff\xd9"
    ):
        return None
    return {
        "dataset": dataset,
        "folder": folder,
        "frame": frame,
        "action_frame_digest": jpeg_bytes_digest(bytes(jpg_bytes)),
        "manifest_row_digest": manifest_row_digest(manifest_row),
        "action_kind": action_kind,
        "context": norm_ctx,
        "recording_t": round(float(recording_t), 3),
    }


def sanitize_action_ref(raw: object) -> dict | None:
    if not isinstance(raw, dict):
        return None
    if raw.get("version") != SCHEMA_VERSION or not _is_strict_int(raw.get("version")):
        return None
    action_obs_id = raw.get("action_observation_id")
    session_hash = raw.get("recording_session_hash")
    frame_digest = raw.get("action_frame_digest")
    rec_t = raw.get("recording_t")
    captured_at = raw.get("captured_at")
    dataset = raw.get("dataset")
    folder = raw.get("folder")
    frame = raw.get("frame")
    row_digest = raw.get("manifest_row_digest")
    action_kind = raw.get("action_kind")
    context = normalize_context(raw.get("context"))
    obs_id = raw.get("observation_id")

    if not (
        _is_hex32(action_obs_id)
        and _is_hex16(session_hash)
        and _is_hex64(frame_digest)
        and _is_finite_nonneg(rec_t)
        and _parse_aware_iso(captured_at) is not None
        and dataset in ALLOWED_DATASETS
        and isinstance(folder, str)
        and _FOLDER_RE.fullmatch(folder)
        and _is_safe_name(folder)
        and isinstance(frame, str)
        and _FRAME_REL_RE.fullmatch(frame)
        and _is_hex64(row_digest)
        and action_kind in ALLOWED_ACTION_KINDS
        and context is not None
        and _is_hex16(obs_id)
    ):
        return None

    frame_match = _FRAME_REL_RE.fullmatch(frame)
    if frame_match is None or not _is_safe_name(frame_match.group(1)):
        return None

    ctx_tokens = set(context.split("+"))
    if action_kind == "loot_click" and context != "loot_click":
        return None
    if action_kind == "panel_click" and not ({"stash", "vendor"} & ctx_tokens):
        return None

    return {
        "version": SCHEMA_VERSION,
        "action_observation_id": action_obs_id,
        "recording_session_hash": session_hash,
        "action_frame_digest": frame_digest,
        "recording_t": round(float(rec_t), 3),
        "captured_at": captured_at.strip(),
        "dataset": dataset,
        "folder": folder,
        "frame": frame,
        "manifest_row_digest": row_digest,
        "action_kind": action_kind,
        "context": context,
        "observation_id": obs_id,
    }


def build_action_ref(
    *,
    recording_session_hash: str,
    action_frame_digest: str,
    recording_t: float,
    captured_at: str,
    dataset: str,
    folder: str,
    frame: str,
    manifest_row_digest: str,
    action_kind: str,
    context: object,
    observation_id: str,
    action_observation_id: str | None = None,
) -> dict:
    norm_ctx = normalize_context(context)
    action_id = action_observation_id or make_action_observation_id(
        recording_session_hash=recording_session_hash,
        dataset=dataset,
        folder=folder,
        frame=frame,
        action_frame_digest=action_frame_digest,
        manifest_row_digest_hex=manifest_row_digest,
        action_kind=action_kind,
        observation_id=observation_id,
    )
    sanitized = sanitize_action_ref(
        {
            "version": SCHEMA_VERSION,
            "action_observation_id": action_id,
            "recording_session_hash": recording_session_hash,
            "action_frame_digest": action_frame_digest,
            "recording_t": recording_t,
            "captured_at": captured_at,
            "dataset": dataset,
            "folder": folder,
            "frame": frame,
            "manifest_row_digest": manifest_row_digest,
            "action_kind": action_kind,
            "context": norm_ctx,
            "observation_id": observation_id,
        }
    )
    if sanitized is None:
        raise ValueError("Invalid economy action reference")
    return sanitized


def _canonical_json(row: dict) -> str:
    return json.dumps(row, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _ref_unique_keys(ref: dict) -> tuple[tuple[str, str], ...]:
    return (
        ("action_id", ref["action_observation_id"]),
        ("frame_digest", ref["action_frame_digest"]),
        ("frame_loc", f"{ref['dataset']}:{ref['folder'].casefold()}:{ref['frame'].casefold()}"),
        ("obs_id", ref["observation_id"]),
    )


def append_action_ref(root: Path, ref: dict, *, max_rows: int = MAX_ACTION_REFS) -> dict | None:
    clean = sanitize_action_ref(ref)
    if clean is None or max_rows < 1:
        return None
    root_path = Path(root).absolute()
    try:
        root_path.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    safe_root = _safe_dir(root_path)
    if safe_root is None:
        return None
    target = _safe_child(safe_root, ACTION_REFS_FILENAME)
    if target is None:
        return None

    clean_canon = _canonical_json(clean)
    clean_keys = set(_ref_unique_keys(clean))

    with _WRITE_LOCK:
        existing: list[dict] = []
        if os.path.lexists(target):
            reg = _safe_regular_file(safe_root, ACTION_REFS_FILENAME, max_bytes=MAX_ACTION_REFS_BYTES)
            if reg is None:
                return None
            try:
                raw_lines = reg.read_bytes().splitlines()
            except OSError:
                return None
            for raw_line in raw_lines:
                if not raw_line.strip():
                    continue
                try:
                    parsed = sanitize_action_ref(_loads_strict(raw_line))
                except (ValueError, UnicodeError, RecursionError):
                    return None
                if parsed is None:
                    return None
                parsed_canon = _canonical_json(parsed)
                if parsed_canon == clean_canon:
                    return parsed
                if clean_keys & set(_ref_unique_keys(parsed)):
                    return None
                existing.append(parsed)

        existing.append(clean)
        bounded = existing[-int(max_rows):]
        serialized = [(_canonical_json(item) + "\n").encode("utf-8") for item in bounded]
        while len(serialized) > 1 and sum(len(chunk) for chunk in serialized) > MAX_ACTION_REFS_BYTES:
            serialized.pop(0)
        payload = b"".join(serialized)
        if len(payload) > MAX_ACTION_REFS_BYTES:
            return None

        tmp_name: str | None = None
        try:
            with NamedTemporaryFile(
                mode="wb",
                dir=safe_root,
                prefix=".economy_action_refs.",
                suffix=".tmp",
                delete=False,
            ) as tmp:
                tmp_name = tmp.name
                tmp.write(payload)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_name, target)
            tmp_name = None
        except OSError:
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
            return None
    return clean


def load_action_refs(root: Path) -> tuple[bool, dict[str, dict | None], set[tuple[str, str]]]:
    safe_root = _safe_dir(root)
    if safe_root is None:
        return False, {}, set()
    target = _safe_child(safe_root, ACTION_REFS_FILENAME)
    if target is None:
        return False, {}, set()
    if not os.path.lexists(target):
        return True, {}, set()
    reg = _safe_regular_file(safe_root, ACTION_REFS_FILENAME, max_bytes=MAX_ACTION_REFS_BYTES)
    if reg is None:
        return False, {}, set()
    refs_by_id: dict[str, dict | None] = {}
    seen_canon: dict[tuple[str, str], str] = {}
    conflicted: set[tuple[str, str]] = set()
    try:
        raw_lines = reg.read_bytes().splitlines()
    except OSError:
        return False, {}, set()
    for raw_line in raw_lines:
        if not raw_line.strip():
            continue
        try:
            parsed = _loads_strict(raw_line)
        except (ValueError, UnicodeError, RecursionError):
            return False, {}, set()
        clean = sanitize_action_ref(parsed)
        if clean is None:
            return False, {}, set()
        canon = _canonical_json(clean)
        for kp in _ref_unique_keys(clean):
            prior = seen_canon.get(kp)
            if prior is None:
                seen_canon[kp] = canon
            elif prior != canon:
                conflicted.add(kp)
        aid = clean["action_observation_id"]
        if ("action_id", aid) in conflicted:
            refs_by_id[aid] = None
        else:
            refs_by_id[aid] = clean
    return True, refs_by_id, conflicted


def _collect_json_index_heldout(index_path: Path, dataset: str) -> tuple[bool, set[str], set[tuple[str, str]]]:
    digests: set[str] = set()
    folders: set[tuple[str, str]] = set()
    if not os.path.lexists(index_path):
        return True, digests, folders
    parent = _safe_dir(index_path.parent)
    if parent is None:
        return False, set(), set()
    reg = _safe_regular_file(parent, index_path.name, max_bytes=MAX_MANIFEST_BYTES)
    if reg is None:
        return False, set(), set()
    try:
        data = _loads_strict(reg.read_bytes())
    except (OSError, ValueError, UnicodeError, RecursionError):
        return False, set(), set()
    if not isinstance(data, dict):
        return False, set(), set()
    for list_key in ("exam_recordings", "validation_sessions", "exam_sessions"):
        names = data.get(list_key)
        if names is not None:
            if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
                return False, set(), set()
            for name in names:
                folders.add((dataset, name.casefold()))
    excl_hashes = data.get("excluded_image_hashes")
    if excl_hashes is not None:
        if not isinstance(excl_hashes, list) or not all(isinstance(h, str) for h in excl_hashes):
            return False, set(), set()
        for h in excl_hashes:
            if _is_hex64(h):
                digests.add(h)
    files_map = data.get("files")
    if files_map is not None:
        if not isinstance(files_map, dict):
            return False, set(), set()
        for rel, h in files_map.items():
            if isinstance(rel, str) and rel.lower().endswith(".jpg") and _is_hex64(h):
                digests.add(h)
    return True, digests, folders


def _collect_heldout_exclusions(safe_root: Path) -> tuple[bool, set[str], set[tuple[str, str]]]:
    digests: set[str] = set()
    folders: set[tuple[str, str]] = set()

    v1_dir = safe_root / "vision_exam"
    if os.path.lexists(v1_dir):
        if _safe_dir(v1_dir) is None:
            return False, set(), set()
        try:
            from . import vision_exam

            digests.update(vision_exam.excluded(safe_root))
        except Exception:
            return False, set(), set()
        ok, d1, f1 = _collect_json_index_heldout(v1_dir / "index.json", "sessions")
        if not ok:
            return False, set(), set()
        digests.update(d1)
        folders.update(f1)

    v2_dir = safe_root / "vision_exam_v2"
    if os.path.lexists(v2_dir):
        if _safe_dir(v2_dir) is None:
            return False, set(), set()
        try:
            from . import vision_exam_v2

            digests.update(vision_exam_v2.excluded(safe_root))
        except Exception:
            return False, set(), set()
        sel_file = _safe_regular_file(v2_dir, "selection.json", max_bytes=MAX_MANIFEST_BYTES)
        if sel_file is not None:
            try:
                sel = _loads_strict(sel_file.read_bytes())
                for part in sel.get("state", {}).get("parts", ()):
                    if isinstance(part, dict):
                        for key in ("name", "source_session", "session"):
                            val = part.get(key)
                            if isinstance(val, str) and val.strip():
                                folders.add(("sessions", val.strip().casefold()))
            except Exception:
                return False, set(), set()

    ui_exam_candidates = [
        safe_root / "frozen_exam" / "index.json",
        safe_root / "vision_ui" / "frozen_exam" / "index.json",
        safe_root / "ui_exam" / "frozen_exam" / "index.json",
    ]
    sibling_ui = safe_root.parent / "vision-ui" / "frozen_exam" / "index.json"
    if os.path.lexists(sibling_ui):
        ui_exam_candidates.append(sibling_ui)
    for idx_path in ui_exam_candidates:
        ok, du, fu = _collect_json_index_heldout(idx_path, "ui_recordings")
        if not ok:
            return False, set(), set()
        digests.update(du)
        folders.update(fu)

    nav_exam_candidates = [
        safe_root / "nav_exam" / "index.json",
        safe_root / "vision_nav" / "nav_exam" / "index.json",
    ]
    sibling_nav = safe_root.parent / "vision-nav" / "nav_exam" / "index.json"
    if os.path.lexists(sibling_nav):
        nav_exam_candidates.append(sibling_nav)
    for idx_path in nav_exam_candidates:
        ok, dn, fn = _collect_json_index_heldout(idx_path, "sessions")
        if not ok:
            return False, set(), set()
        digests.update(dn)
        folders.update(fn)

    return True, digests, folders


def _verify_jpeg_file(frame_path: Path, expected_digest: str) -> str | None:
    try:
        raw = frame_path.read_bytes()
    except OSError:
        return None
    if len(raw) < 4 or raw[:2] != b"\xff\xd8" or raw[-2:] != b"\xff\xd9":
        return None
    actual = hashlib.sha256(raw).hexdigest()
    if actual != expected_digest:
        return None
    try:
        decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        return None
    if decoded is None or decoded.ndim != 3 or decoded.shape[0] <= 0 or decoded.shape[1] <= 0 or decoded.shape[2] != 3:
        return None
    return actual


def _verify_manifest_row(folder_dir: Path, ref: dict) -> bool:
    manifest_path = _safe_regular_file(folder_dir, "manifest.jsonl", max_bytes=MAX_MANIFEST_BYTES)
    if manifest_path is None:
        return False
    try:
        raw_lines = manifest_path.read_bytes().splitlines()
    except OSError:
        return False
    parsed_rows: list[tuple[bytes, dict]] = []
    for raw_line in raw_lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            row = _loads_strict(stripped)
        except (ValueError, UnicodeError, RecursionError):
            return False
        if not isinstance(row, dict):
            return False
        parsed_rows.append((stripped, row))

    matches = [
        (idx, raw_line, row)
        for idx, (raw_line, row) in enumerate(parsed_rows)
        if row.get("frame") == ref["frame"]
    ]
    if len(matches) != 1:
        return False
    idx, raw_line, row = matches[0]
    prev_row = parsed_rows[idx - 1][1] if idx > 0 else None

    expected_row_digest = ref["manifest_row_digest"]
    canonical_digest = manifest_row_digest(row)
    raw_line_digest = hashlib.sha256(raw_line).hexdigest()
    if expected_row_digest not in (canonical_digest, raw_line_digest):
        return False

    t_val = row.get("t")
    if not _is_finite_nonneg(t_val) or abs(float(t_val) - ref["recording_t"]) > TIME_TOLERANCE_SEC:
        return False

    prev_contiguous = False
    if prev_row is not None and _is_finite_nonneg(prev_row.get("t")):
        gap = float(t_val) - float(prev_row["t"])
        prev_contiguous = 0.0 <= gap <= HOLD_WINDOW_SEC

    if ref["dataset"] == "ui_recordings":
        if normalize_context(row.get("context")) != ref["context"]:
            return False
        buttons = row.get("buttons")
        if not isinstance(buttons, list) or not all(isinstance(b, str) for b in buttons):
            return False
        if ref["action_kind"] == "loot_click":
            if ref["context"] != "loot_click" or "mouse_left" not in buttons:
                return False
            box = row.get("label_xywh")
            if (
                not isinstance(box, list)
                or len(box) != 4
                or not all(type(v) in (int, float) and math.isfinite(float(v)) for v in box)
                or float(box[2]) <= 0
                or float(box[3]) <= 0
            ):
                return False
            if prev_contiguous:
                prev_buttons = prev_row.get("buttons")
                if isinstance(prev_buttons, list) and "mouse_left" in prev_buttons:
                    return False
            return True

        click_now = {b for b in buttons if b in CLICK_BUTTONS}
        if not click_now:
            return False
        if prev_contiguous:
            prev_buttons = prev_row.get("buttons")
            prev_set = {b for b in prev_buttons if isinstance(b, str)} if isinstance(prev_buttons, list) else set()
            if not (click_now - prev_set):
                return False
        return True

    if "reward" in row:
        return False
    actions = row.get("actions")
    if not isinstance(actions, list) or not actions or not all(isinstance(a, str) for a in actions):
        return False
    if any(a.startswith("move_") or a == "dodge" or a.startswith("skill_") for a in actions):
        return False
    allowed_btns = frozenset({"mouse_left"}) if ref["action_kind"] == "loot_click" else CLICK_BUTTONS
    click_now = {a for a in actions if a in allowed_btns}
    if not click_now:
        return False
    if prev_contiguous:
        prev_actions = prev_row.get("actions")
        prev_set = {a for a in prev_actions if isinstance(a, str)} if isinstance(prev_actions, list) else set()
        if not (click_now - prev_set):
            return False
    return True


def _is_valid_balance_obs(obs: object) -> bool:
    if not isinstance(obs, dict):
        return False
    if obs.get("schema_version") != SCHEMA_VERSION:
        return False
    if obs.get("source") != "manual_recording_readonly":
        return False
    if obs.get("event_type") != "unverified_observation":
        return False
    if obs.get("event") not in ALLOWED_BALANCE_OBS_EVENTS:
        return False
    if obs.get("stash_kind") != "personal_stash" or obs.get("tab_kind") != "currency":
        return False
    if not (_is_hex16(obs.get("observation_id")) and _is_hex16(obs.get("session_hash")) and _is_hex16(obs.get("tab_hash"))):
        return False
    if obs.get("currency") != "exalted":
        return False
    if not (_is_strict_int(obs.get("exalted_count")) and obs["exalted_count"] >= 0):
        return False
    if obs.get("corroborated") is not True or obs.get("observation_corroborated") is not True:
        return False
    if not (_is_strict_int(obs.get("corroboration_frames")) and obs["corroboration_frames"] >= 2):
        return False
    if obs.get("gear_unchanged") is not True:
        return False
    insuff = obs.get("insufficiency")
    if isinstance(insuff, list) and any(code in DISQUALIFYING_OBS_INSUFFICIENCIES for code in insuff):
        return False
    if not (_is_strict_int(obs.get("seq")) and obs["seq"] >= 1 and _is_finite_nonneg(obs.get("recording_t"))):
        return False
    return _parse_aware_iso(obs.get("time")) is not None


def _is_valid_receipt_obs(obs: object) -> bool:
    if not isinstance(obs, dict):
        return False
    if obs.get("schema_version") != SCHEMA_VERSION:
        return False
    if obs.get("source") != "manual_recording_readonly":
        return False
    if obs.get("event_type") != "unverified_observation":
        return False
    if obs.get("event") not in ALLOWED_RECEIPT_OBS_EVENTS:
        return False
    if obs.get("stash_kind") != "personal_stash" or obs.get("tab_kind") != "currency":
        return False
    if not (_is_hex16(obs.get("observation_id")) and _is_hex16(obs.get("session_hash")) and _is_hex16(obs.get("tab_hash"))):
        return False
    if obs.get("gear_unchanged") is not True:
        return False
    insuff = obs.get("insufficiency")
    if isinstance(insuff, list) and any(code in DISQUALIFYING_ACTION_OBS_INSUFFICIENCIES for code in insuff):
        return False
    if not (_is_strict_int(obs.get("seq")) and obs["seq"] >= 1 and _is_finite_nonneg(obs.get("recording_t"))):
        return False
    return _parse_aware_iso(obs.get("time")) is not None


def _is_valid_action_obs(obs: object, ref: dict, direction: str | None) -> bool:
    if not isinstance(obs, dict):
        return False
    if obs.get("schema_version") != SCHEMA_VERSION:
        return False
    if obs.get("source") != "manual_recording_readonly":
        return False
    if obs.get("event_type") != "unverified_observation":
        return False
    if obs.get("observation_id") != ref["observation_id"]:
        return False
    if obs.get("session_hash") != ref["recording_session_hash"]:
        return False
    if not (_is_strict_int(obs.get("seq")) and obs["seq"] >= 1 and _is_finite_nonneg(obs.get("recording_t"))):
        return False
    if abs(float(obs["recording_t"]) - ref["recording_t"]) > TIME_TOLERANCE_SEC:
        return False
    obs_dt = _parse_aware_iso(obs.get("time"))
    ref_dt = _parse_aware_iso(ref["captured_at"])
    if obs_dt is None or ref_dt is None:
        return False
    if abs(obs_dt.timestamp() - ref_dt.timestamp()) > 2.0:
        return False
    insuff = obs.get("insufficiency")
    if isinstance(insuff, list) and any(code in DISQUALIFYING_ACTION_OBS_INSUFFICIENCIES for code in insuff):
        return False
    if obs.get("gear_unchanged") is False:
        return False

    if ref["action_kind"] == "loot_click":
        if direction == "spend":
            return False
        if obs.get("event") != "loot_label_observation":
            return False
        if obs.get("currency") != "exalted" or obs.get("loot_category") != "currency":
            return False
        return True

    if obs.get("event") not in ALLOWED_PANEL_ACTION_EVENTS:
        return False
    if obs.get("stash_kind") != "personal_stash":
        return False
    if obs.get("gear_unchanged") is not True:
        return False
    if not _is_hex16(obs.get("tab_hash")):
        return False
    if obs.get("event") in ALLOWED_BALANCE_OBS_EVENTS:
        if obs.get("tab_kind") != "currency" or obs.get("currency") != "exalted":
            return False
    return True


def _validate_confirmation_gate(confirmation: object) -> tuple[str, str, str, str | None, float | None] | None:
    if not isinstance(confirmation, dict) or _has_forbidden_flag(confirmation):
        return None
    if confirmation.get("confirmed_action") is not True:
        return None
    if confirmation.get("user_confirmed") is not True:
        return None
    if confirmation.get("permission_granted") is not True:
        return None
    if "confirmation_source" in confirmation:
        if _clean_text(confirmation.get("confirmation_source")) not in ALLOWED_CONFIRMATION_SOURCES:
            return None
    if not _clean_text(confirmation.get("transaction_id")):
        return None

    direction = _clean_text(confirmation.get("direction")) if "direction" in confirmation else None
    if "direction" in confirmation and direction not in ALLOWED_DIRECTIONS:
        return None

    if "source_provenance" in confirmation:
        src = confirmation.get("source_provenance")
        if not isinstance(src, dict) or _has_forbidden_flag(src):
            return None
        kind = _clean_text(src.get("kind"))
        if not _clean_text(src.get("provenance_id")) or not kind or kind in FORBIDDEN_SOURCE_KINDS:
            return None
        if direction == "gain" and kind not in ALLOWED_GAIN_SOURCE_KINDS:
            return None
        if direction == "spend" and kind not in ALLOWED_SPEND_SOURCE_KINDS:
            return None

    if "final_evidence" in confirmation:
        fe = confirmation.get("final_evidence")
        if not isinstance(fe, dict) or _has_forbidden_flag(fe):
            return None
        if fe.get("finalized") is not True or fe.get("user_confirmed") is not True:
            return None

    confirmed_epoch = None
    if "confirmed_at" in confirmation:
        confirmed_dt = _parse_aware_iso(confirmation.get("confirmed_at"))
        if confirmed_dt is None:
            return None
        confirmed_epoch = confirmed_dt.timestamp()

    action_obs_id = confirmation.get("action_observation_id")
    session_hash = confirmation.get("recording_session_hash")
    action_digest = confirmation.get("action_frame_digest")
    if not (_is_hex32(action_obs_id) and _is_hex16(session_hash) and _is_hex64(action_digest)):
        return None
    return action_obs_id, session_hash, action_digest, direction, confirmed_epoch


def _verify_evidence_linkage(
    confirmation: dict,
    observations: dict,
    ref: dict,
    ref_obs: dict,
    confirmed_epoch: float | None,
) -> bool:
    ref_dt = _parse_aware_iso(ref["captured_at"])
    if ref_dt is None:
        return False
    ref_epoch = ref_dt.timestamp()
    if confirmed_epoch is not None:
        if confirmed_epoch < ref_epoch or (confirmed_epoch - ref_epoch) > MAX_ACTION_REF_AGE_SEC:
            return False

    mode = _clean_text(confirmation.get("evidence_mode"))
    has_receipt = confirmation.get("trusted_receipt") is not None or mode == "trusted_user_receipt"
    if has_receipt:
        if confirmation.get("before_observation_id") is not None or confirmation.get("after_observation_id") is not None:
            return False
        rcpt = confirmation.get("trusted_receipt")
        if not isinstance(rcpt, dict) or _has_forbidden_flag(rcpt):
            return False
        if rcpt.get("user_confirmed") is not True or rcpt.get("full_details_confirmed") is not True:
            return False
        if not _clean_text(rcpt.get("receipt_id")) or not _clean_text(rcpt.get("tab_id")):
            return False
        if _clean_text(rcpt.get("receipt_source")) not in ALLOWED_RECEIPT_SOURCES:
            return False
        if _clean_text(rcpt.get("tab_scope")) != "personal_currency_tab":
            return False
        rcpt_dt = _parse_aware_iso(rcpt.get("confirmed_at"))
        if rcpt_dt is None:
            return False
        rcpt_epoch = rcpt_dt.timestamp()
        if rcpt_epoch < ref_epoch or (rcpt_epoch - ref_epoch) > MAX_ACTION_REF_AGE_SEC:
            return False
        if confirmed_epoch is not None and abs(confirmed_epoch - rcpt_epoch) > MAX_ACTION_REF_AGE_SEC:
            return False

        linked_id = confirmation.get("linked_observation_id")
        if not _is_hex16(linked_id):
            return False
        if "linked_observation_id" in rcpt and rcpt.get("linked_observation_id") != linked_id:
            return False
        linked_obs = observations.get(linked_id)
        if not _is_valid_receipt_obs(linked_obs):
            return False
        if linked_obs["session_hash"] != ref["recording_session_hash"]:
            return False
        if ref["action_kind"] == "panel_click" and ref_obs.get("tab_hash") != linked_obs["tab_hash"]:
            return False
        if ref_obs["seq"] > linked_obs["seq"]:
            return False
        if ref["recording_t"] > float(linked_obs["recording_t"]) + TIME_TOLERANCE_SEC:
            return False
        if float(linked_obs["recording_t"]) - ref["recording_t"] > MAX_ACTION_REF_AGE_SEC:
            return False
        linked_dt = _parse_aware_iso(linked_obs["time"])
        if linked_dt is None:
            return False
        linked_epoch = linked_dt.timestamp()
        if linked_epoch < ref_epoch - TIME_TOLERANCE_SEC or (linked_epoch - ref_epoch) > MAX_ACTION_REF_AGE_SEC:
            return False
        if confirmed_epoch is not None and (confirmed_epoch < linked_epoch or (confirmed_epoch - linked_epoch) > MAX_ACTION_REF_AGE_SEC):
            return False
        return True

    before_id = confirmation.get("before_observation_id")
    after_id = confirmation.get("after_observation_id")
    if not (_is_hex16(before_id) and _is_hex16(after_id)) or before_id == after_id:
        return False
    before_obs = observations.get(before_id)
    after_obs = observations.get(after_id)
    if not (_is_valid_balance_obs(before_obs) and _is_valid_balance_obs(after_obs)):
        return False
    if before_obs["session_hash"] != ref["recording_session_hash"] or after_obs["session_hash"] != ref["recording_session_hash"]:
        return False
    if before_obs["tab_hash"] != after_obs["tab_hash"]:
        return False
    if ref["action_kind"] == "panel_click" and ref_obs.get("tab_hash") != before_obs["tab_hash"]:
        return False
    if after_obs["seq"] <= before_obs["seq"]:
        return False
    if not (before_obs["seq"] < ref_obs["seq"] <= after_obs["seq"]):
        return False
    if float(after_obs["recording_t"]) < float(before_obs["recording_t"]):
        return False
    if not (float(before_obs["recording_t"]) - TIME_TOLERANCE_SEC <= ref["recording_t"] <= float(after_obs["recording_t"])):
        return False
    before_dt = _parse_aware_iso(before_obs["time"])
    after_dt = _parse_aware_iso(after_obs["time"])
    if before_dt is None or after_dt is None:
        return False
    before_epoch = before_dt.timestamp()
    after_epoch = after_dt.timestamp()
    if after_epoch < before_epoch or (after_epoch - before_epoch) > MAX_ACTION_REF_AGE_SEC:
        return False
    if not (before_epoch - TIME_TOLERANCE_SEC <= ref_epoch <= after_epoch):
        return False
    if confirmed_epoch is not None and (confirmed_epoch < after_epoch or (confirmed_epoch - after_epoch) > MAX_ACTION_REF_AGE_SEC):
        return False
    if "balance_before" in confirmation and before_obs["exalted_count"] != confirmation["balance_before"]:
        return False
    if "balance_after" in confirmation and after_obs["exalted_count"] != confirmation["balance_after"]:
        return False
    if before_obs["exalted_count"] == after_obs["exalted_count"]:
        return False
    return True


def verified_action_ref(
    root: Path,
    confirmation: dict,
    observations: dict,
    *,
    seen_action_ids: set[str] | frozenset[str] | None = None,
    seen_action_digests: set[str] | frozenset[str] | None = None,
) -> dict | None:
    safe_root = _safe_dir(root)
    if safe_root is None or not isinstance(observations, dict):
        return None
    gate = _validate_confirmation_gate(confirmation)
    if gate is None:
        return None
    action_obs_id, session_hash, action_digest, direction, confirmed_epoch = gate

    if seen_action_ids is not None and action_obs_id in seen_action_ids:
        return None
    if seen_action_digests is not None and action_digest in seen_action_digests:
        return None
    evidence_pixel_digests = {
        row["frame_digest"]
        for row in observations.values()
        if isinstance(row, dict) and _is_hex64(row.get("frame_digest"))
    }
    if action_digest in evidence_pixel_digests:
        return None

    ok_refs, refs_by_id, conflicted = load_action_refs(safe_root)
    if not ok_refs:
        return None
    ref = refs_by_id.get(action_obs_id)
    if ref is None:
        return None
    if any(kp in conflicted for kp in _ref_unique_keys(ref)):
        return None
    if ref["recording_session_hash"] != session_hash or ref["action_frame_digest"] != action_digest:
        return None

    ok_heldout, held_digests, held_folders = _collect_heldout_exclusions(safe_root)
    if not ok_heldout:
        return None
    if action_digest in held_digests or (ref["dataset"], ref["folder"].casefold()) in held_folders:
        return None

    dataset_dir = _safe_dir(safe_root / ref["dataset"])
    if dataset_dir is None:
        return None
    folder_dir = _safe_dir(dataset_dir / ref["folder"])
    if folder_dir is None:
        return None
    frames_dir = _safe_dir(folder_dir / "frames")
    if frames_dir is None:
        return None
    frame_match = _FRAME_REL_RE.fullmatch(ref["frame"])
    if frame_match is None:
        return None
    frame_path = _safe_regular_file(frames_dir, frame_match.group(1), max_bytes=MAX_FRAME_BYTES)
    if frame_path is None:
        return None
    actual_digest = _verify_jpeg_file(frame_path, action_digest)
    if actual_digest is None:
        return None
    if not _verify_manifest_row(folder_dir, ref):
        return None

    ref_obs = observations.get(ref["observation_id"])
    if not _is_valid_action_obs(ref_obs, ref, direction):
        return None
    if not _verify_evidence_linkage(confirmation, observations, ref, ref_obs, confirmed_epoch):
        return None

    return dict(ref, action_frame_digest=actual_digest)
