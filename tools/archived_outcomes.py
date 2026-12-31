import json
from itertools import product
from pathlib import Path

import cv2
import numpy as np

from play_runtime.vision_policy_evidence import open_shared, private_observation
from play_runtime.vision_reward_net import build_vec_in
from play_runtime.vision_score_scene import _KEYS, _TARGETS, _TYPES, reward_net_action_vec


_CONTEXT = ("need_waystone_supply", "dead_hideout_portal", "map_cleared", "map_overtime")


def _snapshot(path):
    with open_shared(path) as stream:
        return stream.read()


def _original(root, row, frame):
    before, after = (Path(row[key]).resolve() for key in ("before_path", "after_path"))
    folder = before.parent
    meta_path = (folder / "sample.json").resolve()
    if (Path(root).resolve() not in folder.parents or folder.name != row["sample_id"]
            or before.name != "before.jpg" or after != folder / "after.jpg"
            or meta_path.parent != folder):
        return None
    original = json.loads(_snapshot(meta_path))
    if not isinstance(original, dict) or original.get("sample_id") != row["sample_id"]:
        return None
    meta = original.get("action_meta")
    if not isinstance(meta, dict):
        return None
    if "machine" in row and row["machine"] != original.get("machine"):
        return None
    if "zone_name" in row and row["zone_name"] != meta.get("zone"):
        return None
    if "captured" in row and (
        type(row["captured"]) not in (float, int) or type(meta.get("captured")) not in (float, int)
        or not np.isclose(row["captured"], meta["captured"], rtol=0, atol=1e-6)
    ):
        return None
    sessions = [record["session_id"] for record in (original, meta) if "session_id" in record]
    if any(sid != row["session_id"] for sid in sessions or [folder.parent.name]):
        return None
    for path in (before, after):
        image = cv2.imdecode(np.frombuffer(_snapshot(path), np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape != (576, 960, 3):
            return None
        if path == before and not np.array_equal(frame, private_observation(image)):
            return None
    return original


def _same_action(row, meta, opt):
    name = meta.get("action")
    if (not isinstance(name, str) or row.get("actions") != [name]
            or meta.get("zone") != row.get("zone") or meta.get("screen") != row.get("kind")
            or "zone" not in meta or "zone" not in row or not row.get("kind")):
        return False
    if opt.kind == "click":
        if name != "click" and name not in {f"click/{target}" for target in _TARGETS}:
            return False
    elif opt.kind == "transfer":
        if name not in ("transfer", "transfer/stone"):
            return False
    elif name != ("+".join(opt.keys) if opt.kind == "play"
                  else f"{opt.kind}/{opt.label}" if opt.label else opt.kind):
        return False
    point, cursor = meta.get("point"), row.get("cursor")
    if not opt.point:
        return point in (None, []) and cursor in (None, [])
    if (meta.get("coord_space") != "960x576" or not isinstance(point, list)
            or not isinstance(cursor, (list, tuple)) or len(point) != 2 or len(cursor) != 2
            or any(type(v) not in (int, float) for v in (*point, *cursor))):
        return False
    return (0 <= point[0] < 960 and 0 <= point[1] < 576 and tuple(point) == opt.point
            and np.allclose(cursor, np.asarray(point) / (960, 576), rtol=0, atol=.000006))


def _context_choices(original, row, bits):
    choices = []
    for field, bit in zip(_CONTEXT, bits):
        if bit not in (0, 1):
            return None
        recorded = [record[field] for record in (original, original["action_meta"]) if field in record]
        reported = [row[field]] if field in row else []
        if any(type(v) is not bool or int(v) != bit for v in recorded + reported):
            return None
        choices.append((bool(bit),) if recorded else (False, True))
    return choices


def verified_archived_vectors(root, row, frame, opt, *, exact_input_verified=False):
    try:
        if row.get("source_kind") != "online_audit" or opt is None:
            return None
        original = _original(root, row, frame)
        if original is None or not _same_action(row, original["action_meta"], opt):
            return None
        native = np.asarray(original["vec_64"], dtype=np.float32)
        vector = np.asarray(row["vec_64"], dtype=np.float32)
        action = np.asarray(row["action_56"], dtype=np.float32)
        if (native.shape != (64,) or vector.shape != (64,) or action.shape != (56,)
                or not np.isfinite(native).all() or not np.isfinite(action).all()
                or not np.allclose(native, vector, rtol=0, atol=1e-6)
                or not np.allclose(native, build_vec_in(action, row["kind"]), rtol=0, atol=1e-6)):
            return None
        choices = _context_choices(original, row, native[52:56])
        if choices is None:
            return None
        expected = reward_net_action_vec(frame, opt)
        comparison = native[:56].copy()
        raw_name = original["action_meta"]["action"]
        target_start = len(_TYPES) + len(_KEYS)
        guided = original["action_meta"].get("selection_mode") == "observed_choices"
        if guided and opt.kind in ("click", "transfer", "hover"):
            if (not exact_input_verified or not opt.label or raw_name != f"{opt.kind}/{opt.label}"
                    or original["action_meta"].get("observed_target") != [opt.label, *opt.point]):
                return None
        if raw_name.startswith("click/") and not guided:
            target = target_start + _TARGETS.index(raw_name.split("/", 1)[1])
            if comparison[target] != 1:
                return None
            comparison[target] = 0
        position = target_start + len(_TARGETS)
        color = position + 3
        if (not np.array_equal(comparison[:position], expected[:position])
                or not np.allclose(comparison[position:color], expected[position:color], rtol=0, atol=.003)
                or not np.allclose(comparison[color:color+3], expected[color:color+3], rtol=0, atol=5/510)
                or not np.array_equal(comparison[color+3:52], expected[color+3:52])):
            return None
        expected[52:56] = native[52:56]
        canonical = build_vec_in(expected, row["kind"])
        permutations = list(product(*choices))
        plausible = np.tile(canonical, (len(permutations), 1))
        plausible[:, 52:56] = permutations
        return canonical, plausible
    except (OSError, ValueError, TypeError, KeyError, cv2.error):
        return None
