import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock

import cv2
import numpy as np
import pytest
import torch


def _encode_jpg(img: np.ndarray, quality: int = 92) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return buf.tobytes()


def _make_masked_frame(
    kind: str,
    step: int,
    seed: int = 0,
    cursor: list[float] | None = None,
    unmasked_chat: bool = False,
) -> np.ndarray:
    rng = np.random.default_rng(seed * 1009 + step * 37 + 17)
    img = rng.integers(14, 28, size=(576, 960, 3), dtype=np.uint8)
    palette = {
        "inventory": (180, 70, 50),
        "stash": (50, 175, 190),
        "vendor": (190, 145, 45),
        "passive": (140, 60, 185),
        "skill": (60, 180, 95),
        "quest": (45, 195, 220),
        "map": (165, 165, 165),
        "death": (35, 35, 210),
        "transition": (220, 220, 220),
        "field": (45, 130, 55),
        "field_move": (55, 165, 75),
        "field_combat": (50, 115, 195),
        "stationary_combat": (40, 70, 235),
        "movement_context": (75, 140, 95),
        "town": (155, 125, 85),
        "hideout": (125, 90, 145),
        "waypoint": (235, 175, 65),
        "town_move": (175, 145, 75),
        "waypoint_open": (245, 195, 85),
        "waypoint_select": (245, 230, 115),
        "area_transition": (200, 215, 240),
        "observation": (85, 95, 105),
        "loot_before": (55, 185, 215),
        "loot_click": (90, 235, 245),
        "loot_after": (70, 120, 130),
    }
    color = palette.get(kind, (110, 110, 110))
    idx = list(palette.keys()).index(kind) if kind in palette else 0
    bx = 460 + (idx % 5) * 90
    by = 40 + (idx // 5) * 95
    cv2.rectangle(img, (bx, by), (bx + 76, by + 76), color, -1)
    cv2.rectangle(img, (460, 460), (920, 540), color, -1)
    shift = (step * 11 + seed * 7) % 120
    cv2.circle(img, (520 + shift, 310), 22, (230, 230, 230), -1)
    if cursor is not None:
        cx = int(min(948, max(450, cursor[0] * 960)))
        cy = int(min(564, max(12, cursor[1] * 576)))
        cv2.circle(img, (cx, cy), 14, (250, 250, 250), -1)
        cv2.rectangle(img, (cx - 10, cy - 10), (cx + 10, cy + 10), (20, 245, 245), 2)
    if unmasked_chat:
        cv2.rectangle(img, (20, 280), (400, 550), (210, 210, 210), -1)
        cv2.putText(img, "UNMASKED CHAT", (40, 420), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
    else:
        img[245:, :435] = 0
    return img


def _hex32(n: int) -> str:
    return hashlib.md5(f"rec_{n}".encode("utf-8")).hexdigest()


def _write_manifest_folder(folder: Path, rows_and_bytes: list[tuple[dict, bytes]]) -> list[str]:
    frames_dir = folder / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    hashes = []
    for idx, (row, raw) in enumerate(rows_and_bytes):
        rel = f"frames/{idx + 1:08d}.jpg"
        (folder / rel).write_bytes(raw)
        hashes.append(hashlib.sha256(raw).hexdigest())
        entry = dict(row)
        entry["frame"] = rel
        lines.append(json.dumps(entry, ensure_ascii=False))
    (folder / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return hashes


def _snapshot_tree(folder: Path) -> dict[str, str]:
    snap: dict[str, str] = {}
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            snap[p.relative_to(folder).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return snap


def _build_full_synthetic_root(root: Path) -> dict[str, list[str]]:
    created_hashes: dict[str, list[str]] = {}
    seed = 1

    for i in range(4):
        rows = []
        base_t = 100.0 + i * 20.0
        for step in range(8):
            if step in (0, 7):
                actions = []
                frame_kind = "movement_context"
                cursor = [0.62, 0.44]
            elif step in (1, 2, 3):
                actions = ["move_right"]
                frame_kind = "field_move"
                cursor = [0.76, 0.48]
            elif step in (4, 5):
                actions = ["mouse_right"]
                frame_kind = "stationary_combat"
                cursor = [0.80, 0.34]
            else:
                actions = ["move_up", "skill_1"]
                frame_kind = "field_combat"
                cursor = [0.72, 0.25]
            raw = _encode_jpg(_make_masked_frame(frame_kind, step, seed=seed, cursor=cursor))
            seed += 1
            rows.append((
                {
                    "t": round(base_t + step * 0.1, 4),
                    "actions": actions,
                    "cursor": cursor,
                    "segment": 1,
                },
                raw,
            ))
        name = f"sess_mix_{i:02d}"
        created_hashes[f"sessions/{name}"] = _write_manifest_folder(root / "sessions" / name, rows)

    for i in range(3):
        rows = []
        base_t = 300.0 + i * 15.0
        for step in range(5):
            actions = ["mouse_right"] if step % 2 == 0 else ["skill_1"]
            cursor = [0.78, 0.36]
            raw = _encode_jpg(_make_masked_frame("stationary_combat", step, seed=seed, cursor=cursor))
            seed += 1
            rows.append((
                {
                    "t": round(base_t + step * 0.1, 4),
                    "actions": actions,
                    "cursor": cursor,
                    "segment": 2,
                },
                raw,
            ))
        name = f"sess_stat_{i:02d}"
        created_hashes[f"sessions/{name}"] = _write_manifest_folder(root / "sessions" / name, rows)

    for i in range(4):
        rows = []
        base_t = 500.0 + i * 10.0
        ctx = ["inventory"] if i % 2 == 0 else ["inventory", "stash"]
        kind_vis = "inventory" if i % 2 == 0 else "stash"
        for step in range(4):
            cursor = [0.74, 0.42] if kind_vis == "inventory" else [0.58, 0.46]
            buttons = ["mouse_left"] if step == 2 else []
            raw = _encode_jpg(_make_masked_frame(kind_vis, step, seed=seed, cursor=cursor))
            seed += 1
            rows.append((
                {
                    "t": round(base_t + step * 0.1, 4),
                    "buttons": buttons,
                    "ctrl": step == 2 and i % 2 == 1,
                    "cursor": cursor,
                    "context": ctx,
                },
                raw,
            ))
        name = f"ui_rec_{i:02d}"
        created_hashes[f"ui_recordings/{name}"] = _write_manifest_folder(root / "ui_recordings" / name, rows)

    activity_specs = [
        ("vendor", ["vendor"], ["context", "cursor"], ["mouse_left"], [0.64, 0.52]),
        ("vendor", ["vendor"], ["context", "action"], ["mouse_left"], [0.65, 0.50]),
        ("passive", ["passive"], ["context", "scene"], [], [0.55, 0.35]),
        ("passive", ["passive"], ["context", "cursor"], ["mouse_left"], [0.57, 0.37]),
        ("quest", ["quest"], ["context", "scene"], [], None),
        ("quest", ["quest"], ["context", "scene"], [], None),
        ("death", ["death"], ["scene"], [], None),
        ("death", ["death"], ["scene"], [], None),
        ("area_transition", ["area_transition"], ["scene", "action"], ["mouse_left"], [0.70, 0.30]),
        ("area_transition", ["area_transition"], ["scene", "action"], ["mouse_left"], [0.71, 0.31]),
    ]
    for idx, (kind, ctx, act_list, actions, cursor) in enumerate(activity_specs):
        sid = _hex32(100 + idx)
        rows = []
        base_t = 700.0 + idx * 10.0
        for step in range(4):
            cur = cursor
            raw = _encode_jpg(_make_masked_frame(kind, step, seed=seed, cursor=cur))
            seed += 1
            rows.append((
                {
                    "version": 1,
                    "session_id": sid,
                    "t": round(base_t + step * 0.1, 4),
                    "utc_ms": 1766500000000 + idx * 10000 + step * 100,
                    "zone": "Clearfell Encampment",
                    "actions": actions if step % 2 == 1 else [],
                    "cursor": cur,
                    "target": "npc_vendor" if kind == "vendor" else None,
                    "quest_target": "Clearfell" if kind == "quest" else None,
                    "kind": kind,
                    "context": ctx,
                    "activity": act_list,
                },
                raw,
            ))
        created_hashes[f"activity_recordings/{sid}"] = _write_manifest_folder(
            root / "activity_recordings" / sid, rows
        )

    town_specs = [
        ("town_move", ["town", "town_move"], ["action", "cursor"], ["move_left"], [0.52, 0.45]),
        ("town_move", ["town", "town_move"], ["action", "cursor"], ["move_up"], [0.54, 0.42]),
        ("waypoint_open", ["town", "waypoint_open"], ["scene", "context"], ["mouse_left"], [0.68, 0.38]),
        ("waypoint_open", ["town", "waypoint_open"], ["scene", "context"], ["mouse_left"], [0.69, 0.39]),
        ("waypoint_select", ["town", "waypoint_select"], ["action", "cursor"], ["mouse_left"], [0.75, 0.32]),
        ("waypoint_select", ["town", "waypoint_select"], ["action", "cursor"], ["mouse_left"], [0.76, 0.33]),
    ]
    for idx, (kind, ctx, act_list, actions, cursor) in enumerate(town_specs):
        sid = _hex32(200 + idx)
        rows = []
        base_t = 900.0 + idx * 10.0
        for step in range(4):
            raw = _encode_jpg(_make_masked_frame(kind, step, seed=seed, cursor=cursor))
            seed += 1
            rows.append((
                {
                    "version": 1,
                    "session_id": sid,
                    "t": round(base_t + step * 0.1, 4),
                    "utc_ms": 1766600000000 + idx * 10000 + step * 100,
                    "zone": "Ziggurat Encampment",
                    "actions": actions if step >= 1 else [],
                    "cursor": cursor,
                    "kind": kind,
                    "context": ctx,
                    "activity": act_list,
                },
                raw,
            ))
        created_hashes[f"town_recordings/{sid}"] = _write_manifest_folder(
            root / "town_recordings" / sid, rows
        )

    return created_hashes


def _pin_v1_exam(root: Path, session_name: str) -> set[str]:
    from play_runtime import vision_exam

    source = root / "sessions" / session_name
    lines = (source / "manifest.jsonl").read_bytes().splitlines()
    vision_exam.ensure(
        root,
        {
            "train_sessions": ["placeholder_train_sess"],
            "validation_sessions": [session_name],
            "validation_frames": len(lines),
        },
    )
    return vision_exam.excluded(root)


def _pin_v2_exam(root: Path, session_name: str) -> set[str]:
    from play_runtime import vision_exam_v2

    base = root / "vision_exam_v2"
    base.mkdir(parents=True, exist_ok=True)
    src = root / "sessions" / session_name
    part_dir = base / "part_v2_a"
    (part_dir / "frames").mkdir(parents=True, exist_ok=True)
    raw_manifest = (src / "manifest.jsonl").read_bytes()
    (part_dir / "manifest.jsonl").write_bytes(raw_manifest)
    excluded = []
    for line in raw_manifest.splitlines():
        row = json.loads(line)
        raw = (src / row["frame"]).read_bytes()
        (part_dir / row["frame"]).write_bytes(raw)
        excluded.append(hashlib.sha256(raw).hexdigest())
    index = vision_exam_v2._scan(base, ["part_v2_a"])
    state = {
        "seen": [session_name.casefold()],
        "hashes": sorted(set(excluded)),
        "parts": [
            {
                "name": "part_v2_a",
                "index": index,
                "events": 1,
                "excluded": sorted(set(excluded)),
                "session": session_name,
                "offset": 0,
            }
        ],
    }
    record = {"state": state, "sha256": vision_exam_v2._digest(vision_exam_v2._encode(state))}
    (base / "selection.json").write_bytes(vision_exam_v2._encode(record))
    return set(excluded)


def _pin_ui_output_exam(ui_out_dir: Path, rec_name: str, frame_hashes: list[str]) -> set[str]:
    frozen_dir = ui_out_dir / "frozen_exam"
    frozen_dir.mkdir(parents=True, exist_ok=True)
    files = {f"{rec_name}/frames/{idx + 1:08d}.jpg": h for idx, h in enumerate(frame_hashes)}
    index = {
        "version": 1,
        "exam_recordings": [rec_name],
        "recording_count": 1,
        "raw_frame_count": len(frame_hashes),
        "excluded_image_hashes": sorted(set(frame_hashes)),
        "files": files,
    }
    index["exam_id"] = hashlib.sha256(
        json.dumps(index, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    (frozen_dir / "index.json").write_text(json.dumps(index, sort_keys=True), encoding="utf-8")
    return set(frame_hashes)


def _pin_nav_output_exam(nav_out_dir: Path, session_name: str, frame_hashes: list[str]) -> set[str]:
    nav_dir = nav_out_dir / "nav_exam"
    nav_dir.mkdir(parents=True, exist_ok=True)
    files = {f"{session_name}/frames/{idx + 1:08d}.jpg": h for idx, h in enumerate(frame_hashes)}
    index = {
        "version": 1,
        "sessions": [session_name],
        "frames": len(frame_hashes),
        "wasd_frames": len(frame_hashes),
        "files": files,
    }
    index["exam_id"] = hashlib.sha256(
        json.dumps(index, sort_keys=True, allow_nan=False).encode("utf-8")
    ).hexdigest()
    (nav_dir / "index.json").write_text(json.dumps(index, sort_keys=True), encoding="utf-8")
    return set(frame_hashes)


def test_end_to_end_all_sources_atomic_outputs_and_learning(tmp_path):
    from play_runtime import vision_activity_exam as vae

    root = tmp_path / "training"
    out = tmp_path / "ui-navigation" / "activity"
    _build_full_synthetic_root(root)
    before = _snapshot_tree(root)

    summary = vae.run(root, out, device="cpu", epochs=10, batch_size=8)
    after = _snapshot_tree(root)

    assert before == after
    encoded = json.dumps(summary, ensure_ascii=False, allow_nan=False)
    assert len(encoded) > 200

    model_path = out / "model.pt"
    eval_path = out / "evaluation.json"
    exam_index_path = out / "activity_exam" / "index.json"
    assert model_path.is_file()
    assert eval_path.is_file()
    assert exam_index_path.is_file()
    assert list(out.glob("*.tmp")) == []
    assert json.loads(eval_path.read_text(encoding="utf-8")) == summary
    assert hashlib.sha256(model_path.read_bytes()).hexdigest() == summary["model_sha256"]

    assert summary["status"] == "evaluated"
    assert summary["ready"] is True
    assert summary["offline_only"] is True
    assert summary["combat_policy_isolated"] is True
    assert summary["train_frames"] > 0
    assert summary["exam_frames"] > 0
    assert isinstance(summary["by_kind"], dict)
    assert "stationary_combat" in summary["by_kind"]
    assert "vendor" in summary["by_kind"]
    assert "town_move" in summary["by_kind"]
    assert "inventory" in summary["by_kind"]

    train_s = set(summary["splits"]["train_sessions"])
    tuning_s = set(summary["splits"]["tuning_sessions"])
    exam_s = set(summary["splits"]["exam_sessions"])
    assert train_s and exam_s
    assert train_s.isdisjoint(exam_s)
    assert train_s.isdisjoint(tuning_s)
    assert tuning_s.isdisjoint(exam_s)

    assert summary["heldout"]["context_accuracy"] > summary["baselines"]["majority_kind_accuracy"]
    assert summary["task_success"]["offline_imitation_only"] is True
    assert summary["task_success"]["fabricated_positives"] is False
    assert summary["task_success"]["actual_game_task_success"]["proven"] is False
    assert summary["task_success"]["actual_game_task_success"]["rate"] is None

    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    assert ckpt["architecture"] == "ActivitySequenceNet"
    assert ckpt["combat_policy_isolated"] is True
    assert ckpt["exam_id"] == summary["exam_id"]


def test_excludes_pure_idle_keeps_stationary_combat_and_pre_post_movement_context(tmp_path):
    from play_runtime import vision_activity_exam as vae

    root = tmp_path / "training"
    out = tmp_path / "out_idle"
    _build_full_synthetic_root(root)

    idle_rows = [
        ({"t": 10.0 + i * 0.1, "actions": [], "cursor": [0.5, 0.5], "segment": 1},
         _encode_jpg(_make_masked_frame("observation", i, seed=501)))
        for i in range(10)
    ]
    _write_manifest_folder(root / "sessions" / "sess_pure_idle_only", idle_rows)

    idle_act_id = _hex32(901)
    idle_act_rows = [
        (
            {
                "version": 1,
                "session_id": idle_act_id,
                "t": 20.0 + i * 0.1,
                "utc_ms": 1766700000000 + i * 100,
                "zone": "Clearfell",
                "actions": [],
                "cursor": None,
                "kind": "observation",
                "context": ["observation"],
                "activity": [],
            },
            _encode_jpg(_make_masked_frame("observation", i, seed=502)),
        )
        for i in range(6)
    ]
    _write_manifest_folder(root / "activity_recordings" / idle_act_id, idle_act_rows)

    bracket_rows = []
    for i in range(14):
        actions = ["move_right"] if 6 <= i <= 7 else []
        vis = "field_move" if actions else "movement_context"
        bracket_rows.append((
            {"t": 50.0 + i * 0.1, "actions": actions, "cursor": [0.65, 0.50], "segment": 3},
            _encode_jpg(_make_masked_frame(vis, i, seed=503)),
        ))
    _write_manifest_folder(root / "sessions" / "sess_move_bracket", bracket_rows)

    summary = vae.run(root, out, device="cpu", epochs=4, batch_size=8)
    all_used = (
        set(summary["splits"]["train_sessions"])
        | set(summary["splits"]["tuning_sessions"])
        | set(summary["splits"]["exam_sessions"])
    )
    assert "sessions/sess_pure_idle_only" not in all_used
    assert f"activity_recordings/{idle_act_id}" not in all_used
    assert "sessions/sess_move_bracket" in all_used
    assert summary["exclusions"]["counts"]["pure_idle_sessions"] >= 2
    assert summary["exclusions"]["counts"]["pure_idle_frames"] >= 18
    assert "pure_idle_frames" in summary["exclusions"]["reasons"]
    assert "stationary_combat" in summary["by_kind"]
    assert "movement_context" in summary["by_kind"]
    assert summary["by_kind"]["movement_context"]["train_frames"] + summary["by_kind"]["movement_context"]["exam_frames"] >= 4


def test_excludes_unsafe_invalid_sensitive_unmasked_and_freeform_sources(tmp_path):
    from play_runtime import vision_activity_exam as vae

    root = tmp_path / "training"
    out = tmp_path / "out_sanitize"
    _build_full_synthetic_root(root)

    dirty_id = _hex32(950)
    clean_raw = _encode_jpg(_make_masked_frame("vendor", 1, seed=601))
    unmasked_raw = _encode_jpg(_make_masked_frame("vendor", 2, seed=602, unmasked_chat=True))
    dirty_rows = [
        (
            {
                "version": 1,
                "session_id": dirty_id,
                "t": 1.0,
                "utc_ms": 1766700001000,
                "zone": "Town",
                "actions": ["mouse_left"],
                "cursor": [0.6, 0.5],
                "kind": "vendor",
                "context": ["vendor"],
                "activity": ["action"],
                "chat": "secret whisper message",
            },
            clean_raw,
        ),
        (
            {
                "version": 1,
                "session_id": dirty_id,
                "t": 1.1,
                "utc_ms": 1766700001100,
                "zone": "@Buyer Hi, I would like to buy your item listed for 5 divine",
                "actions": ["mouse_left"],
                "cursor": [0.6, 0.5],
                "kind": "vendor",
                "context": ["vendor"],
                "activity": ["action"],
            },
            clean_raw,
        ),
        (
            {
                "version": 1,
                "session_id": dirty_id,
                "t": 1.2,
                "utc_ms": 1766700001200,
                "zone": "Town",
                "actions": ["mouse_left"],
                "cursor": [0.6, 0.5],
                "kind": "vendor",
                "context": ["vendor"],
                "activity": ["action"],
            },
            unmasked_raw,
        ),
        (
            {
                "version": 2,
                "session_id": dirty_id,
                "t": 1.3,
                "utc_ms": 1766700001300,
                "zone": "Town",
                "actions": ["mouse_left"],
                "cursor": [0.6, 0.5],
                "kind": "vendor",
                "context": ["vendor"],
                "activity": ["action"],
            },
            clean_raw,
        ),
        (
            {
                "version": 1,
                "session_id": dirty_id,
                "t": 1.4,
                "utc_ms": 1766700001400,
                "zone": "Town",
                "actions": ["mouse_left"],
                "reward": -0.5,
                "cursor": [0.6, 0.5],
                "kind": "vendor",
                "context": ["vendor"],
                "activity": ["action"],
            },
            clean_raw,
        ),
    ]
    _write_manifest_folder(root / "activity_recordings" / dirty_id, dirty_rows)

    fb_dir = root / "vision_feedback" / "api_001"
    _write_manifest_folder(
        fb_dir,
        [({"t": 1.0, "actions": ["dodge"], "reward": -1.0}, clean_raw)],
    )

    summary = vae.run(root, out, device="cpu", epochs=4, batch_size=8)
    counts = summary["exclusions"]["counts"]
    assert counts["sensitive_or_freeform_rows"] >= 2
    assert counts["unmasked_frames"] >= 1
    assert counts["invalid_manifest_rows"] >= 1
    assert counts["reward_or_feedback_rows"] >= 1
    all_used = (
        set(summary["splits"]["train_sessions"])
        | set(summary["splits"]["tuning_sessions"])
        | set(summary["splits"]["exam_sessions"])
    )
    assert f"activity_recordings/{dirty_id}" not in all_used
    assert not any("vision_feedback" in s for s in all_used)


def test_excludes_all_prior_frozen_exams_by_hash_and_folder(tmp_path):
    from play_runtime import vision_activity_exam as vae

    root = tmp_path / "training"
    exp_root = tmp_path / "ui-navigation"
    out = exp_root / "activity"
    _build_full_synthetic_root(root)

    v1_rows = [
        ({"t": 1.0 + i * 0.1, "actions": ["move_right"], "cursor": [0.7, 0.5], "segment": 1},
         _encode_jpg(_make_masked_frame("field_move", i, seed=701)))
        for i in range(4)
    ]
    _write_manifest_folder(root / "sessions" / "held_v1_sess", v1_rows)
    v1_hashes = _pin_v1_exam(root, "held_v1_sess")

    v2_rows = [
        ({"t": 2.0 + i * 0.1, "actions": ["dodge"], "cursor": [0.7, 0.5], "segment": 1},
         _encode_jpg(_make_masked_frame("stationary_combat", i, seed=702)))
        for i in range(4)
    ]
    _write_manifest_folder(root / "sessions" / "held_v2_sess", v2_rows)
    v2_hashes = _pin_v2_exam(root, "held_v2_sess")

    ui_held_rows = [
        ({"t": 3.0 + i * 0.1, "buttons": ["mouse_left"], "ctrl": False, "cursor": [0.7, 0.4], "context": ["inventory"]},
         _encode_jpg(_make_masked_frame("inventory", i, seed=703)))
        for i in range(4)
    ]
    ui_held_hashes = _write_manifest_folder(root / "ui_recordings" / "held_ui_rec", ui_held_rows)
    _pin_ui_output_exam(exp_root / "ui", "held_ui_rec", ui_held_hashes)

    nav_held_rows = [
        ({"t": 4.0 + i * 0.1, "actions": ["move_left"], "cursor": [0.5, 0.5], "segment": 1},
         _encode_jpg(_make_masked_frame("field_move", i, seed=704)))
        for i in range(4)
    ]
    nav_held_hashes = _write_manifest_folder(root / "sessions" / "held_nav_sess", nav_held_rows)
    _pin_nav_output_exam(exp_root / "navigation", "held_nav_sess", nav_held_hashes)

    leaked_bytes = (root / "sessions" / "held_v2_sess" / "frames" / "00000001.jpg").read_bytes()
    copy_id = _hex32(999)
    _write_manifest_folder(
        root / "activity_recordings" / copy_id,
        [
            (
                {
                    "version": 1,
                    "session_id": copy_id,
                    "t": 5.0,
                    "utc_ms": 1766700005000,
                    "zone": "Town",
                    "actions": ["move_up"],
                    "cursor": [0.6, 0.4],
                    "kind": "field",
                    "context": ["field"],
                    "activity": ["action"],
                },
                leaked_bytes,
            )
        ],
    )

    summary = vae.run(root, out, device="cpu", epochs=4, batch_size=8)
    all_used = (
        set(summary["splits"]["train_sessions"])
        | set(summary["splits"]["tuning_sessions"])
        | set(summary["splits"]["exam_sessions"])
    )
    assert "sessions/held_v1_sess" not in all_used
    assert "sessions/held_v2_sess" not in all_used
    assert "ui_recordings/held_ui_rec" not in all_used
    assert "sessions/held_nav_sess" not in all_used
    assert f"activity_recordings/{copy_id}" not in all_used

    exam_index = json.loads((out / "activity_exam" / "index.json").read_text(encoding="utf-8"))
    exam_hashes = {v for k, v in exam_index["files"].items() if k.endswith(".jpg")}
    forbidden = v1_hashes | v2_hashes | set(ui_held_hashes) | set(nav_held_hashes)
    assert exam_hashes.isdisjoint(forbidden)
    assert summary["exclusions"]["counts"]["prior_frozen_exam_sessions"] >= 4
    assert summary["exclusions"]["counts"]["prior_frozen_exam_frames"] >= 17
    assert summary["exclusions"]["known_frozen_hashes_count"] >= len(forbidden)


def test_conservative_deduplication_preserves_contextual_distinction(tmp_path):
    from play_runtime import vision_activity_exam as vae

    root = tmp_path / "training"
    out = tmp_path / "out_dedup"
    _build_full_synthetic_root(root)

    shared_img = _encode_jpg(_make_masked_frame("inventory", 1, seed=801, cursor=[0.72, 0.45]))
    distinct_sid = _hex32(801)
    rows = [
        (
            {
                "version": 1,
                "session_id": distinct_sid,
                "t": 1.0,
                "utc_ms": 1766700010000,
                "zone": "Town",
                "actions": [],
                "cursor": [0.72, 0.45],
                "kind": "inventory",
                "context": ["inventory"],
                "activity": ["scene"],
            },
            shared_img,
        ),
        (
            {
                "version": 1,
                "session_id": distinct_sid,
                "t": 1.1,
                "utc_ms": 1766700010100,
                "zone": "Town",
                "actions": [],
                "cursor": [0.72, 0.45],
                "kind": "inventory",
                "context": ["inventory"],
                "activity": ["scene"],
            },
            shared_img,
        ),
        (
            {
                "version": 1,
                "session_id": distinct_sid,
                "t": 1.2,
                "utc_ms": 1766700010200,
                "zone": "Town",
                "actions": ["mouse_left"],
                "cursor": [0.72, 0.45],
                "kind": "inventory",
                "context": ["inventory"],
                "activity": ["action", "cursor"],
            },
            shared_img,
        ),
        (
            {
                "version": 1,
                "session_id": distinct_sid,
                "t": 1.3,
                "utc_ms": 1766700010300,
                "zone": "Town",
                "actions": [],
                "cursor": [0.72, 0.45],
                "kind": "vendor",
                "context": ["vendor"],
                "activity": ["context"],
            },
            shared_img,
        ),
    ]
    _write_manifest_folder(root / "activity_recordings" / distinct_sid, rows)

    summary = vae.run(root, out, device="cpu", epochs=4, batch_size=8)
    assert summary["exclusions"]["counts"]["conservative_duplicate_frames"] >= 1
    assert summary["exclusions"]["preserved_contextual_same_image_frames"] >= 2


def test_fingerprint_skips_unchanged_and_protects_previous_model(tmp_path):
    from play_runtime import vision_activity_exam as vae

    root = tmp_path / "training"
    out = tmp_path / "out_protect"
    _build_full_synthetic_root(root)

    first = vae.run(root, out, device="cpu", epochs=6, batch_size=8)
    assert first["status"] == "evaluated"
    assert first["ready"] is True
    model_path = out / "model.pt"
    first_sha = first["model_sha256"]
    first_mtime = model_path.stat().st_mtime_ns

    second = vae.run(root, out, device="cpu", epochs=6, batch_size=8)
    assert second["status"] == "skipped_unchanged"
    assert second["skipped_unchanged"] is True
    assert second["ready"] is True
    assert second["previous_model_preserved"] is True
    assert second["model_sha256"] == first_sha
    assert second["input_fingerprint"] == first["input_fingerprint"]
    assert model_path.stat().st_mtime_ns == first_mtime

    new_sid = _hex32(888)
    _write_manifest_folder(
        root / "town_recordings" / new_sid,
        [
            (
                {
                    "version": 1,
                    "session_id": new_sid,
                    "t": 10.0 + step * 0.1,
                    "utc_ms": 1766800000000 + step * 100,
                    "zone": "Town",
                    "actions": ["move_up"],
                    "cursor": [0.55, 0.45],
                    "kind": "town_move",
                    "context": ["town", "town_move"],
                    "activity": ["action"],
                },
                _encode_jpg(_make_masked_frame("town_move", step, seed=888 + step)),
            )
            for step in range(4)
        ],
    )

    real_eval = vae._evaluate_model

    def degraded_eval(*args, **kwargs):
        res = real_eval(*args, **kwargs)
        res["composite_score"] = 0.0
        return res

    with mock.patch.object(vae, "_evaluate_model", side_effect=degraded_eval):
        regressed = vae.run(root, out, device="cpu", epochs=4, batch_size=8)

    assert regressed["status"] == "kept_previous_model"
    assert regressed["ready"] is True
    assert regressed["model_promoted"] is False
    assert regressed["previous_model_preserved"] is True
    assert regressed["model_sha256"] == first_sha
    assert hashlib.sha256(model_path.read_bytes()).hexdigest() == first_sha

    exam_index = json.loads((out / "activity_exam" / "index.json").read_text(encoding="utf-8"))
    first_jpg = next(k for k in exam_index["files"] if k.endswith(".jpg"))
    tamper_target = out / "activity_exam" / "sessions" / first_jpg
    tamper_target.write_bytes(tamper_target.read_bytes() + b"\x00")
    with pytest.raises(ValueError):
        vae.run(root, out, device="cpu", epochs=4, batch_size=8)
    assert hashlib.sha256(model_path.read_bytes()).hexdigest() == first_sha


def test_insufficient_data_returns_not_ready_and_preserves_prior_model(tmp_path):
    from play_runtime import vision_activity_exam as vae

    root = tmp_path / "empty_training"
    root.mkdir()
    out = tmp_path / "out_empty"
    out.mkdir()
    sentinel = b"existing-protected-model"
    (out / "model.pt").write_bytes(sentinel)

    summary = vae.run(root, out, device="cpu", epochs=2, batch_size=4)
    assert summary["status"] == "insufficient_data"
    assert summary["ready"] is False
    assert summary["train_frames"] == 0
    assert summary["exam_frames"] == 0
    assert summary["previous_model_preserved"] is True
    assert (out / "model.pt").read_bytes() == sentinel
    assert (out / "evaluation.json").is_file()


def test_cli_and_static_isolation_and_output_outside_root(tmp_path):
    from play_runtime import vision_activity_exam as vae

    module_path = Path(__file__).resolve().parent.parent / "play_runtime" / "vision_activity_exam.py"
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    forbidden = {
        "ctypes",
        "win32api",
        "win32gui",
        "win32con",
        "pyautogui",
        "pydirectinput",
        "keyboard",
        "mouse",
        "vision_actions",
        "vision_session",
        "vision_policy",
        "vision_bridge",
        "computer",
        "controller",
    }
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
                imported.add(alias.name.split(".")[-1])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
            imported.add(node.module.split(".")[-1])
            for alias in node.names:
                imported.add(alias.name)
    assert imported.isdisjoint(forbidden), f"Forbidden imports: {imported & forbidden}"

    root = tmp_path / "training"
    _build_full_synthetic_root(root)
    with pytest.raises(ValueError):
        vae.run(root, root / "nested_out", device="cpu")

    out = tmp_path / "cli_out"
    env = dict(os.environ)
    repo_root = str(Path(__file__).resolve().parent.parent)
    env["PYTHONPATH"] = os.pathsep.join(
        [repo_root] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "play_runtime.vision_activity_exam",
            "--root",
            str(root),
            "--out",
            str(out),
            "--device",
            "cpu",
            "--epochs",
            "4",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["status"] == "evaluated"
    assert payload["ready"] is True
    assert (out / "model.pt").is_file()
    assert (out / "evaluation.json").is_file()
    assert payload == json.loads((out / "evaluation.json").read_text(encoding="utf-8"))


def test_disk_backed_store_and_masked_supervision_no_fabricated_labels(tmp_path):
    from play_runtime import vision_activity_exam as vae

    store = vae.FrameTensorStore(max_ram_frames=2)
    try:
        samples = [
            np.full((3, vae.IMG_H, vae.IMG_W), fill_value=i * 40, dtype=np.uint8)
            for i in range(5)
        ]
        indices = [store.add(arr) for arr in samples]
        assert store._disk_dir is not None
        for idx, expected in zip(indices, samples):
            assert np.array_equal(store.get(idx), expected)
    finally:
        store.close()

    ui_mask = vae._action_mask_for_group("ui_recordings", has_ctrl_field=True)
    for name, allowed in zip(vae.ACTION_VOCAB, ui_mask):
        if name in vae.UI_BUTTONS or name == "ctrl":
            assert allowed is True
        else:
            assert allowed is False

    sess_mask = vae._action_mask_for_group("sessions", has_ctrl_field=False)
    for name, allowed in zip(vae.ACTION_VOCAB, sess_mask):
        if name == "ctrl":
            assert allowed is False
        else:
            assert allowed is True

    root = tmp_path / "training"
    out = tmp_path / "out_triple_skip"
    _build_full_synthetic_root(root)
    first = vae.run(root, out, device="cpu", epochs=4, batch_size=8)
    second = vae.run(root, out, device="cpu", epochs=4, batch_size=8)
    third = vae.run(root, out, device="cpu", epochs=4, batch_size=8)
    assert first["status"] == "evaluated"
    assert second["status"] == "skipped_unchanged"
    assert third["status"] == "skipped_unchanged"
    assert first["model_sha256"] == second["model_sha256"] == third["model_sha256"]


def test_excludes_town_exam_and_accepts_waypoint_roi_mask(tmp_path):
    from play_runtime import vision_activity_exam as vae

    root = tmp_path / "training"
    exp_root = tmp_path / "ui-navigation"
    out = exp_root / "activity"
    _build_full_synthetic_root(root)

    held_town_id = _hex32(970)
    held_town_rows = [
        (
            {
                "version": 1,
                "session_id": held_town_id,
                "t": 1.0 + i * 0.1,
                "utc_ms": 1766900000000 + i * 100,
                "zone": "Town",
                "actions": ["move_up"],
                "cursor": [0.55, 0.45],
                "kind": "town_move",
                "context": ["town", "town_move"],
                "activity": ["action"],
            },
            _encode_jpg(_make_masked_frame("town_move", i, seed=970)),
        )
        for i in range(4)
    ]
    held_town_hashes = _write_manifest_folder(root / "town_recordings" / held_town_id, held_town_rows)
    town_exam_dir = exp_root / "town" / "town_exam"
    town_exam_dir.mkdir(parents=True, exist_ok=True)
    town_idx = {
        "version": 1,
        "sessions": [held_town_id],
        "files": {f"{held_town_id}/frames/{i + 1:08d}.jpg": h for i, h in enumerate(held_town_hashes)},
    }
    (town_exam_dir / "index.json").write_text(json.dumps(town_idx, sort_keys=True), encoding="utf-8")

    wp_id = _hex32(971)
    wp_rows = []
    for i in range(4):
        img = _make_masked_frame("waypoint", i, seed=971)
        img[260:420, 220:400] = (180, 140, 60)
        img[448:, :448] = 0
        img[240:, :208] = 0
        wp_rows.append((
            {
                "version": 1,
                "session_id": wp_id,
                "t": 2.0 + i * 0.1,
                "utc_ms": 1766900010000 + i * 100,
                "zone": "Town",
                "actions": ["mouse_left"] if i == 2 else [],
                "cursor": [0.55, 0.35],
                "kind": "waypoint",
                "context": ["waypoint"],
                "activity": ["scene", "cursor"],
            },
            _encode_jpg(img),
        ))
    _write_manifest_folder(root / "activity_recordings" / wp_id, wp_rows)

    summary = vae.run(root, out, device="cpu", epochs=4, batch_size=8)
    all_used = (
        set(summary["splits"]["train_sessions"])
        | set(summary["splits"]["tuning_sessions"])
        | set(summary["splits"]["exam_sessions"])
    )
    assert f"town_recordings/{held_town_id}" not in all_used
    assert f"activity_recordings/{wp_id}" in all_used
    assert "waypoint" in summary["by_kind"]
    assert summary["exclusions"]["counts"]["unmasked_frames"] == 0


def test_tiny_cap_full_first_pass_covers_all_fit_rows_even_if_best_epoch_1(tmp_path):
    from play_runtime import vision_activity_exam as vae

    root = tmp_path / "training_coverage"
    out = tmp_path / "out_coverage"
    seed = 2000

    for i in range(6):
        rows = []
        base_t = 100.0 + i * 50.0
        for step in range(40):
            actions = ["move_right"] if step % 2 == 0 else ["move_up"]
            cursor = [0.60 + (step % 5) * 0.04, 0.40]
            raw = _encode_jpg(_make_masked_frame("field_move", step, seed=seed + step, cursor=cursor))
            rows.append((
                {"t": round(base_t + step * 0.1, 4), "actions": actions, "cursor": cursor, "segment": 1},
                raw,
            ))
        seed += 50
        _write_manifest_folder(root / "sessions" / f"sess_cov_move_{i:02d}", rows)

    for i in range(6):
        sid = _hex32(3000 + i)
        rows = []
        base_t = 600.0 + i * 50.0
        for step in range(36):
            actions = ["mouse_left"] if step % 3 == 0 else []
            cursor = [0.68, 0.45]
            raw = _encode_jpg(_make_masked_frame("vendor", step, seed=seed + step, cursor=cursor))
            rows.append((
                {
                    "version": 1,
                    "session_id": sid,
                    "t": round(base_t + step * 0.1, 4),
                    "utc_ms": 1766950000000 + i * 10000 + step * 100,
                    "zone": "Town",
                    "actions": actions,
                    "cursor": cursor,
                    "kind": "vendor",
                    "context": ["vendor"],
                    "activity": ["action" if actions else "scene"],
                },
                raw,
            ))
        seed += 50
        _write_manifest_folder(root / "activity_recordings" / sid, rows)

    real_eval = vae._evaluate_model
    eval_calls = {"n": 0}

    def force_epoch1_best(model, sequences, store, kinds, device):
        res = real_eval(model, sequences, store, kinds, device)
        eval_calls["n"] += 1
        if eval_calls["n"] == 1:
            res["composite_score"] = 0.99
        elif eval_calls["n"] in (2, 3):
            res["composite_score"] = 0.40
        return res

    real_collate = vae._collate_windows
    optimized_session_keys: set[str] = set()
    optimized_frame_pairs: set[tuple[str, str]] = set()

    def spy_collate(windows, store, kind_to_idx):
        if any(getattr(f, "fit_frame_id", -1) >= 0 for w in windows for f in w):
            for w in windows:
                for f in w:
                    optimized_session_keys.add(f.session_key)
                    optimized_frame_pairs.add((f.session_key, f.frame_rel))
        return real_collate(windows, store, kind_to_idx)

    with (
        mock.patch.object(vae, "_evaluate_model", side_effect=force_epoch1_best),
        mock.patch.object(vae, "_collate_windows", side_effect=spy_collate),
    ):
        summary = vae.run(
            root,
            out,
            device="cpu",
            epochs=3,
            batch_size=2,
            max_windows_per_epoch=2,
        )

    assert summary["status"] == "evaluated"
    assert summary["ready"] is True

    training = summary["training"]
    assert training["best_epoch"] == 1
    assert training["full_first_pass_guaranteed"] is True
    assert training["first_pass_windows"] > 2
    assert training["total_fit_frames"] == summary["fit_frames"]
    assert summary["fit_frames"] == summary["train_frames"]
    assert summary["tuning_frames"] > 0
    assert summary["exam_frames"] == summary["heldout_exam_frames"]
    assert summary["exam_frames"] > 0

    assert training["unique_fit_frames_optimized"] == summary["fit_frames"]
    assert training["fit_frame_coverage"] == 1.0
    assert training["selected_epoch_unique_fit_frames"] == summary["fit_frames"]
    assert training["selected_epoch_fit_coverage"] == 1.0
    assert summary["unique_fit_frames_optimized"] == summary["fit_frames"]
    assert summary["fit_frame_coverage"] == 1.0
    assert summary["optimization_windows"] == training["total_optimization_windows"]
    assert len(optimized_frame_pairs) == summary["fit_frames"]

    hist = training["epoch_history"]
    assert len(hist) == 3
    assert hist[0]["pass_type"] == "full_first_pass"
    assert hist[0]["optimization_windows"] == training["first_pass_windows"]
    assert hist[0]["unique_fit_frames_in_epoch"] == summary["fit_frames"]
    assert hist[0]["cumulative_fit_coverage"] == 1.0
    assert hist[1]["pass_type"] == "capped_refinement"
    assert hist[1]["optimization_windows"] == 2
    assert hist[2]["pass_type"] == "capped_refinement"
    assert hist[2]["optimization_windows"] == 2
    assert training["refinement_epochs_capped"] == 2

    fit_s = set(summary["splits"]["fit_sessions"])
    tuning_s = set(summary["splits"]["tuning_sessions"])
    exam_s = set(summary["splits"]["exam_sessions"])
    assert fit_s == set(summary["splits"]["train_sessions"])
    assert fit_s and tuning_s and exam_s
    assert optimized_session_keys == fit_s
    assert optimized_session_keys.isdisjoint(tuning_s)
    assert optimized_session_keys.isdisjoint(exam_s)
    assert sum(v["train_frames"] for v in summary["by_kind"].values()) == summary["fit_frames"]
    assert sum(v["tuning_frames"] for v in summary["by_kind"].values()) == summary["tuning_frames"]
    assert sum(v["exam_frames"] for v in summary["by_kind"].values()) == summary["exam_frames"]


def test_field_idle_not_falsely_assigned_activity(tmp_path):
    from play_runtime import vision_activity_exam as vae

    root = tmp_path / "training_field_idle"
    out = tmp_path / "out_field_idle"
    _build_full_synthetic_root(root)

    afk_scene_id = _hex32(4001)
    afk_scene_rows = [
        (
            {
                "version": 1,
                "session_id": afk_scene_id,
                "t": 10.0 + i * 0.1,
                "utc_ms": 1766960000000 + i * 100,
                "zone": "Clearfell",
                "actions": [],
                "cursor": [0.50, 0.50],
                "kind": "field",
                "context": ["field"],
                "activity": ["scene"],
            },
            _encode_jpg(_make_masked_frame("field", i, seed=4001)),
        )
        for i in range(6)
    ]
    _write_manifest_folder(root / "activity_recordings" / afk_scene_id, afk_scene_rows)

    fake_ctx_id = _hex32(4002)
    fake_ctx_rows = [
        (
            {
                "version": 1,
                "session_id": fake_ctx_id,
                "t": 20.0 + i * 0.1,
                "utc_ms": 1766960010000 + i * 100,
                "zone": "Clearfell",
                "actions": [],
                "cursor": [0.50, 0.50],
                "kind": "field",
                "context": ["field_idle"],
                "activity": ["action"],
            },
            _encode_jpg(_make_masked_frame("field", i, seed=4002)),
        )
        for i in range(5)
    ]
    _write_manifest_folder(root / "activity_recordings" / fake_ctx_id, fake_ctx_rows)

    field_bracket_id = _hex32(4003)
    field_bracket_rows = []
    for i in range(14):
        moving = 6 <= i <= 7
        field_bracket_rows.append((
            {
                "version": 1,
                "session_id": field_bracket_id,
                "t": 30.0 + i * 0.1,
                "utc_ms": 1766960020000 + i * 100,
                "zone": "Clearfell",
                "actions": ["move_right"] if moving else [],
                "cursor": [0.50, 0.50],
                "kind": "field",
                "context": ["field"],
                "activity": ["action"] if moving else ["context"],
            },
            _encode_jpg(_make_masked_frame("field", i, seed=4003)),
        ))
    _write_manifest_folder(root / "activity_recordings" / field_bracket_id, field_bracket_rows)

    summary = vae.run(root, out, device="cpu", epochs=4, batch_size=8)
    all_used = (
        set(summary["splits"]["fit_sessions"])
        | set(summary["splits"]["tuning_sessions"])
        | set(summary["splits"]["exam_sessions"])
    )
    assert f"activity_recordings/{afk_scene_id}" not in all_used
    assert f"activity_recordings/{fake_ctx_id}" not in all_used
    assert f"activity_recordings/{field_bracket_id}" in all_used
    assert summary["exclusions"]["counts"]["pure_idle_sessions"] >= 2
    assert summary["exclusions"]["counts"]["pure_idle_frames"] >= 17
    assert "combat_context" not in summary["by_kind"]
    field_stats = summary["by_kind"]["field"]
    assert field_stats["train_frames"] + field_stats["tuning_frames"] + field_stats["exam_frames"] == 8



