import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np


def _make_town_frame(scene_id, *, variant=0, marker_xy=(480, 220), color=(230, 200, 60), shape="circle"):
    rng = np.random.default_rng(1000 + scene_id * 97 + variant * 13)
    img = np.zeros((576, 960, 3), dtype=np.uint8)
    base_b = 20 + (scene_id * 29) % 70
    base_g = 24 + (scene_id * 43) % 70
    base_r = 28 + (scene_id * 53) % 70
    img[:, :, 0] = base_b
    img[:, :, 1] = base_g
    img[:, :, 2] = base_r

    band_y = 60 + (scene_id * 73) % 240
    cv2.rectangle(img, (460, band_y), (920, min(540, band_y + 110)), (base_b + 35, base_g + 25, base_r + 15), -1)

    grid_x = 460 + (scene_id * 67) % 340
    cv2.rectangle(img, (grid_x, 30), (min(940, grid_x + 120), 210), (base_b + 50, base_g + 40, base_r + 30), -1)

    mx, my = marker_xy
    if shape == "circle":
        cv2.circle(img, (mx, my), 46, color, -1)
        cv2.circle(img, (mx, my), 54, (255, 255, 255), 3)
    elif shape == "box":
        cv2.rectangle(img, (mx - 55, my - 35), (mx + 55, my + 35), color, -1)
        cv2.rectangle(img, (mx - 60, my - 40), (mx + 60, my + 40), (255, 255, 255), 3)
    else:
        pts = np.array([[mx, my - 50], [mx - 50, my + 40], [mx + 50, my + 40]], dtype=np.int32)
        cv2.fillPoly(img, [pts], color)

    noise = rng.integers(-3, 4, size=img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    img[245:, :435] = 0
    return img


def _encode_jpg(img, quality=92):
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    assert ok
    return buf.tobytes()


def _hex32(seed):
    return hashlib.sha256(f"town-session-{seed}".encode("utf-8")).hexdigest()[:32]


def _write_town_session(rec_root, session_id, rows_with_imgs):
    s_dir = rec_root / session_id
    f_dir = s_dir / "frames"
    f_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    hashes = []
    for idx, (row_spec, img) in enumerate(rows_with_imgs, start=1):
        row = dict(row_spec)
        row.setdefault("version", 1)
        row.setdefault("session_id", session_id)
        if img is not None:
            rel = row.get("frame") or f"frames/{idx:08d}.jpg"
            row["frame"] = rel
            raw = img if isinstance(img, bytes) else _encode_jpg(img)
            (s_dir / rel).write_bytes(raw)
            hashes.append(hashlib.sha256(raw).hexdigest())
        lines.append(json.dumps(row, ensure_ascii=False))
    (s_dir / "manifest.jsonl").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return s_dir, hashes


def _build_proven_route_rows(
    session_id,
    source_zone,
    target_zone,
    *,
    variant,
    start_t=10.0,
    start_utc_ms=1760000000000,
    route_offset=0,
    open_cursor=(0.68, 0.34),
    select_cursor=(0.76, 0.42),
    include_moves=True,
    verified=True,
    quest_target=None,
):
    rows = []
    t = start_t
    utc = start_utc_ms
    if include_moves:
        move_specs = [
            (["move_up"], 1 + route_offset * 10, (540, 140), (240, 210, 50), "circle"),
            (["move_up", "move_right"], 2 + route_offset * 10, (700, 140), (60, 230, 210), "box"),
            (["move_right"], 3 + route_offset * 10, (820, 280), (80, 120, 245), "tri"),
        ]
        for actions, scene_id, marker_xy, color, shape in move_specs:
            img = _make_town_frame(scene_id, variant=variant, marker_xy=marker_xy, color=color, shape=shape)
            row = dict(
                version=1,
                session_id=session_id,
                t=round(t, 4),
                utc_ms=utc,
                zone=source_zone,
                kind="town_move",
                actions=actions,
                cursor=None,
                target=None,
            )
            if quest_target is not None:
                row["quest_target"] = quest_target
            rows.append((row, img))
            t += 0.25
            utc += 250

    open_t = round(t, 4)
    open_img = _make_town_frame(
        4 + route_offset * 10,
        variant=variant,
        marker_xy=(int(open_cursor[0] * 960), int(open_cursor[1] * 576)),
        color=(250, 180, 40),
        shape="box",
    )
    open_row = dict(
        version=1,
        session_id=session_id,
        t=open_t,
        utc_ms=utc,
        zone=source_zone,
        kind="waypoint_open",
        actions=["mouse_left"],
        cursor=[open_cursor[0], open_cursor[1]],
        target=None,
    )
    if quest_target is not None:
        open_row["quest_target"] = quest_target
    rows.append((open_row, open_img))
    t += 0.5
    utc += 500

    select_t = round(t, 4)
    select_img = _make_town_frame(
        5 + route_offset * 10,
        variant=variant,
        marker_xy=(int(select_cursor[0] * 960), int(select_cursor[1] * 576)),
        color=(50, 240, 140),
        shape="circle",
    )
    select_row = dict(
        version=1,
        session_id=session_id,
        t=select_t,
        utc_ms=utc,
        zone=source_zone,
        kind="waypoint_select",
        actions=["mouse_left"],
        cursor=[select_cursor[0], select_cursor[1]],
        target=target_zone,
    )
    if quest_target is not None:
        select_row["quest_target"] = quest_target
    rows.append((select_row, select_img))
    t += 1.2
    utc += 1200

    tr_img = _make_town_frame(6 + route_offset * 10, variant=variant, marker_xy=(620, 320), color=(200, 90, 220))
    tr_row = dict(
        version=1,
        session_id=session_id,
        t=round(t, 4),
        utc_ms=utc,
        zone=target_zone,
        kind="area_transition",
        actions=[],
        cursor=None,
        target=target_zone,
        from_zone=source_zone,
        open_t=open_t,
        select_t=select_t,
        verified=verified,
    )
    if quest_target is not None:
        tr_row["quest_target"] = quest_target
    rows.append((tr_row, tr_img))
    return rows


def _pin_v1_exam_with_raw(root, session_name, raw_jpg):
    from play_runtime import vision_exam

    s_dir = root / "sessions" / session_name
    f_dir = s_dir / "frames"
    f_dir.mkdir(parents=True, exist_ok=True)
    (f_dir / "frame_00000.jpg").write_bytes(raw_jpg)
    row = dict(t=1.0, frame="frames/frame_00000.jpg", actions=["move_up"], cursor=[0.5, 0.5], segment=1)
    (s_dir / "manifest.jsonl").write_bytes((json.dumps(row) + "\n").encode("utf-8"))
    vision_exam.ensure(
        root,
        dict(
            train_sessions=["other_placeholder"],
            validation_sessions=[session_name],
            validation_frames=1,
        ),
    )


def _pin_v2_exam_with_raw(root, session_name, raw_jpg):
    from play_runtime import vision_exam_v2

    base = root / "vision_exam_v2"
    part_dir = base / "part_a"
    (part_dir / "frames").mkdir(parents=True, exist_ok=True)
    (part_dir / "frames" / "frame_00000.jpg").write_bytes(raw_jpg)
    row = dict(t=1.0, frame="frames/frame_00000.jpg", actions=["move_up"], cursor=[0.5, 0.5], segment=1)
    (part_dir / "manifest.jsonl").write_bytes((json.dumps(row) + "\n").encode("utf-8"))
    index = vision_exam_v2._scan(base, ["part_a"])
    digest = hashlib.sha256(raw_jpg).hexdigest()
    state = dict(
        seen=[session_name.casefold()],
        hashes=[digest],
        parts=[
            dict(
                name="part_a",
                index=index,
                events=1,
                excluded=[digest],
                session=session_name,
                offset=0,
            )
        ],
    )
    record = dict(state=state, sha256=vision_exam_v2._digest(vision_exam_v2._encode(state)))
    (base / "selection.json").write_bytes(vision_exam_v2._encode(record))


class VisionTownExamTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.root = self.tmp / "training"
        self.rec_root = self.root / "town_recordings"
        self.rec_root.mkdir(parents=True)
        self.out = self.tmp / "town_out"

    def _populate_two_routes(self):
        for i in range(4):
            sid = _hex32(f"routeA-{i}")
            rows = _build_proven_route_rows(
                sid,
                "클리어펠 야영지",
                "진흙 토굴",
                variant=i + 1,
                start_t=10.0 + i * 5.0,
                start_utc_ms=1760000000000 + i * 10000,
                route_offset=0,
                open_cursor=(0.68, 0.34),
                select_cursor=(0.76, 0.42),
                quest_target="포식자",
            )
            _write_town_session(self.rec_root, sid, rows)

        for i in range(3):
            sid = _hex32(f"routeB-{i}")
            rows = _build_proven_route_rows(
                sid,
                "클리어펠 야영지",
                "오검 농지",
                variant=20 + i,
                start_t=50.0 + i * 5.0,
                start_utc_ms=1760000100000 + i * 10000,
                route_offset=1,
                open_cursor=(0.64, 0.36),
                select_cursor=(0.82, 0.58),
            )
            _write_town_session(self.rec_root, sid, rows)

    def test_end_to_end_ready_training_frozen_exam_and_goal_conditioned_infer(self):
        from play_runtime import vision_town_exam as town

        self._populate_two_routes()
        summary = town.run(self.root, self.out, "cpu")
        serialized = json.dumps(summary, ensure_ascii=False, allow_nan=False)
        self.assertIsInstance(serialized, str)

        self.assertEqual(summary["status"], "ready")
        self.assertGreaterEqual(summary["train_sessions"], 2)
        self.assertGreaterEqual(summary["train_transitions"], 2)
        self.assertGreaterEqual(summary["exam_transitions"], 2)
        self.assertRegex(summary["model_sha256"], r"^[0-9a-f]{64}$")
        self.assertRegex(summary["exam_id"], r"^[0-9a-f]{64}$")

        inf_path = self.out / "inference.json"
        eval_path = self.out / "evaluation.json"
        self.assertTrue(inf_path.is_file())
        self.assertTrue(eval_path.is_file())
        self.assertEqual(hashlib.sha256(inf_path.read_bytes()).hexdigest(), summary["model_sha256"])

        eval_doc = json.loads(eval_path.read_text(encoding="utf-8"))
        self.assertEqual(eval_doc["status"], "ready")
        self.assertEqual(eval_doc["exam_id"], summary["exam_id"])
        self.assertEqual(eval_doc["model_sha256"], summary["model_sha256"])

        for kind in ("town_move", "waypoint_open", "waypoint_select"):
            self.assertIn(kind, summary["metrics_by_kind"])
            m = summary["metrics_by_kind"][kind]
            self.assertTrue(m["approved"], msg=f"{kind} not approved: {m}")
            self.assertGreaterEqual(m["action_accuracy"], 0.8)
            if kind in ("waypoint_open", "waypoint_select"):
                self.assertIsNotNone(m["click_coord_accuracy"])
                self.assertGreaterEqual(m["click_coord_accuracy"], 0.8)

        self.assertGreaterEqual(summary["metrics_by_kind"]["town_move"]["sequence_accuracy"], 0.8)

        q_move_1 = _make_town_frame(1, variant=99, marker_xy=(540, 140), color=(240, 210, 50), shape="circle")
        pred_move_1 = town.infer(self.out, q_move_1, "클리어펠 야영지", "진흙 토굴", kind="town_move")
        self.assertIsNotNone(pred_move_1)
        self.assertEqual(set(pred_move_1.keys()), {"kind", "zone", "target", "actions", "cursor", "confidence"})
        self.assertEqual(pred_move_1["kind"], "town_move")
        self.assertEqual(pred_move_1["zone"], "클리어펠 야영지")
        self.assertEqual(pred_move_1["target"], "진흙 토굴")
        self.assertEqual(pred_move_1["actions"], ["move_up"])
        self.assertIsNone(pred_move_1["cursor"])
        self.assertIsInstance(pred_move_1["confidence"], float)
        self.assertGreaterEqual(pred_move_1["confidence"], 0.0)
        self.assertLessEqual(pred_move_1["confidence"], 1.0)

        q_move_2 = _make_town_frame(2, variant=99, marker_xy=(700, 140), color=(60, 230, 210), shape="box")
        pred_move_2 = town.infer(self.out, q_move_2, "클리어펠 야영지", "진흙 토굴", kind="town_move")
        self.assertIsNotNone(pred_move_2)
        self.assertEqual(pred_move_2["actions"], ["move_up", "move_right"])

        q_open = _make_town_frame(4, variant=99, marker_xy=(int(0.68 * 960), int(0.34 * 576)), color=(250, 180, 40), shape="box")
        pred_open = town.infer(self.out, q_open, "클리어펠 야영지", "진흙 토굴", kind="waypoint_open")
        self.assertIsNotNone(pred_open)
        self.assertEqual(pred_open["actions"], ["mouse_left"])
        self.assertIsInstance(pred_open["cursor"], list)
        self.assertEqual(len(pred_open["cursor"]), 2)
        self.assertAlmostEqual(pred_open["cursor"][0], 0.68, delta=0.03)
        self.assertAlmostEqual(pred_open["cursor"][1], 0.34, delta=0.03)

        q_sel_a = _make_town_frame(5, variant=99, marker_xy=(int(0.76 * 960), int(0.42 * 576)), color=(50, 240, 140), shape="circle")
        pred_sel_a = town.infer(self.out, q_sel_a, "클리어펠 야영지", "진흙 토굴", kind="waypoint_select")
        self.assertIsNotNone(pred_sel_a)
        self.assertEqual(pred_sel_a["actions"], ["mouse_left"])
        self.assertAlmostEqual(pred_sel_a["cursor"][0], 0.76, delta=0.03)
        self.assertAlmostEqual(pred_sel_a["cursor"][1], 0.42, delta=0.03)

        q_sel_b = _make_town_frame(15, variant=99, marker_xy=(int(0.82 * 960), int(0.58 * 576)), color=(50, 240, 140), shape="circle")
        pred_sel_b = town.infer(self.out, q_sel_b, "클리어펠 야영지", "오검 농지", kind="waypoint_select")
        self.assertIsNotNone(pred_sel_b)
        self.assertEqual(pred_sel_b["actions"], ["mouse_left"])
        self.assertAlmostEqual(pred_sel_b["cursor"][0], 0.82, delta=0.03)
        self.assertAlmostEqual(pred_sel_b["cursor"][1], 0.58, delta=0.03)

        self.assertIsNone(town.infer(self.out, q_sel_a, "클리어펠 야영지", "오검 농지", kind="waypoint_select"))
        self.assertIsNone(town.infer(self.out, q_sel_a, "아르듀라 카라반", "진흙 토굴", kind="waypoint_select"))
        self.assertIsNone(town.infer(self.out, q_sel_a, "클리어펠 야영지", "진흙 토굴", kind="area_transition"))

        summary2 = town.run(self.root, self.out, "cpu")
        self.assertEqual(summary2["exam_id"], summary["exam_id"])
        self.assertEqual(summary2["splits"]["exam_sessions"], summary["splits"]["exam_sessions"])

    def test_click_alone_unverified_or_mismatched_transition_never_proven(self):
        from play_runtime import vision_town_exam as town

        for i in range(3):
            sid = _hex32(f"click-only-{i}")
            rows = _build_proven_route_rows(sid, "클리어펠 야영지", "진흙 토굴", variant=i + 1)
            _write_town_session(self.rec_root, sid, rows[:-1])

        sid_unverified = _hex32("unverified")
        rows_unv = _build_proven_route_rows(sid_unverified, "클리어펠 야영지", "진흙 토굴", variant=10, verified=False)
        _write_town_session(self.rec_root, sid_unverified, rows_unv)

        sid_mismatch_target = _hex32("mismatch-target")
        rows_mt = _build_proven_route_rows(sid_mismatch_target, "클리어펠 야영지", "진흙 토굴", variant=11)
        rows_mt[-1][0]["zone"] = "오검 농지"
        _write_town_session(self.rec_root, sid_mismatch_target, rows_mt)

        sid_mismatch_source = _hex32("mismatch-source")
        rows_ms = _build_proven_route_rows(sid_mismatch_source, "클리어펠 야영지", "진흙 토굴", variant=12)
        rows_ms[-1][0]["from_zone"] = "다른 마을"
        _write_town_session(self.rec_root, sid_mismatch_source, rows_ms)

        sid_bad_t = _hex32("bad-open-t")
        rows_bt = _build_proven_route_rows(sid_bad_t, "클리어펠 야영지", "진흙 토굴", variant=13)
        rows_bt[-1][0]["open_t"] = 999.0
        _write_town_session(self.rec_root, sid_bad_t, rows_bt)

        sid_bad_sel_t = _hex32("bad-sel-t")
        rows_bst = _build_proven_route_rows(sid_bad_sel_t, "클리어펠 야영지", "진흙 토굴", variant=14)
        rows_bst[-1][0]["select_t"] = 999.0
        _write_town_session(self.rec_root, sid_bad_sel_t, rows_bst)

        summary = town.run(self.root, self.out, "cpu")
        self.assertEqual(summary["status"], "waiting")
        self.assertFalse(summary["allow_actions"])
        self.assertEqual(summary["train_transitions"], 0)
        self.assertEqual(summary["exam_transitions"], 0)
        self.assertTrue((self.out / "inference.json").is_file())
        self.assertTrue((self.out / "evaluation.json").is_file())

        q_open = _make_town_frame(4, variant=1, marker_xy=(int(0.68 * 960), int(0.34 * 576)), color=(250, 180, 40), shape="box")
        self.assertIsNone(town.infer(self.out, q_open, "클리어펠 야영지", "진흙 토굴", kind="waypoint_open"))

    def test_insufficient_recordings_reports_waiting_and_unvalidated_route_rejected(self):
        from play_runtime import vision_town_exam as town

        empty_out = self.tmp / "empty_out"
        empty_summary = town.run(self.root, empty_out, "cpu")
        self.assertEqual(empty_summary["status"], "waiting")
        self.assertFalse(empty_summary["allow_actions"])
        self.assertEqual(empty_summary["train_sessions"], 0)
        self.assertEqual(empty_summary["exam_transitions"], 0)
        self.assertTrue((empty_out / "inference.json").is_file())
        self.assertTrue((empty_out / "evaluation.json").is_file())

        sid0 = _hex32("single-only")
        _write_town_session(self.rec_root, sid0, _build_proven_route_rows(sid0, "클리어펠 야영지", "진흙 토굴", variant=1))
        one_out = self.tmp / "one_out"
        one_summary = town.run(self.root, one_out, "cpu")
        self.assertEqual(one_summary["status"], "waiting")
        self.assertFalse(one_summary["allow_actions"])

        for i in range(1, 3):
            sid = _hex32(f"shared-route-{i}")
            _write_town_session(self.rec_root, sid, _build_proven_route_rows(sid, "클리어펠 야영지", "진흙 토굴", variant=i + 1))

        sid_only_train = _hex32("unseen-exam-route")
        _write_town_session(
            self.rec_root,
            sid_only_train,
            _build_proven_route_rows(
                sid_only_train,
                "클리어펠 야영지",
                "붉은 골짜기",
                variant=50,
                route_offset=2,
                select_cursor=(0.55, 0.25),
            ),
        )
        summary = town.run(self.root, self.out, "cpu")
        self.assertEqual(summary["status"], "ready")
        q_ok = _make_town_frame(5, variant=99, marker_xy=(int(0.76 * 960), int(0.42 * 576)), color=(50, 240, 140), shape="circle")
        self.assertIsNotNone(town.infer(self.out, q_ok, "클리어펠 야영지", "진흙 토굴", kind="waypoint_select"))
        q_unvalidated = _make_town_frame(25, variant=50, marker_xy=(int(0.55 * 960), int(0.25 * 576)), color=(50, 240, 140), shape="circle")
        self.assertIsNone(town.infer(self.out, q_unvalidated, "클리어펠 야영지", "붉은 골짜기", kind="waypoint_select"))

    def test_excludes_old_fixed_exams_duplicates_and_rejects_tampered_frozen_exam(self):
        from play_runtime import vision_town_exam as town

        self._populate_two_routes()

        sid_v1 = _hex32("overlap-v1")
        rows_v1 = _build_proven_route_rows(sid_v1, "클리어펠 야영지", "진흙 토굴", variant=70)
        raw_v1 = _encode_jpg(rows_v1[0][1])
        rows_v1[0] = (rows_v1[0][0], raw_v1)
        _write_town_session(self.rec_root, sid_v1, rows_v1)
        _pin_v1_exam_with_raw(self.root, "legacy_v1_session", raw_v1)

        sid_v2 = _hex32("overlap-v2")
        rows_v2 = _build_proven_route_rows(sid_v2, "클리어펠 야영지", "진흙 토굴", variant=71)
        raw_v2 = _encode_jpg(rows_v2[0][1])
        rows_v2[0] = (rows_v2[0][0], raw_v2)
        _write_town_session(self.rec_root, sid_v2, rows_v2)
        _pin_v2_exam_with_raw(self.root, "legacy_v2_session", raw_v2)

        sid_dup = _hex32("duplicate-frame")
        rows_dup = _build_proven_route_rows(sid_dup, "클리어펠 야영지", "진흙 토굴", variant=72)
        existing_jpg = (self.rec_root / _hex32("routeA-0") / "frames" / "00000001.jpg").read_bytes()
        rows_dup[0] = (rows_dup[0][0], existing_jpg)
        _write_town_session(self.rec_root, sid_dup, rows_dup)

        summary = town.run(self.root, self.out, "cpu")
        self.assertEqual(summary["status"], "ready")
        used = set(summary["splits"]["train_sessions"]) | set(summary["splits"]["exam_sessions"])
        self.assertNotIn(sid_v1, used)
        self.assertNotIn(sid_v2, used)
        self.assertNotIn(sid_dup, used)
        self.assertEqual(set(summary["splits"]["train_sessions"]) & set(summary["splits"]["exam_sessions"]), set())
        self.assertGreaterEqual(summary["exclusions"]["excluded_old_exam_sessions"], 2)
        self.assertGreaterEqual(summary["exclusions"]["removed_duplicate_sessions"], 1)

        exam_index = json.loads((self.out / "town_exam" / "index.json").read_text(encoding="utf-8"))
        first_jpg = next(k for k in exam_index["files"] if k.endswith(".jpg"))
        tamper_target = self.out / "town_exam" / "sessions" / first_jpg
        tamper_target.write_bytes(tamper_target.read_bytes() + b"corrupted")
        with self.assertRaises(ValueError):
            town.run(self.root, self.out, "cpu")

    def test_rejects_visual_mismatch_ambiguity_bad_frame_and_click_coord_error(self):
        from play_runtime import vision_town_exam as town

        self._populate_two_routes()
        summary = town.run(self.root, self.out, "cpu")
        self.assertEqual(summary["status"], "ready")

        blank = np.zeros((576, 960, 3), dtype=np.uint8)
        self.assertIsNone(town.infer(self.out, blank, "클리어펠 야영지", "진흙 토굴", kind="town_move"))

        unrelated = _make_town_frame(88, variant=1, marker_xy=(880, 480), color=(20, 250, 250), shape="tri")
        self.assertIsNone(town.infer(self.out, unrelated, "클리어펠 야영지", "진흙 토굴", kind="town_move"))
        self.assertIsNone(town.infer(self.out, unrelated, "클리어펠 야영지", "진흙 토굴", kind="waypoint_open"))

        bad_shape = np.zeros((100, 100, 3), dtype=np.uint8)
        self.assertIsNone(town.infer(self.out, bad_shape, "클리어펠 야영지", "진흙 토굴", kind="town_move"))
        bad_dtype = np.zeros((576, 960, 3), dtype=np.float32)
        self.assertIsNone(town.infer(self.out, bad_dtype, "클리어펠 야영지", "진흙 토굴", kind="town_move"))

        amb_root = self.tmp / "amb_training"
        amb_rec = amb_root / "town_recordings"
        amb_rec.mkdir(parents=True)
        amb_out = self.tmp / "amb_out"
        for i in range(4):
            sid = _hex32(f"amb-{i}")
            rows = _build_proven_route_rows(sid, "클리어펠 야영지", "진흙 토굴", variant=i + 1)
            conflict_img = _make_town_frame(1, variant=100 + i, marker_xy=(540, 140), color=(240, 210, 50), shape="circle")
            rows[0] = (dict(rows[0][0], actions=["move_up"] if i % 2 == 0 else ["move_down"]), conflict_img)
            _write_town_session(amb_rec, sid, rows)

        amb_summary = town.run(amb_root, amb_out, "cpu")
        q_conflict = _make_town_frame(1, variant=100, marker_xy=(540, 140), color=(240, 210, 50), shape="circle")
        self.assertIsNone(town.infer(amb_out, q_conflict, "클리어펠 야영지", "진흙 토굴", kind="town_move"))
        self.assertLess(amb_summary["metrics_by_kind"]["town_move"]["action_accuracy"], 0.9)

        coord_root = self.tmp / "coord_training"
        coord_rec = coord_root / "town_recordings"
        coord_rec.mkdir(parents=True)
        coord_out = self.tmp / "coord_out"
        for i in range(4):
            sid = _hex32(f"coord-{i}")
            sel_cursor = (0.76, 0.42) if i % 2 == 0 else (0.52, 0.72)
            rows = _build_proven_route_rows(sid, "클리어펠 야영지", "진흙 토굴", variant=i + 1, select_cursor=sel_cursor)
            same_sel_img = _make_town_frame(5, variant=200 + i, marker_xy=(700, 300), color=(50, 240, 140), shape="circle")
            rows[-2] = (rows[-2][0], same_sel_img)
            _write_town_session(coord_rec, sid, rows)

        coord_summary = town.run(coord_root, coord_out, "cpu")
        self.assertFalse(coord_summary["metrics_by_kind"]["waypoint_select"]["approved"])
        q_coord = _make_town_frame(5, variant=200, marker_xy=(700, 300), color=(50, 240, 140), shape="circle")
        self.assertIsNone(town.infer(coord_out, q_coord, "클리어펠 야영지", "진흙 토굴", kind="waypoint_select"))

    def test_infer_verifies_sha_metrics_and_safe_files(self):
        from play_runtime import vision_town_exam as town

        self._populate_two_routes()
        town.run(self.root, self.out, "cpu")
        q_open = _make_town_frame(4, variant=99, marker_xy=(int(0.68 * 960), int(0.34 * 576)), color=(250, 180, 40), shape="box")
        self.assertIsNotNone(town.infer(self.out, q_open, "클리어펠 야영지", "진흙 토굴", kind="waypoint_open"))

        inf_path = self.out / "inference.json"
        eval_path = self.out / "evaluation.json"
        orig_inf = inf_path.read_bytes()
        orig_eval = eval_path.read_bytes()

        inf_path.write_bytes(orig_inf + b" ")
        self.assertIsNone(town.infer(self.out, q_open, "클리어펠 야영지", "진흙 토굴", kind="waypoint_open"))
        inf_path.write_bytes(orig_inf)

        tampered_eval = json.loads(orig_eval.decode("utf-8"))
        tampered_eval["metrics_by_kind"]["waypoint_open"]["click_coord_accuracy"] = 0.1
        eval_path.write_bytes(json.dumps(tampered_eval, ensure_ascii=False).encode("utf-8"))
        self.assertIsNone(town.infer(self.out, q_open, "클리어펠 야영지", "진흙 토굴", kind="waypoint_open"))

        tampered_eval2 = json.loads(orig_eval.decode("utf-8"))
        tampered_eval2["status"] = "waiting"
        eval_path.write_bytes(json.dumps(tampered_eval2, ensure_ascii=False).encode("utf-8"))
        self.assertIsNone(town.infer(self.out, q_open, "클리어펠 야영지", "진흙 토굴", kind="waypoint_open"))

        eval_path.write_bytes(b'{"status": "ready", "status": "ready"}')
        self.assertIsNone(town.infer(self.out, q_open, "클리어펠 야영지", "진흙 토굴", kind="waypoint_open"))

        eval_path.write_bytes(b'{"status": "ready", "val": NaN}')
        self.assertIsNone(town.infer(self.out, q_open, "클리어펠 야영지", "진흙 토굴", kind="waypoint_open"))

        tampered_exam = json.loads(orig_eval.decode("utf-8"))
        tampered_exam["exam_id"] = "0" * 64
        eval_path.write_bytes(json.dumps(tampered_exam, ensure_ascii=False).encode("utf-8"))
        self.assertIsNone(town.infer(self.out, q_open, "클리어펠 야영지", "진흙 토굴", kind="waypoint_open"))

        tampered_route_metric = json.loads(orig_eval.decode("utf-8"))
        rkey = "클리어펠 야영지\u2192진흙 토굴"
        tampered_route_metric["metrics_by_route"][rkey]["by_kind"]["waypoint_open"]["action_accuracy"] = 0.99
        eval_path.write_bytes(json.dumps(tampered_route_metric, ensure_ascii=False).encode("utf-8"))
        self.assertIsNone(town.infer(self.out, q_open, "클리어펠 야영지", "진흙 토굴", kind="waypoint_open"))

        eval_path.write_bytes(orig_eval)
        self.assertIsNotNone(town.infer(self.out, q_open, "클리어펠 야영지", "진흙 토굴", kind="waypoint_open"))

    def test_multi_transition_session_and_out_inside_root_guard(self):
        from play_runtime import vision_town_exam as town

        for i in range(4):
            sid = _hex32(f"multi-{i}")
            part1 = _build_proven_route_rows(
                sid,
                "클리어펠 야영지",
                "진흙 토굴",
                variant=i + 1,
                start_t=10.0,
                start_utc_ms=1760000000000 + i * 50000,
                route_offset=0,
                open_cursor=(0.68, 0.34),
                select_cursor=(0.76, 0.42),
            )
            part2 = _build_proven_route_rows(
                sid,
                "아르듀라 카라반",
                "데샤르",
                variant=i + 1,
                start_t=40.0,
                start_utc_ms=1760000020000 + i * 50000,
                route_offset=3,
                open_cursor=(0.60, 0.30),
                select_cursor=(0.72, 0.50),
            )
            _write_town_session(self.rec_root, sid, part1 + part2)

        with self.assertRaises(ValueError):
            town.run(self.root, self.root / "bad_nested_out", "cpu")

        summary = town.run(self.root, self.out, "cpu")
        self.assertEqual(summary["status"], "ready")
        self.assertEqual(summary["train_transitions"] + summary["exam_transitions"], 8)

        sid_new = _hex32("multi-extra")
        extra_rows = _build_proven_route_rows(
            sid_new,
            "클리어펠 야영지",
            "진흙 토굴",
            variant=90,
            start_t=10.0,
            start_utc_ms=1760009000000,
            route_offset=0,
            open_cursor=(0.68, 0.34),
            select_cursor=(0.76, 0.42),
        )
        _write_town_session(self.rec_root, sid_new, extra_rows)
        summary2 = town.run(self.root, self.out, "cpu")
        self.assertEqual(summary2["exam_id"], summary["exam_id"])
        self.assertEqual(summary2["exam_transitions"], summary["exam_transitions"])
        self.assertEqual(summary2["train_sessions"], summary["train_sessions"] + 1)
        self.assertEqual(summary2["train_transitions"], summary["train_transitions"] + 1)

    def test_accepts_recorder_empty_actions_on_waypoint_open_and_emits_mouse_left(self):
        from play_runtime import vision_town_exam as town

        for i in range(3):
            sid = _hex32(f"wp-open-empty-{i}")
            rows = _build_proven_route_rows(
                sid,
                "지구라트 야영지",
                "밀림 유적",
                variant=i + 1,
                start_t=10.0 + i * 5.0,
                start_utc_ms=1760000000000 + i * 10000,
                open_cursor=(0.45, 0.35),
                select_cursor=(0.42, 0.38),
            )
            rows[-3] = (dict(rows[-3][0], actions=[]), rows[-3][1])
            _write_town_session(self.rec_root, sid, rows)

        summary = town.run(self.root, self.out, "cpu")
        self.assertEqual(summary["status"], "ready")
        self.assertEqual(summary["model_path"], "inference.json")
        self.assertTrue(summary["metrics_by_kind"]["waypoint_open"]["approved"])
        q_open = _make_town_frame(4, variant=99, marker_xy=(int(0.45 * 960), int(0.35 * 576)), color=(250, 180, 40), shape="box")
        pred = town.infer(self.out, q_open, "지구라트 야영지", "밀림 유적", kind="waypoint_open")
        self.assertIsNotNone(pred)
        self.assertEqual(pred["actions"], ["mouse_left"])
        self.assertAlmostEqual(pred["cursor"][0], 0.45, delta=0.03)
        self.assertAlmostEqual(pred["cursor"][1], 0.35, delta=0.03)

    def test_no_torch_and_no_pickle_in_source_and_inference_subprocess(self):
        from play_runtime import vision_town_exam as town

        src_path = Path(town.__file__)
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertNotIn("torch", imported)
        self.assertNotIn("pickle", imported)

        self._populate_two_routes()
        town.run(self.root, self.out, "cpu")
        q_open = _make_town_frame(4, variant=99, marker_xy=(int(0.68 * 960), int(0.34 * 576)), color=(250, 180, 40), shape="box")
        frame_file = self.tmp / "query.npy"
        np.save(frame_file, q_open)

        script = (
            "import sys, json, numpy as np\n"
            "from pathlib import Path\n"
            "class Block:\n"
            "    def find_spec(self, fullname, path, target=None):\n"
            "        if fullname.split('.')[0] in {'torch', 'pickle'}:\n"
            "            raise ImportError('blocked ' + fullname)\n"
            "        return None\n"
            "sys.meta_path.insert(0, Block())\n"
            "from play_runtime import vision_town_exam as town\n"
            f"frame = np.load({str(frame_file)!r})\n"
            f"res = town.infer(Path({str(self.out)!r}), frame, '클리어펠 야영지', '진흙 토굴', kind='waypoint_open')\n"
            "assert res is not None and res['actions'] == ['mouse_left']\n"
            "print(json.dumps(res, ensure_ascii=False))\n"
        )
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        out_pred = json.loads(proc.stdout)
        self.assertEqual(out_pred["kind"], "waypoint_open")

    def test_cli_entry_point_outputs_json_and_writes_artifacts(self):
        self._populate_two_routes()
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "play_runtime.vision_town_exam",
                "--root",
                str(self.root),
                "--out",
                str(self.out),
                "--device",
                "cpu",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["status"], "ready")
        self.assertTrue((self.out / "inference.json").is_file())
        self.assertTrue((self.out / "evaluation.json").is_file())
        self.assertEqual(
            hashlib.sha256((self.out / "inference.json").read_bytes()).hexdigest(),
            payload["model_sha256"],
        )


if __name__ == "__main__":
    unittest.main()
