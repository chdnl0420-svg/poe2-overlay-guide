import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np


def _make_frame(direction_idx, step, seed=0):
    img = np.full((576, 960, 3), 24, dtype=np.uint8)
    cx, cy = 480, 288
    angles = (
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
    )
    if direction_idx >= 0:
        dx, dy = angles[direction_idx]
        x2 = int(cx + dx * 220)
        y2 = int(cy + dy * 180)
        cv2.line(img, (cx, cy), (x2, y2), (255, 220, 60), 18)
        cv2.circle(img, (x2, y2), 34, (255, 240, 120), -1)
    else:
        cv2.circle(img, (cx, cy), 42, (40, 40, 220), -1)
    shift = (step * 7 + seed * 13) % 40
    cv2.rectangle(img, (640 + shift, 40), (700 + shift, 90), (80 + seed * 10, 160, 90), -1)
    img[245:, :435] = 0
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    assert ok
    return buf.tobytes()


def _actions_for(direction_idx):
    table = {
        -1: [],
        0: ["move_right"],
        1: ["move_down", "move_right"],
        2: ["move_down"],
        3: ["move_down", "move_left"],
        4: ["move_left"],
        5: ["move_left", "move_up"],
        6: ["move_up"],
        7: ["move_right", "move_up"],
    }
    return table[direction_idx]


def _write_session(base, name, sequence, *, start_t=100.0, seed=0, extra_raw=None):
    folder = base / name
    frames_dir = folder / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    hashes = []
    for idx, d in enumerate(sequence):
        raw = extra_raw[idx] if extra_raw and idx in extra_raw else _make_frame(d, idx, seed=seed)
        rel = f"frames/frame_{idx:05d}.jpg"
        (folder / rel).write_bytes(raw)
        hashes.append(hashlib.sha256(raw).hexdigest())
        rows.append(
            dict(
                t=round(start_t + idx * 0.07, 4),
                frame=rel,
                actions=_actions_for(d),
                cursor=[0.5, 0.5],
                segment=1,
            )
        )
    payload = "\n".join(json.dumps(r) for r in rows) + "\n"
    (folder / "manifest.jsonl").write_bytes(payload.encode("utf-8"))
    return folder, hashes


def _pin_v1_exam(root, session_name):
    from play_runtime import vision_exam

    source = root / "sessions" / session_name
    manifest_lines = (source / "manifest.jsonl").read_bytes().splitlines()
    vision_exam.ensure(
        root,
        dict(
            train_sessions=["other_train_placeholder"],
            validation_sessions=[session_name],
            validation_frames=len(manifest_lines),
        ),
    )


def _pin_v2_exam(root, session_name):
    from play_runtime import vision_exam_v2

    base = root / "vision_exam_v2"
    base.mkdir(parents=True, exist_ok=True)
    src = root / "sessions" / session_name
    part_dir = base / "part_a"
    (part_dir / "frames").mkdir(parents=True, exist_ok=True)
    raw_manifest = (src / "manifest.jsonl").read_bytes()
    (part_dir / "manifest.jsonl").write_bytes(raw_manifest)
    excluded = []
    for line in raw_manifest.splitlines():
        row = json.loads(line)
        src_img = src / row["frame"]
        dst_img = part_dir / row["frame"]
        raw = src_img.read_bytes()
        dst_img.write_bytes(raw)
        excluded.append(hashlib.sha256(raw).hexdigest())
    index = vision_exam_v2._scan(base, ["part_a"])
    state = dict(
        seen=[session_name.casefold()],
        hashes=sorted(set(excluded)),
        parts=[
            dict(
                name="part_a",
                index=index,
                events=1,
                excluded=sorted(set(excluded)),
                session=session_name,
                offset=0,
            )
        ],
    )
    record = dict(state=state, sha256=vision_exam_v2._digest(vision_exam_v2._encode(state)))
    (base / "selection.json").write_bytes(vision_exam_v2._encode(record))
    return set(excluded)


class VisionNavExamTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.root = self.tmp / "training"
        self.sessions = self.root / "sessions"
        self.sessions.mkdir(parents=True)
        self.out = self.tmp / "nav_out"

    def _populate_clean_sessions(self):
        patterns = [
            [0, 0, 0, 0, 2, 2, 2, 2, -1, 4, 4, 4, 6, 6, 6, 6],
            [0, 0, 0, 4, 4, 4, 2, 2, 2, 6, 6, 6, -1, 0, 0, 2],
            [2, 2, 2, 2, 6, 6, 6, 6, 0, 0, 0, 0, 4, 4, 4, 4],
            [4, 4, 4, 0, 0, 0, 6, 6, 6, 2, 2, 2, -1, 4, 4, 6],
            [6, 6, 6, 2, 2, 2, 4, 4, 4, 0, 0, 0, -1, 6, 6, 0],
            [0, 0, 2, 2, 4, 4, 6, 6, 0, 0, 2, 2, 4, 4, 6, 6],
        ]
        all_hashes = {}
        for i, seq in enumerate(patterns):
            name = f"sess_{i:02d}"
            _, hs = _write_session(self.sessions, name, seq, start_t=100.0 + i * 20.0, seed=i + 1)
            all_hashes[name] = set(hs)
        return all_hashes

    def test_excludes_v1_v2_and_duplicate_overlap_and_freezes_exam(self):
        from play_runtime import vision_nav_exam as nav

        all_hashes = self._populate_clean_sessions()
        _, v1_hashes = _write_session(self.sessions, "held_v1", [0, 0, 2, 2], start_t=10.0, seed=21)
        _pin_v1_exam(self.root, "held_v1")
        _, v2_hashes = _write_session(self.sessions, "held_v2", [4, 4, 6, 6], start_t=30.0, seed=22)
        _pin_v2_exam(self.root, "held_v2")
        dup_frame = (self.sessions / "sess_00" / "frames" / "frame_00000.jpg").read_bytes()
        _write_session(
            self.sessions,
            "dup_overlap",
            [0, 0, 2, 2, 4, 4],
            start_t=500.0,
            seed=30,
            extra_raw={0: dup_frame},
        )
        _write_session(self.sessions, "non_wasd_only", [-1, -1, -1, -1], start_t=600.0, seed=31)

        summary = nav.run(self.root, self.out, "cpu", epochs=4, batch_size=4, play_root=self.tmp / "no_play")
        serialized = json.dumps(summary, allow_nan=False)
        self.assertIsInstance(serialized, str)

        self.assertTrue((self.out / "model.pt").is_file())
        self.assertTrue((self.out / "evaluation.json").is_file())
        self.assertTrue((self.out / "nav_exam" / "index.json").is_file())
        self.assertTrue((self.out / "results.jsonl").is_file())

        used_train = set(summary["splits"]["train_sessions"])
        used_tuning = set(summary["splits"]["tuning_sessions"])
        used_exam = set(summary["splits"]["exam_sessions"])
        used_all = used_train | used_tuning | used_exam

        self.assertTrue(used_train)
        self.assertTrue(used_exam)
        self.assertEqual(used_train & used_exam, set())
        self.assertEqual(used_train & used_tuning, set())
        self.assertEqual(used_tuning & used_exam, set())
        self.assertNotIn("held_v1", used_all)
        self.assertNotIn("held_v2", used_all)
        self.assertNotIn("dup_overlap", used_all)
        self.assertNotIn("non_wasd_only", used_all)
        self.assertGreaterEqual(summary["exclusions"]["removed_duplicate_sessions"], 1)
        self.assertGreaterEqual(summary["exclusions"]["excluded_v1_v2_sessions"], 2)

        exam_index = json.loads((self.out / "nav_exam" / "index.json").read_text(encoding="utf-8"))
        exam_hashes = {v for k, v in exam_index["files"].items() if k.endswith(".jpg")}
        self.assertEqual(exam_hashes & set(v1_hashes), set())
        self.assertEqual(exam_hashes & set(v2_hashes), set())
        train_hashes = set().union(*(all_hashes[s] for s in used_train))
        self.assertEqual(train_hashes & exam_hashes, set())

        self.assertEqual(summary["task_success"]["offline_imitation_only"], True)
        self.assertEqual(summary["task_success"]["actual_area_transition_success"]["proven"], False)
        self.assertIsNone(summary["task_success"]["actual_area_transition_success"]["rate"])
        self.assertEqual(summary["task_success"]["actual_route_success"]["proven"], False)
        self.assertIsNone(summary["task_success"]["actual_route_success"]["rate"])
        self.assertIn("majority_direction", summary["baselines"])
        self.assertIn("oracle_previous_direction", summary["baselines"])
        self.assertTrue(summary["baselines"]["oracle_previous_direction"]["oracle_uses_ground_truth_prev_action"])
        self.assertIn("all_moving", summary["heldout"])
        self.assertIn("turn_frames", summary["heldout"])
        self.assertIn("static_visual_only", summary["heldout"])
        self.assertGreater(summary["heldout"]["all_moving"]["exact_accuracy"], summary["baselines"]["majority_direction"]["exact_accuracy"])

        summary_second = nav.run(self.root, self.out, "cpu", epochs=2, batch_size=4, play_root=self.tmp / "no_play")
        self.assertEqual(summary_second["exam_id"], summary["exam_id"])
        self.assertEqual(summary_second["splits"]["exam_sessions"], summary["splits"]["exam_sessions"])

    def test_tampered_frozen_exam_raises(self):
        from play_runtime import vision_nav_exam as nav

        self._populate_clean_sessions()
        nav.run(self.root, self.out, "cpu", epochs=2, batch_size=4, play_root=self.tmp / "no_play")
        exam_index = json.loads((self.out / "nav_exam" / "index.json").read_text(encoding="utf-8"))
        first_jpg = next(k for k in exam_index["files"] if k.endswith(".jpg"))
        target = self.out / "nav_exam" / "sessions" / first_jpg
        target.write_bytes(target.read_bytes() + b"corrupt")
        with self.assertRaises(ValueError):
            nav.run(self.root, self.out, "cpu", epochs=2, batch_size=4, play_root=self.tmp / "no_play")

    def test_play_evidence_audit_reads_zone_transitions_without_claiming_route_success(self):
        from play_runtime import vision_nav_exam as nav

        self._populate_clean_sessions()
        play_dir = self.tmp / "play"
        play_dir.mkdir(parents=True)
        (play_dir / "agent.jsonl").write_text(
            "\n".join(
                [
                    json.dumps(dict(time="2026-12-23T09:00:00+09:00", event="input", action="move", zone="ZoneA", atlas=[10, 10])),
                    json.dumps(dict(time="2026-12-23T09:05:00+09:00", event="input", action="move", zone="ZoneB", atlas=[20, 20])),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        (play_dir / "session.jsonl").write_text(
            json.dumps(dict(time="2026-12-23T09:05:01+09:00", event="armed", zone="ZoneB")) + "\n",
            encoding="utf-8",
        )
        summary = nav.run(self.root, self.out, "cpu", epochs=2, batch_size=4, play_root=play_dir)
        self.assertTrue(summary["play_evidence"]["available"])
        self.assertEqual(summary["play_evidence"]["agent_zone_transitions"], 1)
        self.assertFalse(summary["task_success"]["actual_area_transition_success"]["proven"])
        self.assertFalse(summary["task_success"]["actual_route_success"]["proven"])

    def test_cli_entry_point_outputs_json_and_writes_artifacts(self):
        self._populate_clean_sessions()
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "play_runtime.vision_nav_exam",
                "--root",
                str(self.root),
                "--out",
                str(self.out),
                "--device",
                "cpu",
                "--epochs",
                "2",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload["status"], "evaluated")
        self.assertTrue((self.out / "model.pt").is_file())
        self.assertTrue((self.out / "evaluation.json").is_file())
        self.assertEqual(
            hashlib.sha256((self.out / "model.pt").read_bytes()).hexdigest(),
            payload["model_sha256"],
        )


if __name__ == "__main__":
    unittest.main()
