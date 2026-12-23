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


def _encode_jpg(frame: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        raise RuntimeError("Failed to encode test frame")
    return buf.tobytes()


def _make_frame(kind: str, seed: int, cursor_xy=None, label_xywh=None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    frame = rng.integers(10, 28, size=(120, 200, 3), dtype=np.uint8)
    if kind == "inventory":
        frame[15:105, 118:192] = (45, 70, 140)
    elif kind == "inventory+stash":
        frame[15:105, 118:192] = (45, 70, 140)
        frame[15:105, 8:82] = (140, 95, 40)
    elif kind == "observation":
        frame[10:110, 20:180] = (40, 125, 65)
    elif kind in ("loot_before", "loot_click", "loot_after"):
        frame[10:110, 10:190] = (25, 30, 40)
        if label_xywh is not None and kind != "loot_after":
            lx, ly, lw, lh = label_xywh
            x0 = max(0, int(lx * 200 / 960))
            y0 = max(0, int(ly * 120 / 576))
            x1 = min(200, max(x0 + 8, int((lx + lw) * 200 / 960)))
            y1 = min(120, max(y0 + 6, int((ly + lh) * 120 / 576)))
            color = (30, 220, 235) if kind == "loot_before" else (245, 245, 245)
            frame[y0:y1, x0:x1] = color
    if cursor_xy is not None:
        cx = min(195, max(4, int(cursor_xy[0] * 200)))
        cy = min(115, max(4, int(cursor_xy[1] * 120)))
        frame[cy - 3:cy + 4, cx - 3:cx + 4] = (250, 250, 250)
    return frame


def _write_recording(root: Path, name: str, rows_and_bytes: list) -> Path:
    folder = root / name
    frames_dir = folder / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    for idx, (row, jpg_bytes) in enumerate(rows_and_bytes):
        rel = f"frames/{idx:08d}.jpg"
        (folder / rel).write_bytes(jpg_bytes)
        entry = dict(row, frame=rel)
        lines.append(json.dumps(entry))
    (folder / "manifest.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder


def _build_synthetic_dataset(root: Path) -> Path:
    rec_root = root / "ui_recordings"
    rec_root.mkdir(parents=True, exist_ok=True)
    seed = 100
    for i in range(6):
        seq = []
        has_click = i % 2 == 0
        for step in range(4):
            cx = 0.72 + 0.04 * (step % 2)
            cy = 0.42 + 0.05 * (i % 3)
            buttons = ["mouse_left"] if (has_click and step == 2) else []
            frame = _make_frame("inventory", seed, (cx, cy))
            seed += 1
            if buttons:
                frame[50:68, 130:170] = (235, 210, 60)
            seq.append((
                dict(t=100.0 + step * 0.1, cursor=[cx, cy], buttons=buttons, ctrl=False, context=["inventory"]),
                _encode_jpg(frame),
            ))
        _write_recording(rec_root, f"inv_{i:02d}", seq)

    for i in range(4):
        seq = []
        for step in range(3):
            cx = 0.30 + 0.03 * step
            cy = 0.48
            frame = _make_frame("inventory+stash", seed, (cx, cy))
            seed += 1
            seq.append((
                dict(t=200.0 + step * 0.1, cursor=[cx, cy], buttons=[], ctrl=False, context=["inventory", "stash"]),
                _encode_jpg(frame),
            ))
        _write_recording(rec_root, f"stash_{i:02d}", seq)

    for i in range(5):
        lx = 260 + i * 70
        ly = 210 + (i % 2) * 80
        lw, lh = 84, 16
        cx = (lx + lw / 2) / 960.0
        cy = (ly + lh / 2) / 576.0
        seq = [
            (
                dict(t=300.0, cursor=[cx - 0.04, cy], buttons=[], ctrl=False, context=["loot_before"]),
                _encode_jpg(_make_frame("loot_before", seed, (cx - 0.04, cy), [lx, ly, lw, lh])),
            ),
            (
                dict(t=300.1, cursor=[cx, cy], buttons=["mouse_left"], ctrl=False,
                     label_xywh=[lx, ly, lw, lh], context=["loot_click"]),
                _encode_jpg(_make_frame("loot_click", seed + 1, (cx, cy), [lx, ly, lw, lh])),
            ),
            (
                dict(t=300.2, cursor=[cx, cy], buttons=[], ctrl=False, context=["loot_after"]),
                _encode_jpg(_make_frame("loot_after", seed + 2, (cx, cy), [lx, ly, lw, lh])),
            ),
        ]
        seed += 3
        _write_recording(rec_root, f"loot_{i:02d}", seq)

    for i in range(3):
        seq = []
        for step in range(3):
            frame = _make_frame("observation", seed)
            seed += 1
            seq.append((dict(context="observation"), _encode_jpg(frame)))
        _write_recording(rec_root, f"obs_{i:02d}", seq)

    return rec_root


class VisionUiExamTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.rec_root = _build_synthetic_dataset(self.base)
        self.out_dir = self.base / "out_ui"

    def _snapshot_tree(self, folder: Path) -> dict:
        snap = {}
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                snap[p.relative_to(folder).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
        return snap

    def test_run_end_to_end_and_atomic_artifacts(self):
        from play_runtime import vision_ui_exam

        before_root = self._snapshot_tree(self.rec_root)
        summary = vision_ui_exam.run(self.rec_root, self.out_dir, device="cpu")
        after_root = self._snapshot_tree(self.rec_root)

        self.assertEqual(before_root, after_root)
        encoded = json.dumps(summary, allow_nan=False)
        self.assertTrue(len(encoded) > 100)

        model_path = self.out_dir / "model.pt"
        summary_path = self.out_dir / "summary.json"
        exam_index_path = self.out_dir / "frozen_exam" / "index.json"
        exam_results_path = self.out_dir / "frozen_exam" / "results.jsonl"
        for p in (model_path, summary_path, exam_index_path, exam_results_path):
            self.assertTrue(p.is_file(), f"Missing artifact: {p}")

        self.assertEqual(
            hashlib.sha256(model_path.read_bytes()).hexdigest(),
            summary["model_sha256"],
        )
        self.assertEqual(json.loads(summary_path.read_text(encoding="utf-8")), summary)
        self.assertEqual(list(self.out_dir.glob("*.tmp")), [])

        train_recs = set(summary["splits"]["train_recordings"])
        exam_recs = set(summary["splits"]["exam_recordings"])
        self.assertTrue(train_recs)
        self.assertTrue(exam_recs)
        self.assertTrue(train_recs.isdisjoint(exam_recs))
        self.assertEqual(summary["deduplication"]["exact_overlap_after_cleanup"], 0)

        tasks = summary["tasks"]
        for task_name in ("panel_recognition", "click_prediction", "click_target_prediction",
                          "loot_target_prediction", "cursor_tracking"):
            self.assertIn(task_name, tasks)
            self.assertTrue(tasks[task_name]["supported"])
            self.assertGreater(tasks[task_name]["heldout_samples"], 0)
            self.assertIn("baseline", tasks[task_name])

        unsupported = summary["unsupported_tasks"]
        self.assertFalse(unsupported["actual_sale_success"]["supported"])
        self.assertFalse(unsupported["actual_sale_success"]["is_actual_sale_success"])
        self.assertFalse(unsupported["vendor_panel"]["supported"])

    def test_exact_image_overlap_removed_and_frozen_exam_reused(self):
        from play_runtime import vision_ui_exam

        first = vision_ui_exam.run(self.rec_root, self.out_dir, device="cpu")
        exam_id = first["exam_id"]
        exam_rec_name = first["splits"]["exam_recordings"][0]
        exam_frame = self.out_dir / "frozen_exam" / "recordings" / exam_rec_name / "frames" / "00000000.jpg"
        dup_bytes = exam_frame.read_bytes()

        unique_frame = _encode_jpg(_make_frame("inventory", 9999, (0.76, 0.52)))
        _write_recording(
            self.rec_root,
            "inv_extra_with_overlap",
            [
                (dict(t=500.0, cursor=[0.76, 0.52], buttons=[], ctrl=False, context=["inventory"]), dup_bytes),
                (dict(t=500.1, cursor=[0.76, 0.52], buttons=[], ctrl=False, context=["inventory"]), unique_frame),
                (dict(t=500.2, cursor=[0.76, 0.52], buttons=[], ctrl=False, context=["inventory"]), unique_frame),
            ],
        )

        second = vision_ui_exam.run(self.rec_root, self.out_dir, device="cpu")
        self.assertEqual(second["exam_id"], exam_id)
        self.assertEqual(second["splits"]["exam_recordings"], first["splits"]["exam_recordings"])
        self.assertGreaterEqual(second["deduplication"]["train_exam_overlaps_removed"], 1)
        self.assertGreaterEqual(second["deduplication"]["train_intra_duplicates_removed"], 1)
        self.assertEqual(second["deduplication"]["exact_overlap_after_cleanup"], 0)

        history_lines = (self.out_dir / "frozen_exam" / "results.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(history_lines), 2)
        for line in history_lines:
            self.assertEqual(json.loads(line)["exam_id"], exam_id)

    def test_tampered_frozen_exam_raises_without_corrupting_outputs(self):
        from play_runtime import vision_ui_exam

        first = vision_ui_exam.run(self.rec_root, self.out_dir, device="cpu")
        exam_rec_name = first["splits"]["exam_recordings"][0]
        target_frame = self.out_dir / "frozen_exam" / "recordings" / exam_rec_name / "frames" / "00000000.jpg"
        original_model_hash = first["model_sha256"]
        target_frame.write_bytes(target_frame.read_bytes() + b"\x00")

        with self.assertRaises(ValueError):
            vision_ui_exam.run(self.rec_root, self.out_dir, device="cpu")

        self.assertEqual(
            hashlib.sha256((self.out_dir / "model.pt").read_bytes()).hexdigest(),
            original_model_hash,
        )

    def test_cli_main_and_no_game_input_imports(self):
        module_path = Path(__file__).resolve().parent.parent / "play_runtime" / "vision_ui_exam.py"
        tree = ast.parse(module_path.read_text(encoding="utf-8"))
        forbidden = {
            "ctypes", "win32api", "win32gui", "win32con", "pyautogui", "pydirectinput",
            "keyboard", "mouse", "vision_actions", "vision_session", "computer",
        }
        imported = set()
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
        self.assertTrue(imported.isdisjoint(forbidden), f"Forbidden imports: {imported & forbidden}")

        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(Path(__file__).resolve().parent.parent)]
            + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
        )
        proc = subprocess.run(
            [
                sys.executable, "-m", "play_runtime.vision_ui_exam",
                "--root", str(self.rec_root),
                "--out", str(self.out_dir),
                "--device", "cpu",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertEqual(payload, json.loads((self.out_dir / "summary.json").read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
