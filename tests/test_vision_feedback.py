import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from play_runtime.vision_feedback import Feedback, executed


class FeedbackTests(unittest.TestCase):
    def test_pending_space_recovers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            writer = Feedback(root, Mock())
            writer.close()
            writer.base.mkdir()
            (writer.base / "keep.jpg").write_bytes(b"x"*100)
            writer.stage.mkdir()
            path = writer.folder / "frames" / "pair.jpg"
            path.parent.mkdir(parents=True)
            with patch("play_runtime.vision_feedback._CAP", 100), patch(
                    "play_runtime.vision_feedback.shutil.disk_usage") as disk:
                disk.return_value.free = 10**10
                path.write_bytes(b"x"*100)
                self.assertFalse(writer._room(1))
                path.unlink()
                self.assertTrue(writer._room(1))
                disk.return_value.free = 1
                self.assertFalse(writer._room(1))

    def test_worker_labels(self):
        self.assertEqual(executed("walk_pulse", {"direction": "up+left"}, {}),
                         ["move_up", "move_left"])
        self.assertEqual(executed("press_key", {"keys": "Space"}, {32: "dodge"}), ["dodge"])
        self.assertEqual(executed("mouse_curve", {}, {}), [])

    def test_masked_pair_only(self):
        with tempfile.TemporaryDirectory() as tmp, patch("play_runtime.demo_recording._check_screen"):
            root = Path(tmp)
            for flag in ("vision_auto.enabled", "vision_judge.enabled"):
                (root / flag).touch()
            frame = np.full((576, 960, 3), 180, np.uint8)
            writer = Feedback(root, Mock())
            writer.offer(frame, 1, 1.1, ["move_up"], [.4, .3])
            writer.offer(frame, 1.3)
            writer.offer(frame // 2, 1.5)
            writer.offer(frame, 2, 2.1, ["mouse_right"], [.4, .3])
            writer.close()
            manifest, = root.glob("vision_pending/*/manifest.jsonl")
            self.assertTrue((manifest.parent / "closed.flag").exists())
            self.assertFalse((root / "vision_feedback").exists())
            row = json.loads(manifest.read_text())
            self.assertEqual(set(row), {"frame", "after", "segment", "t", "actions", "cursor"})
            self.assertEqual(row["t"], 1)
            self.assertEqual(row["actions"], ["move_up"])
            for key, value in (("frame", 180), ("after", 90)):
                data = (manifest.parent / row[key]).read_bytes()
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                self.assertFalse(image[240:, :448].any())
                self.assertEqual(image[100, 500, 0], value)
            self.assertTrue((frame == 180).all())

    def test_local_recording_requires_auto_and_api_requires_both_flags(self):
        import threading
        from play_runtime import vision_judge
        for flag in ("vision_auto.enabled", "vision_judge.enabled"):
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                (root / flag).touch()
                writer = Feedback(root, Mock())
                self.assertEqual(writer.enabled, flag == "vision_auto.enabled")
                writer.close()
                self.assertFalse(vision_judge._enabled(root, threading.Event()))

    def test_ui_error_and_gap_break_pairs(self):
        with tempfile.TemporaryDirectory() as tmp, patch(
                "play_runtime.demo_recording._check_screen",
                side_effect=[None, ValueError("UI"), None, None]) as check:
            root = Path(tmp)
            (root / "vision_auto.enabled").touch()
            (root / "vision_judge.enabled").touch()
            frame = np.full((576, 960, 3), 180, np.uint8)
            writer = Feedback(root, Mock())
            writer.offer(frame, 1, 1.1, ["move_up"])
            writer.offer(frame, 1.4)
            writer.offer(frame, 1.5)
            writer.offer(frame, 2, 2.1, ["move_up"])
            writer.offer(frame, 2.7)
            writer.close()
            self.assertEqual(check.call_count, 3)
            self.assertFalse(list(root.rglob("*.jpg")))
