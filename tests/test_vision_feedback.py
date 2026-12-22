import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np

from play_runtime.vision_feedback import Feedback, executed


class FeedbackTests(unittest.TestCase):
    def test_worker_labels(self):
        self.assertEqual(executed("walk_pulse", {"direction": "up+left"}, {}),
                         ["move_up", "move_left"])
        self.assertEqual(executed("press_key", {"keys": "Space"}, {32: "dodge"}), ["dodge"])
        self.assertEqual(executed("mouse_curve", {}, {}), [])

    def test_future_loss_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            bot = Mock()
            bot.estimate_hp_mp_ratio_bgr.side_effect = [(x, 1) for x in (1, .9, .8, .8, .6)]
            frame = np.full((576, 960, 3), 180, np.uint8)
            writer = Feedback(Path(tmp), bot)
            writer.offer(frame, 1, 1.1, ["move_up"], [.4, .3])
            writer.offer(frame, 1.2)
            writer.offer(frame, 1.5)
            writer.offer(frame, 2, 2.1, ["mouse_right"], [.4, .3])
            writer.offer(frame, 3.2)
            writer.close()
            manifest, = Path(tmp).glob("vision_feedback/*/manifest.jsonl")
            row = json.loads(manifest.read_text())
            self.assertAlmostEqual(row["reward"], -.2)
            self.assertEqual(row["actions"], ["move_up"])
            image = cv2.imdecode(np.frombuffer((manifest.parent / row["frame"]).read_bytes(),
                                               np.uint8), cv2.IMREAD_COLOR)
            self.assertFalse(image[300:, :400].any())
            self.assertEqual(image.shape, frame.shape)

    def test_only_matching_bar_decrease(self):
        with tempfile.TemporaryDirectory() as tmp:
            bot = Mock()
            bot.estimate_hp_mp_ratio_bgr.return_value = (1, 1)
            writer = Feedback(Path(tmp), bot)

            def screen(width, offset=0):
                frame = np.zeros((576, 960, 3), np.uint8)
                frame[35:42, 300:300+width, 2] = 150
                frame[23:30, 430+offset:510+offset:3] = 255
                return frame

            for t, width, offset in [(1, 300, 0), (2, 220, 1), (3, 200, 0)]:
                writer.offer(screen(300), t, t+.1, ["mouse_right"], [.4, .3])
                writer.offer(screen(width, offset), t+.5)
            writer.close()
            manifest, = Path(tmp).glob("vision_feedback/*/manifest.jsonl")
            row = json.loads(manifest.read_text())
            self.assertEqual(row["t"], 3)
            self.assertAlmostEqual(row["reward"], 100/422)
