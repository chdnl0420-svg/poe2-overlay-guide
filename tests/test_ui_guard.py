import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from play_runtime import demo_recording as demo


class UIGuardTests(unittest.TestCase):
    def test_strict_even_when_bot_misses_header(self):
        bot = Mock()
        bot.detect_any_ui_panel_open_bgr.return_value = False
        bot.estimate_hp_mp_ratio_bgr.return_value = (1, 1)
        with patch.object(demo, "_chat", return_value=False), \
                patch.object(demo, "_pause_menu", return_value=False), \
                patch("play_runtime.poe2_checkpoint.death_banner", return_value=False), \
                patch("ui_header_detector.detect_ui_headers") as headers, \
                patch.object(demo, "_panel_hud", return_value=True), \
                patch("play_runtime.inventory.vendor_open", return_value=True):
            for panel in ("inventory", "stash", "vendor", "unknown"):
                headers.return_value.visible_panels = [panel]
                with self.assertRaises(demo._End):
                    demo._check_screen(bot, None)
            headers.return_value.visible_panels = ["inventory"]
            self.assertEqual(demo._human_screen(bot, None), ["inventory", "vendor"])
            headers.return_value.visible_panels.append("unknown")
            with self.assertRaises(demo._End):
                demo._human_screen(bot, None)

    def test_loot_hold_and_after_never_enter_sessions(self):
        frame = np.zeros((576, 960, 3), dtype=np.uint8)
        bot = Mock()
        bot.detect_ground_loot_label_candidates_bgr.return_value = [(470, 280, 30, 20)]
        samples = iter([False] + [True] * 7 + [False])
        def read(after):
            held = next(samples, None)
            if held is None:
                raise demo._End("finished")
            down.return_value = held
            return dict(ok=True, gameHwnd=7, cropFallback=False, captureStart=1), frame

        with tempfile.TemporaryDirectory() as tmp, patch.object(demo, "_client"), \
                patch.object(demo, "_crop", return_value=(frame, (.5, .5))), \
                patch.object(demo, "_human_screen", return_value=[]), \
                patch.object(demo, "_down") as down, \
                patch.object(demo.time, "monotonic", return_value=10):
            recorder = demo.DemoRecorder(Path(tmp))
            recorder._state["stage"] = "starting"
            recorder._stop.wait = Mock()
            def advance():
                demo.time.monotonic.return_value += .08
            recorder._stop.wait.side_effect = lambda delay: advance()
            with self.assertRaisesRegex(demo._End, "finished"):
                recorder._record(read, 7, bot, {1: "mouse_left"}, lambda: None, threading.Event())
            self.assertEqual(recorder._state["frames"], 2)
            self.assertEqual(len(list(Path(tmp).glob("sessions/*/frames/*.jpg"))), 2)
            self.assertEqual(recorder._state["events"], 0)
            manifest = next(Path(tmp).glob("ui_recordings/*/manifest.jsonl"))
            contexts = [json.loads(line)["context"][0] for line in manifest.read_text().splitlines()]
            self.assertEqual(contexts, ["loot_before", "loot_click"] + ["loot_after"] * 6)

    def test_ui_only_progress_then_stall(self):
        from play_runtime.learning_page import _Progress
        progress = _Progress(0)
        state = dict(frames=0, ui_frames=5, running=True)
        self.assertEqual(progress.read(state, 4)[0], "UI 녹화 중")
        self.assertEqual(progress.frames, 0)
        self.assertEqual(progress.read(state, 7)[0], "진행 멈춤")
        state.update(ui_frames=6, stage="paused", reason="focus_lost")
        self.assertEqual(progress.read(state, 8)[0], "일시 정지")
