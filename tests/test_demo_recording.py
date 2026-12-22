"""Synthetic captures only. No desktop, keyboard or game dependencies."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from play_runtime import demo_recording as demo


class FakeFrames:
    def __init__(self, scenario):
        self.scenario = scenario
        self.n = 0
        self.closed = False
        self.focus = True

    def start(self):
        pass

    def close(self):
        self.closed = True

    def read(self, **kwargs):
        self.n += 1
        frame = np.full((576, 960, 3), 152, np.uint8)
        if self.scenario == "chat":
            frame[420:440, :390] = 0
        if self.scenario == "focus" or self.n >= 4:
            self.focus = False
        return dict(ok=True, gameHwnd=7, cropFallback=self.scenario == "fallback",
                    cropX=-100, cropY=20, cropWidth=960, cropHeight=576,
                    cursorX=380, cursorY=164, captureStart=float(self.n)), frame


class RecorderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "training"
        self.rec = demo.DemoRecorder(self.root)
        self.assertFalse(self.root.exists())
        self.assertFalse(self.rec.status()["running"])

    def simulate(self, scenario):
        source = FakeFrames(scenario)
        polled = []

        def down(code):
            polled.append(code)
            return source.n <= 2

        def screen(bot, frame):
            if demo._chat(frame):
                raise demo._End("unsafe_screen")

        flag = self.root.parent / "stop.flag"
        flag.write_text("EMERGENCY_STOPPED")
        baseline = demo._flags([flag])
        if scenario == "flag":
            flag.write_text("new")
        if scenario == "stop":
            self.rec.stop()
        with patch.object(demo, "GameFrames", return_value=source), \
                patch.object(demo, "_target", side_effect=lambda bot: (7, 1, 2) if source.focus else None), \
                patch.object(demo, "_client", return_value=(-100, 20, 960, 576)), \
                patch.object(demo, "_check_screen", side_effect=screen), \
                patch.object(demo, "_guard"), patch.object(demo, "_down", side_effect=down):
            self.rec._run(None, [flag], baseline, {2: "mouse_right"})
        self.assertFalse(self.rec.status()["running"])
        if source.n:
            self.assertTrue(source.closed)
        return polled

    def test_unsafe_before_action_sampling(self):
        for scenario, reason in (("focus", "focus_lost"), ("chat", "unsafe_screen"),
                                 ("fallback", "invalid_capture"), ("flag", "stop_flag"),
                                 ("stop", "stopped")):
            with self.subTest(scenario=scenario):
                self.assertEqual(self.simulate(scenario), [])
                self.assertEqual(self.rec.status()["reason"], reason)
                self.assertFalse(self.root.exists())

    def test_hold_release_redaction_and_focus_loss(self):
        self.assertEqual(self.simulate("play"), [2, 2, 2])
        state = self.rec.status()
        self.assertEqual((state["frames"], state["events"], state["reason"]), (3, 2, "focus_lost"))
        folder = self.root / "sessions" / state["session"]

        def rows(name):
            return [json.loads(line) for line in (folder / name).read_text().splitlines()]

        events = rows("events.jsonl")
        self.assertEqual([e["event"] for e in events], ["down", "up"])
        frames = rows("manifest.jsonl")
        self.assertEqual([r["actions"] for r in frames], [["mouse_right"], ["mouse_right"], []])
        self.assertEqual([e["t"] for e in events], [frames[0]["t"], frames[2]["t"]])
        for row in frames:
            self.assertEqual(row["cursor"], [.5, .25])
            self.assertRegex(row["frame"], r"^frames/frame_\d+\.jpg$")
            data = (folder / row["frame"]).read_bytes()
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            self.assertLess(image[420, 200].max(), 5)
            self.assertGreater(image[220, 600].min(), 140)


if __name__ == "__main__":
    unittest.main()
