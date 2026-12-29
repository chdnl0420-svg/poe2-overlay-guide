"""Synthetic captures only. No desktop, keyboard or game dependencies."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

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
        if self.scenario == "fatal" and self.n == 3:
            return dict(ok=False, nativeFatal=True,
                        error="Failed to create dispatcher queue controller"), None
        if self.scenario == "timeout" or (self.scenario == "warmup" and self.n == 1):
            return dict(ok=False, error="NO_FRESH_FRAME"), None
        frame = np.full((576, 960, 3), 152, np.uint8)
        if self.scenario == "chat" or (self.scenario in ("resume", "esc") and self.n == 3):
            frame[420:440, :390] = 0
        if self.scenario == "esc":
            self.focus = self.n < 8
        elif self.scenario in ("resume", "fatal"):
            self.focus = self.n not in (2, 8)
        elif self.scenario == "focus" or self.n >= (6 if self.scenario == "warmup" else 4):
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

    def simulate(self, scenario, held=False):
        self.rec = demo.DemoRecorder(self.root)
        source = FakeFrames(scenario)
        owners = []

        def create(*args):
            nonlocal source
            if owners:
                self.assertTrue(source.closed)
                self.assertTrue(source.focus)
                source = FakeFrames("resume")
                source.n = 3
            owners.append(source)
            return source

        polled = []
        self.pauses = []
        publish = self.rec._publish

        def observe(stage, reason="", *args, **kwargs):
            publish(stage, reason, *args, **kwargs)
            if stage == "paused" and kwargs.get("running"):
                self.pauses.append(reason)
                if scenario in ("resume", "fatal", "esc") and source.n < 8:
                    source.focus = True
                elif reason != "rearming" and scenario != "warmup":
                    self.rec._stop.set()
                elif scenario == "warmup" and reason == "focus_lost":
                    self.rec._stop.set()

        def down(code):
            if code == 27:
                if scenario == "resume" and not source.focus:
                    return True
                return scenario == "esc" and source.n == 2 and not self.pauses
            if code != 2:
                return False
            self.assertTrue(source.focus)
            polled.append(code)
            return held or source.n <= 2

        def screen(bot, frame):
            if demo._chat(frame):
                raise demo._End("unsafe_screen")
            return ["observation"] if scenario == "observation" else []

        flag = self.root.parent / "stop.flag"
        flag.write_text("EMERGENCY_STOPPED")
        baseline = demo._flags([flag])
        if scenario == "flag":
            flag.write_text("new")
        if scenario == "stop":
            self.rec.stop()
        with patch.object(self.rec, "_publish", side_effect=observe), \
                patch.object(demo, "_verify"), \
                patch.object(demo, "GameFrames", side_effect=create) as factory, \
                patch.object(demo, "_target", side_effect=lambda bot: (7, 1, 2) if source.focus else None), \
                patch.object(demo, "_client", return_value=(-100, 20, 960, 576)), \
                patch.object(demo, "_human_screen", side_effect=screen), \
                patch.object(demo, "_down", side_effect=down):
            self.rec._run(None, [flag], baseline, {2: "mouse_right"}, (7, 1, 2))
        self.assertFalse(self.rec.status()["running"])
        if source.n:
            self.assertEqual(factory.call_count, 2 if scenario == "fatal" else 1)
            self.assertTrue(source.closed)
        return polled

    def test_game_restart_splits_sessions_and_preserves_totals(self):
        first, second = FakeFrames("normal"), FakeFrames("normal")
        self.rec._remember((None,))
        snapshots = []

        def resolve():
            snapshots.append((first.closed, self.rec.status()))
            return (7, 3, 4)  # Reused HWND, new process.

        def verify(target):
            if target == (7, 1, 2) and self.rec.status()["frames"] == 1:
                raise demo._End("target_changed")
            if self.rec.status()["frames"] == 2 or second.n >= 2:
                raise demo._End("stopped")

        with patch.object(demo, "_verify", side_effect=verify), \
                patch.object(demo, "_target", side_effect=lambda target: target), \
                patch.object(demo, "_foreground_game", side_effect=resolve), \
                patch.object(demo, "_load_bindings", return_value={2: "new"}), \
                patch.object(demo, "GameFrames", side_effect=[first, second]), \
                patch.object(demo, "_client", return_value=(-100, 20, 960, 576)), \
                patch.object(demo, "_human_screen", return_value=[]), patch.object(demo, "_guard"), \
                patch.object(demo, "_down", return_value=True):
            self.rec._run(None, [self.root / "stop"], (None,), {2: "old"}, (7, 1, 2))
        closed, waiting = snapshots[0]
        self.assertTrue(closed and second.closed and self.rec.pending())
        state = self.rec.status()
        self.assertEqual(state["frames"], 2)
        self.assertEqual(state["events"], 2)
        self.assertEqual(state["recorded_seconds"], waiting["recorded_seconds"])
        rows = [json.loads((self.root / "sessions" / folder / "manifest.jsonl").read_text())
                for folder in state["recording_folders"]]
        self.assertEqual([(r["segment"], r["actions"]) for r in rows], [(0, ["old"]), (1, ["new"])])

    def test_unsafe_before_action_sampling(self):
        for scenario, reason in (("focus", "focus_lost"), ("chat", "unsafe_screen"),
                                 ("fallback", "invalid_capture"), ("flag", "stop_flag"),
                                 ("stop", "stopped")):
            with self.subTest(scenario=scenario):
                self.assertEqual(self.simulate(scenario), [])
                if reason in ("focus_lost", "unsafe_screen"):
                    self.assertEqual(self.pauses, [reason])
                    reason = "stopped"
                self.assertEqual(self.rec.status()["reason"], reason)
                self.assertFalse((self.root / "sessions").exists())

    def test_startup_frames(self):
        self.assertEqual(self.simulate("timeout"), [])
        state = json.loads((self.root / "recorder_status.json").read_text())
        self.assertEqual(self.pauses, ["frame_timeout"])
        self.assertEqual(state["reason"], "stopped")
        self.assertNotIn("session", state)
        self.assertEqual(self.simulate("warmup"), [2] * 4)

    def test_native_fatal_replaces_owner_then_records_until_stop(self):
        self.assertEqual(self.simulate("fatal"), [2] * 5)
        self.assertEqual(self.pauses, ["focus_lost", "frame_timeout", "focus_lost"])
        state = self.rec.status()
        self.assertEqual((state["frames"], state["events"], state["reason"]), (5, 1, "stopped"))

    def test_observation_without_inputs(self):
        self.assertEqual(self.simulate("observation", held=True), [2] * 3)
        self.assertTrue((self.root / "sessions").exists())
        state = json.loads((self.root / "recorder_status.json").read_text())
        self.assertEqual((state["frames"], state["ui_frames"], state["observation_frames"]), (3, 0, 3))
        manifest, = (self.root / "ui_recordings").glob("*/manifest.jsonl")
        rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(set(row), {"frame", "context"})
            image = cv2.imread(str(manifest.parent / row["frame"]))
            self.assertTrue(image[300:400, :400].any())
            self.assertTrue(image[300:400, 500:].any())

    def test_resume_held_attack(self):
        self.simulate("resume", held=True)
        self.assertEqual(self.rec.status()["frames"], 5)
        self.assertEqual(self.rec.status()["events"], 2)

    def test_other_window_chat_idle_resume_then_guide_stop(self):
        self.assertEqual(self.simulate("resume"), [2] * 5)
        self.assertEqual(self.pauses, ["focus_lost", "unsafe_screen", "focus_lost"])
        state = self.rec.status()
        self.assertEqual((state["frames"], state["events"], state["reason"]), (5, 1, "stopped"))
        folders = list((self.root / "sessions").iterdir())
        self.assertEqual(len(folders), 2)
        for folder in folders:
            rows = [json.loads(line) for line in (folder / "manifest.jsonl").read_text().splitlines()]
            events = (folder / "events.jsonl").read_text()
            if folder.name == state["session"]:
                self.assertEqual([(r["segment"], r["actions"]) for r in rows], [(1, []), (1, []), (1, []), (1, [])])
                self.assertFalse(events)
            else:
                self.assertEqual(len(rows), 1)
                self.assertEqual(json.loads(events)["event"], "down")

    def test_guide_requests_restore_once(self):
        controller, user = Mock(), Mock()
        controller.game_target.return_value = (7, 1)
        user.GetForegroundWindow.return_value = 99
        def owner(hwnd, pid):
            demo.ctypes.cast(pid, demo.ctypes.POINTER(demo.wintypes.DWORD))[0] = demo.os.getpid()
        user.GetWindowThreadProcessId.side_effect = owner
        with patch("psutil.Process") as process, patch.object(demo, "_down", return_value=False):
            process.return_value.create_time.return_value = 2
            self.assertEqual(demo._activate(controller, user, 42), (7, 1, 2))
        restore = controller.FocusRecovery.restore
        restore.assert_called_once()
        self.assertEqual(restore.call_args.args[2].value, 7)

    def test_escape_pauses_then_records_fresh_frames_after_chat(self):
        self.assertEqual(self.simulate("esc"), [2] * 6)
        self.assertEqual(self.pauses, ["unsafe_screen", "focus_lost"])
        state = self.rec.status()
        self.assertEqual((state["frames"], state["events"], state["reason"]), (6, 1, "stopped"))

    def test_escape_veto(self):
        with patch.object(demo, "_down", side_effect=lambda key: key == 27):
            self.assertFalse(demo._guard())
        with patch.object(demo, "_down", side_effect=lambda key: key == 17):
            self.assertTrue(demo._guard())

    def test_bindings(self):
        keys = demo._bindings("[GENERAL]\nuser_input_mode=mouse\nlast_selected_KBM_input_mode=mouse\n"
                              "[ACTION_KEYS]\nuse_dodge_roll=32\nuse_bound_skill1=112")
        self.assertEqual((keys[32], keys[112]), ("dodge", "skill_1"))

    def test_hold_release_redaction_and_focus_loss(self):
        self.assertEqual(self.simulate("play"), [2, 2, 2])
        state = self.rec.status()
        self.assertEqual((state["frames"], state["events"], state["reason"]), (3, 2, "stopped"))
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
            self.assertGreater(image[420, 200].min(), 140)
            self.assertGreater(image[220, 600].min(), 140)


if __name__ == "__main__":
    unittest.main()
