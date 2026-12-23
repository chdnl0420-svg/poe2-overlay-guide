import sys

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PySide6.QtWidgets import QApplication

from play_runtime.learning_page import LearningPage


class LearningPageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["learning", "-platform", "offscreen"])

    def setUp(self):
        self.busy = Mock(return_value=False)
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "training"

        self.recorder = Mock()
        state = dict(running=True, frames=42, events=7, reason="", session="demo")
        self.recorder.status.return_value = state
        self.recorder.cancel.side_effect = lambda: state.update(running=False)
        self.factory = Mock(return_value=self.recorder)
        modules = patch.dict(sys.modules, {
            "play_runtime.demo_recording": SimpleNamespace(DemoRecorder=self.factory),
            "play_runtime.vision_bridge": Mock(available=Mock(return_value=True)),
        })
        modules.start()
        self.addCleanup(modules.stop)
        self.page = self.new_page()

    def new_page(self):
        page = LearningPage(self.busy, self.root)
        self.addCleanup(page.deleteLater)
        self.addCleanup(page.shutdown)
        return page

    def test_live_time_replaces_partial_history_on_hidden_resume(self):
        state = self.recorder.status.return_value
        state.update(recorded_seconds=2.75, target=(1, 2, 3),
                     recording_folders=("first", "demo"))
        self.page._badge = Mock()
        with patch.object(self.page, "_refresh_history"):
            self.page._start(resume=True)
            self.page._display_history(1, ([], {"old": 90000.5, "first": 1, "demo": 1}, 0))
            self.page._poll()
            self.assertIn("누적 25:00:03", self.page.counts.text())
            self.assertIn("누적 25:00:03", self.page._badge.present.call_args.args[2])
            state.update(running=False)
            self.page._poll()
            self.assertIn("누적 25:00:03", self.page.counts.text())
            state.update(running=True, session="next", recording_folders=("next",),
                         recorded_seconds=.75)
            self.page._start(resume=True)
            self.assertIn("누적 25:00:04", self.page.counts.text())

    def test_active_play_and_failed_capture(self):
        self.busy.return_value = True
        self.page.record_start.click()
        self.factory.assert_not_called()
        self.busy.return_value = False
        self.recorder.start.side_effect = RuntimeError("게임 창 없음")
        self.page.record_start.click()
        self.assertFalse(self.page.is_recording())
        self.assertIn("게임 창 없음", self.page.operation.text())

    def test_recording_blocks_training_through_stop(self):
        self.page.record_start.click()
        self.assertIn("42", self.page.counts.text())
        self.page.record_stop.click()
        self.assertTrue(self.page.is_recording())
        self.assertFalse(self.page.vision_train.isEnabled())
        self.page._worker.join(2)
        self.app.processEvents()
        self.recorder.cancel.assert_called_once()
        self.assertFalse(self.page.is_recording())
        self.assertTrue(self.page.vision_train.isEnabled())

    def test_shutdown_stops_once(self):
        self.page.record_start.click()
        self.page.shutdown()
        self.page.shutdown()
        self.recorder.shutdown.assert_called_once()
        self.recorder.stop.assert_not_called()
        self.recorder.cancel.assert_not_called()

    def test_teacher_restores_only_explicit_choice(self):
        marker = self.root / "demo_teacher.enabled"
        self.assertFalse(self.page.teacher.isChecked())
        self.page.teacher.click()
        self.assertTrue(marker.is_file())
        reopened = self.new_page()
        self.assertTrue(reopened.teacher.isChecked())
        reopened.teacher.click()
        self.assertFalse(marker.exists())
        self.assertFalse(self.new_page().teacher.isChecked())

    def test_teacher_save_error_reverts_both_directions(self):
        for method, previous in (("touch", False), ("unlink", True)):
            with patch.object(Path, method, side_effect=PermissionError):
                self.page.teacher.click()
            self.assertEqual(self.page.teacher.isChecked(), previous)
            self.assertIn("저장 실패", self.page.teacher_error.text())
            self.page.teacher.click()
            self.assertFalse(self.page.teacher_error.text())
