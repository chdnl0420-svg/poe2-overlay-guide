import sys
import threading
import unittest
from pathlib import Path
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
        self.page = LearningPage(self.busy, Path("fake-training"))
        self.recorder = Mock()
        state = dict(running=True, frames=42, events=7, reason="", session="demo")
        self.recorder.status.return_value = state
        self.recorder.stop.side_effect = lambda: state.update(running=False)
        self.factory = Mock(return_value=self.recorder)
        modules = patch.dict(sys.modules, {
            "play_runtime.demo_recording": SimpleNamespace(DemoRecorder=self.factory),
            "play_runtime.demo_training": SimpleNamespace(train=self.train),
        })
        modules.start()
        self.addCleanup(modules.stop)
        self.addCleanup(self.page.deleteLater)
        self.addCleanup(self.page.shutdown)

    def train(self, root, stop, report):
        self.training_thread = threading.current_thread()
        report("검증 중")
        stop.wait(2)
        return {"promoted": False, "frames": 42}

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
        self.assertFalse(self.page.train_start.isEnabled())
        self.page._worker.join(2)
        self.app.processEvents()
        self.assertFalse(self.page.is_recording())
        self.assertTrue(self.page.train_start.isEnabled())

    def test_shutdown_stops_once(self):
        self.page.record_start.click()
        self.page.shutdown()
        self.page.shutdown()
        self.recorder.stop.assert_called_once()

    def test_cancel_and_show_unpromoted_stats(self):
        self.page.train_start.click()
        self.page.record_start.click()
        self.factory.assert_not_called()
        self.page.train_stop.click()
        self.page._worker.join(2)
        self.app.processEvents()
        self.assertIsNot(self.training_thread, threading.current_thread())
        self.assertFalse(self.page.is_training())
        self.assertIn("42", self.page.result.text())
