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
        self.recorder.cancel.side_effect = lambda: state.update(running=False)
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
        self.assertFalse(self.page.train_start.isEnabled())
        self.page._worker.join(2)
        self.app.processEvents()
        self.recorder.cancel.assert_called_once()
        self.assertFalse(self.page.is_recording())
        self.assertTrue(self.page.train_start.isEnabled())

    def test_shutdown_stops_once(self):
        self.page.record_start.click()
        self.page.shutdown()
        self.page.shutdown()
        self.recorder.shutdown.assert_called_once()
        self.recorder.stop.assert_not_called()
        self.recorder.cancel.assert_not_called()

    def test_cumulative_results_and_one_time_api_choice(self):
        self.assertEqual(self.page.train_start.text(), "누적 학습 시작")
        stats = dict(train_samples=80, validation_samples=20, new_samples=7,
                     checkpoint_saved=True, promoted=False)
        self.page.teacher.setChecked(True)
        with patch.object(sys.modules["play_runtime.demo_training"], "train", side_effect=[
                stats, dict(stats, promoted=True), dict(stats, checkpoint_saved=False),
                RuntimeError("저장 실패")]) as train:
            for expected in ("기존 모델 유지", "새 모델 적용", "원본 녹화를 보관", "원본 녹화를 보관"):
                self.page.train_start.click()
                self.page._worker.join(2)
                self.app.processEvents()
                result = self.page.result.text()
                self.assertIn(expected, result)
                if train.call_count == 1:
                    for part in ("누적 학습 80", "누적 검증 20", "신규 7", "체크포인트 저장 완료", "원본 녹화를 보관"):
                        self.assertIn(part, result)
                    self.assertNotIn("삭제할 수", result)
                if train.call_count >= 3:
                    self.assertNotIn("삭제할 수", result)
            self.assertEqual([call.kwargs for call in train.call_args_list],
                             [{"api_teacher": True}, {}, {}, {}])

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
        self.assertIn("원본 녹화를 보관", self.page.result.text())
