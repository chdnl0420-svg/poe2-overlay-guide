import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PySide6.QtWidgets import QApplication

from play_runtime.learning_page import LearningPage


class VisionUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["vision", "-platform", "offscreen"])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        model = base / "vision-policy"
        model.mkdir()
        (model / "candidate.pt").touch()
        (model / "metrics.json").write_text('{"attack_recall":0.75,"promoted":true}')
        self.bridge = Mock()
        self.bridge.available.return_value = True
        self.bridge.model_ready.return_value = False
        self.bridge.train_vision.return_value = "학습 완료"
        self.session = Mock()
        self.session.run.return_value = "종료"
        modules = patch.dict(sys.modules, {"play_runtime.vision_bridge": self.bridge,
                                           "play_runtime.vision_session": self.session})
        modules.start()
        self.addCleanup(modules.stop)
        self.page = LearningPage(Mock(return_value=False), base / "training")
        self.addCleanup(self.page.deleteLater)
        self.addCleanup(self.page.shutdown)
        confirmation = patch.object(self.page, "_confirm_vision_play", return_value=False)
        self.confirm = confirmation.start()
        self.addCleanup(confirmation.stop)

    def finish(self):
        self.page._worker.join(2)
        self.app.processEvents()
        self.assertFalse(self.page.is_recording())

    def test_auto_restart_and_busy(self):
        page = self.page
        page.vision_auto.click()
        path = page.root / "sessions" / "one" / "manifest.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("{}\n")
        page.vision_preview.click()
        page._auto_tick()
        self.bridge.train_vision.assert_not_called()
        self.finish()
        page._auto_tick()
        self.finish()
        page.shutdown()
        reopened = LearningPage(Mock(return_value=False), page.root)
        self.addCleanup(reopened.deleteLater)
        self.addCleanup(reopened.shutdown)
        self.assertTrue(reopened.vision_auto.isChecked())
        self.assertIn("학습 완료", reopened.auto_history.text())
        reopened._auto_tick()
        self.bridge.train_vision.assert_called_once()

    def test_auto_once_per_change(self):
        page = self.page
        self.assertFalse(page.vision_auto.isChecked())
        page.vision_auto.click()
        for group in ("sessions", "vision_feedback"):
            path = page.root / group / "one" / "manifest.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text("{}\n")
        page.block_play.return_value = True
        page._auto_tick()
        self.bridge.train_vision.assert_not_called()
        page.block_play.return_value = False
        page._auto_tick()
        self.finish()
        path.unlink()
        page._auto_tick()
        self.bridge.train_vision.assert_called_once()
        path.write_text("{}\n{}\n")
        page.vision_train.click()
        self.finish()
        page._auto_tick()
        self.assertEqual(self.bridge.train_vision.call_count, 2)
        self.session.run.assert_not_called()
        page.vision_stop.click()
        self.assertFalse((page.root / "vision_auto.enabled").exists())

    def test_candidate_preview_and_explicit_play(self):
        page = self.page
        self.assertIn("75", page.vision_metrics.text())
        self.assertFalse(page.vision_play.isEnabled())
        page.vision_preview.click()
        self.assertTrue(page.is_recording())
        self.assertFalse(page.record_start.isEnabled())
        self.finish()
        self.assertTrue(self.session.run.call_args.kwargs["preview"])
        self.bridge.model_ready.return_value = True
        page._sync()
        self.session.run.assert_called_once()
        self.confirm.assert_not_called()
        self.confirm.return_value = True
        page.vision_play.click()
        self.confirm.assert_called_once()
        page.vision_stop.click()
        self.assertTrue(page._cancel.is_set())
        self.finish()
        self.assertFalse(self.session.run.call_args.kwargs["preview"])

    def test_accidental_play_and_changed_conditions(self):
        page = self.page
        self.bridge.model_ready.return_value = True
        page._sync()
        page.vision_play.click()
        self.confirm.assert_called_once()
        self.assertIsNone(page._job)
        self.session.run.assert_not_called()
        self.confirm.reset_mock()
        page.block_play.return_value = True
        page._vision("vision_play")
        page.block_play.return_value = False
        page._recording = True
        try:
            page._vision("vision_play")
        finally:
            page._recording = False
        self.confirm.assert_not_called()
        self.confirm.return_value = True
        page.block_play.side_effect = [False, True]
        page._vision("vision_play")
        page.block_play.side_effect = None
        self.bridge.model_ready.side_effect = [True, False]
        page._vision("vision_play")
        self.bridge.model_ready.side_effect = None
        self.assertEqual(self.confirm.call_count, 2)
        self.assertIsNone(page._job)
        self.session.run.assert_not_called()

    def test_local_only_and_automation_guard(self):
        page = self.page
        page.teacher.setChecked(True)
        page.block_play.return_value = True
        page.vision_train.click()
        self.assertIsNone(page._job)
        page.block_play.return_value = False
        page.vision_train.click()
        self.finish()
        self.assertEqual(self.bridge.train_vision.call_args.args[:2], (page.root, page._cancel))
        self.assertFalse(self.bridge.train_vision.call_args.kwargs)
        self.session.run.assert_not_called()
