import sys
import json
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

    def test_exam_tail(self):
        folder = self.page.root / "vision_exam"
        folder.mkdir(parents=True, exist_ok=True)
        rows = [dict(time=i, exam_id="abcdefgh1234", score=90-i, previous_score=90,
                     action=80, attack=70, dodge=60, aim=50, frames=10,
                     regressed=True, outcome="성능 하락") for i in range(1, 7)]
        (folder / "results.jsonl").write_text("\n".join(map(json.dumps, rows))+"\n")
        self.page._refresh_exam()
        text = self.page.vision_exam.text()
        self.assertTrue(self.page._exam_history_section._container.isHidden())
        self.assertIn("84.00/100", self.page._exam_history_detail.text())
        self.assertEqual(self.page._exam_status_badge.text(), "새 시험 준비 중")
        self.assertIn("abcdefgh", text)
        self.assertIn("84.00/100", text)
        self.assertIn("-6.00", text)
        self.assertEqual(text.count("성능 하락"), 5)
        self.assertNotIn("89.00", text)
        path = folder / "results.jsonl"
        offset = path.stat().st_size
        with path.open("a", encoding="utf8") as stream:
            stream.write(json.dumps(dict(rows[-1], score=91, regressed=False,
                                         outcome="성능 향상")) + "\n")
        report = self.page.root.parent / "vision-policy" / "metrics.json"
        report.write_text(json.dumps({"exam_adoptions": {str(offset): "검증 통과"}}))
        self.page._refresh_exam()
        self.assertIn("채택, 검증 통과", self.page.vision_exam.text())

    def finish(self):
        if self.page._worker:
            self.page._worker.join(2)
        self.app.processEvents()
        self.assertFalse(self.page.is_recording())

    def test_busy_judge_and_threshold(self):
        page = self.page
        page.block_play.return_value = True
        judge = Mock()
        judge.judge_pending.return_value = dict(judged=16, accepted=16, unknown=0, failed=0, pending=0)
        page.vision_judge.click()
        page._auto_tick()
        self.assertIsNone(page._worker)
        page.vision_auto.click()
        page._auto_tick()
        self.assertIsNone(page._job)
        pending = page.root / "vision_pending/one"
        pending.mkdir(parents=True)
        (pending / "closed.flag").touch()
        with patch.dict(sys.modules, {"play_runtime.vision_judge": judge}):
            for name, count in (("raw", 20), ("api_a", 15), ("api_b", 1), ("api_c", 16)):
                path = page.root / "vision_feedback" / name / "manifest.jsonl"
                path.parent.mkdir(parents=True)
                path.write_text('{}\n' * count)
                page._auto_tick()
                page._auto_tick()
                self.finish()
                self.assertEqual(self.bridge.train_vision.call_count, int(name in ("api_b", "api_c")))
        self.assertEqual(judge.judge_pending.call_count, 4)
        self.session.run.assert_not_called()

    def test_retry_after_failure(self):
        page = self.page
        page.vision_auto.click()
        path = page.root / "sessions/one/manifest.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("{}")
        self.bridge.train_vision.side_effect = ["화면 학습 실패", "학습 완료"]
        for now, calls in ((10, 1), (309, 1), (310, 2), (620, 2)):
            with patch("play_runtime.learning_page.time.monotonic", return_value=now):
                page._auto_tick()
                self.finish()
                self.assertEqual(self.bridge.train_vision.call_count, calls)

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
            path = page.root / group / ("api_one" if group == "vision_feedback" else "one") / "manifest.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text("{}\n")
        page.block_play.return_value = True
        page._auto_tick()
        self.finish()
        self.bridge.train_vision.assert_not_called()
        page.block_play.return_value = False
        page._auto_tick()
        self.finish()
        path.unlink()
        page._auto_tick()
        self.finish()
        self.bridge.train_vision.assert_called_once()
        path.write_text("{}\n{}\n")
        page.vision_train.click()
        self.finish()
        page._auto_tick()
        self.finish()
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
        self.assertFalse(page.teacher.isChecked())
        page.block_play.return_value = True
        page.vision_train.click()
        self.assertIsNone(page._job)
        page.block_play.return_value = False
        page.vision_train.click()
        self.finish()
        self.assertEqual(self.bridge.train_vision.call_args.args[:2], (page.root, page._cancel))
        self.assertFalse(self.bridge.train_vision.call_args.kwargs)
        self.session.run.assert_not_called()
