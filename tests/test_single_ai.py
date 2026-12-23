import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QPushButton, QStyle, QStyleOptionButton

from play_runtime.learning_page import LearningPage


class SingleAiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["ai", "-platform", "offscreen"])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.api = Mock()
        self.api.bridge.available.return_value = True
        self.api.bridge.train_vision.return_value = "학습 완료"
        modules = patch.dict(sys.modules, {
            "play_runtime.vision_bridge": self.api.bridge,
            "play_runtime.vision_teacher": self.api.teacher,
            "play_runtime.vision_judge": self.api.judge,
        })
        modules.start()
        self.addCleanup(modules.stop)
        self.page = LearningPage(lambda: False, self.root)
        self.addCleanup(self.page.deleteLater)
        self.addCleanup(self.page.shutdown)

    def finish(self):
        self.page._worker.join(2)
        self.app.processEvents()
        self.assertIsNone(self.page._job)

    def test_single_button_progress_and_cancel(self):
        p = self.page
        buttons = [b.text() for b in p.findChildren(QPushButton)]
        self.assertEqual(buttons.count("AI 학습"), 1)
        self.assertFalse(any("CPU" in text for text in buttons))
        self.assertFalse(hasattr(p, "train_start"))
        self.assertTrue(p._play_section._container.isHidden())
        self.assertTrue(p._settings_section._container.isHidden())
        self.api.bridge.train_vision.side_effect = lambda root, cancel, emit: (
            cancel.wait(2) and "학습 중지" or "학습 완료")
        p.vision_train.click()
        self.assertEqual(p.vision_train.text(), "학습 중지")
        self.assertFalse(p.record_start.isEnabled())
        p._progress("학습 진행 42% 검증 중")
        self.assertFalse(p._vision_progress_box.isHidden())
        self.assertEqual(p.vision_progress.value(), 42)
        self.assertIn("검증 중", p.vision_progress_detail.text())
        p.vision_train.click()
        self.assertTrue(p._cancel.is_set())
        self.finish()
        self.assertEqual(p.vision_train.text(), "AI 학습")
        self.assertTrue(p._vision_progress_box.isHidden())
        self.api.teacher.grade.assert_not_called()

    def test_manual_consent_and_idle_auto(self):
        p = self.page
        p.teacher.click()
        for _ in range(2):
            p.vision_train.click()
            self.finish()
        calls = [c[0] for c in self.api.mock_calls
                 if c[0] in ("teacher.grade", "bridge.train_vision")]
        self.assertEqual(calls, ["teacher.grade", "bridge.train_vision"] * 2)
        for call in self.api.bridge.train_vision.call_args_list:
            self.assertEqual(call.kwargs, {"teacher": True})
        p.vision_auto.click()
        p._auto_tick()
        self.assertIsNone(p._job)
        self.assertTrue(p.vision_train.isEnabled())
        path = self.root / "sessions/one/manifest.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("{}")
        p._auto_tick()
        self.finish()
        self.assertEqual(self.api.teacher.grade.call_count, 2)
        self.api.judge.judge_pending.assert_not_called()
        self.assertFalse(self.api.bridge.train_vision.call_args.kwargs)

    def test_exam_v2(self):
        p = self.page
        path = self.root / "vision_exam_v2/status.json"
        path.parent.mkdir()
        (self.root / "vision_latest.json").write_text('{"train_dodge_events":37}')
        row = dict(ready=False, expected=8, required=20, score=None, action=90,
                   attack=83, aim=70, dodge=0, matched=0, predicted=1,
                   precision=0, recall=0, exam_id="new")
        path.write_text(json.dumps(row))
        p._refresh_exam()
        self.assertEqual(p._exam_status_badge.text(), "새 시험 준비 중")
        self.assertIn("회피 8/20회", p._exam_meta.text())
        self.assertIn("학습 회피 37회", p._exam_meta.text())
        self.assertEqual(p._exam_bars["dodge"][1].text(), "표본 부족")
        row.update(ready=True, expected=20, score=83.5, dodge=65)
        path.write_text(json.dumps(row))
        p._refresh_exam()
        self.assertEqual(p._exam_score_value.text(), "83.50")
        self.assertEqual(p._exam_bars["dodge"][1].text(), "65.00")

    def _indicator_color(self, checkbox):
        self.app.processEvents()
        option = QStyleOptionButton()
        checkbox.initStyleOption(option)
        rect = checkbox.style().subElementRect(
            QStyle.SubElement.SE_CheckBoxIndicator, option, checkbox)
        image = checkbox.grab().toImage()
        return image.pixelColor(rect.center())

    def test_teacher_checkbox_keeps_mint_indicator_while_training(self):
        p = self.page
        p.resize(800, 600)
        p.show()
        self.addCleanup(p.close)
        self.api.bridge.train_vision.side_effect = (
            lambda root, cancel, emit, **kwargs: (
                cancel.wait(2) and "학습 중지" or "학습 완료"
            )
        )

        self.assertEqual(self._indicator_color(p.teacher), QColor("#0b1523"))
        p.vision_train.click()
        self.assertFalse(p.teacher.isEnabled())
        self.assertFalse(p.teacher.isChecked())
        self.assertEqual(self._indicator_color(p.teacher), QColor("#141f2e"))
        p.vision_train.click()
        self.finish()

        p.teacher.click()
        self.assertTrue(p.teacher.isChecked())
        self.assertEqual(self._indicator_color(p.teacher), QColor("#42e3b8"))
        p.vision_train.click()
        self.assertFalse(p.teacher.isEnabled())
        self.assertTrue(p.teacher.isChecked())
        self.assertEqual(self._indicator_color(p.teacher), QColor("#42e3b8"))
        p.vision_train.click()
        self.finish()
        self.assertTrue(p.teacher.isEnabled())
        self.assertEqual(self._indicator_color(p.teacher), QColor("#42e3b8"))
