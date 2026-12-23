import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QCheckBox, QLabel, QPushButton

from play_runtime.learning_page import LearningPage


EXPECTED_COST_TEXT = (
    "마스킹한 화면과 행동을 OpenAI에 전송합니다. "
    "수동 회당 100건, 자동 하루 100건 한도. 요금이 발생할 수 있습니다."
)


class VisibleExamSummaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["exam-summary", "-platform", "offscreen"])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "training"
        model = self.root.parent / "vision-policy"
        model.mkdir(parents=True, exist_ok=True)
        (model / "candidate.pt").touch()
        self.api = Mock()
        self.api.bridge.available.return_value = True
        self.api.bridge.model_ready.return_value = False
        self.api.bridge.train_vision.return_value = "학습 완료"
        self.api.teacher.grade.return_value = {"graded": 1, "attempts": 1}
        self.api.session.run.return_value = "종료"
        modules = patch.dict(sys.modules, {
            "play_runtime.vision_bridge": self.api.bridge,
            "play_runtime.vision_teacher": self.api.teacher,
            "play_runtime.vision_judge": self.api.judge,
            "play_runtime.vision_session": self.api.session,
        })
        modules.start()
        self.addCleanup(modules.stop)
        self.page = LearningPage(lambda: False, self.root)
        self.addCleanup(self.page.deleteLater)
        self.addCleanup(self.page.shutdown)
        self.page.resize(800, 600)
        self.page.show()
        self.addCleanup(self.page.close)
        self.app.processEvents()

    def _write_fixed_exam(self, rows):
        folder = self.root / "vision_exam"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "results.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n",
            encoding="utf-8",
        )

    def _write_new_exam(self, status):
        folder = self.root / "vision_exam_v2"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "status.json").write_text(json.dumps(status), encoding="utf-8")

    def _refresh(self):
        self.page._refresh_exam()
        self.page._sync_vision()
        self.app.processEvents()

    def test_hidden_when_no_exams_and_concise_cost_text_before_api_box(self):
        p = self.page
        self.assertIsInstance(p.exam_summary, QLabel)
        self.assertEqual(p.exam_summary.textFormat(), Qt.PlainText)
        self.assertEqual(p.exam_summary.text(), "")
        self.assertFalse(p.exam_summary.isVisibleTo(p))
        self.assertFalse(p._exam_panel.isVisibleTo(p))

        visible_buttons = [b.text() for b in p.findChildren(QPushButton) if b.isVisibleTo(p)]
        self.assertEqual(visible_buttons, ["녹화", "녹화 중지", "AI 학습", "AI 플레이"])
        visible_checkboxes = [c for c in p.findChildren(QCheckBox) if c.isVisibleTo(p)]
        self.assertEqual(visible_checkboxes, [])

        self.assertTrue(p.api_cost_notice.isVisibleTo(p))
        self.assertEqual(p.api_cost_notice.text(), EXPECTED_COST_TEXT)

        card_layout = p.exam_summary.parentWidget().layout()
        api_box = p.api_cost_notice.parentWidget()
        self.assertLess(card_layout.indexOf(p.exam_summary), card_layout.indexOf(api_box))

    def test_fixed_exam_only_baseline_improvement_and_regression(self):
        p = self.page
        self._write_fixed_exam([
            dict(time=1, exam_id="abcdefgh1234", score=78.25, previous_score=None,
                 action=80, attack=75, dodge=70, aim=85, frames=50,
                 regressed=False, outcome="기준 점수"),
        ])
        self._refresh()
        self.assertTrue(p.exam_summary.isVisibleTo(p))
        self.assertEqual(p.exam_summary.text(), "고정 시험 78.25/100")
        self.assertNotIn("새 시험", p.exam_summary.text())

        self._write_fixed_exam([
            dict(time=1, exam_id="abcdefgh1234", score=78.25, previous_score=None,
                 action=80, attack=75, dodge=70, aim=85, frames=50,
                 regressed=False, outcome="기준 점수"),
            dict(time=2, exam_id="abcdefgh1234", score=84.5, previous_score=78.25,
                 action=85, attack=84, dodge=82, aim=86, frames=50,
                 regressed=False, outcome="성능 향상"),
        ])
        self._refresh()
        self.assertTrue(p.exam_summary.isVisibleTo(p))
        self.assertEqual(p.exam_summary.text(), "고정 시험 78.25 → 84.50/100 (+6.25)")

        self._write_fixed_exam([
            dict(time=3, exam_id="abcdefgh1234", score=80.0, previous_score=84.5,
                 action=80, attack=80, dodge=80, aim=80, frames=50,
                 regressed=True, outcome="성능 하락"),
        ])
        self._refresh()
        self.assertEqual(p.exam_summary.text(), "고정 시험 84.50 → 80.00/100 (-4.50)")

    def test_new_exam_only_progress_waiting_and_ready_scores(self):
        p = self.page
        self._write_new_exam(dict(
            ready=False, expected=2, required=20, score=None,
            action=0, attack=0, aim=0, dodge=0,
            matched=0, predicted=0, precision=0, recall=0, exam_id="v2",
        ))
        self._refresh()
        self.assertTrue(p.exam_summary.isVisibleTo(p))
        self.assertEqual(p.exam_summary.text(), "새 시험 회피 2/20회 (18회 더 필요)")
        self.assertNotIn("고정 시험", p.exam_summary.text())

        self._write_new_exam(dict(
            ready=True, expected=20, required=20, score=None,
            action=0, attack=0, aim=0, dodge=0,
            matched=0, predicted=0, precision=0, recall=0, exam_id="v2",
        ))
        self._refresh()
        self.assertEqual(p.exam_summary.text(), "새 시험 회피 20/20회 (평가 대기)")

        self._write_new_exam(dict(
            ready=True, expected=20, required=20, score=83.5,
            action=90, attack=83, aim=70, dodge=65,
            matched=13, predicted=14, precision=92.9, recall=65.0, exam_id="v2",
        ))
        self._refresh()
        self.assertEqual(p.exam_summary.text(), "새 시험 83.50/100")

        self._write_new_exam(dict(
            ready=True, expected=20, required=20, score=85.25, previous_score=83.5,
            action=91, attack=84, aim=72, dodge=70,
            matched=14, predicted=14, precision=100.0, recall=70.0, exam_id="v2",
        ))
        self._refresh()
        self.assertEqual(p.exam_summary.text(), "새 시험 83.50 → 85.25/100 (+1.75)")

    def test_combined_independent_exams_and_hide_when_removed(self):
        p = self.page
        self._write_fixed_exam([
            dict(time=1, exam_id="abcdefgh1234", score=84.5, previous_score=81.0,
                 action=85, attack=84, dodge=82, aim=86, frames=50,
                 regressed=False, outcome="성능 향상"),
        ])
        self._write_new_exam(dict(
            ready=False, expected=2, required=20, score=None,
            action=0, attack=0, aim=0, dodge=0,
            matched=0, predicted=0, precision=0, recall=0, exam_id="v2",
        ))
        self._refresh()
        self.assertTrue(p.exam_summary.isVisibleTo(p))
        self.assertEqual(
            p.exam_summary.text(),
            "고정 시험 81.00 → 84.50/100 (+3.50)\n새 시험 회피 2/20회 (18회 더 필요)",
        )
        visible_buttons = [b.text() for b in p.findChildren(QPushButton) if b.isVisibleTo(p)]
        self.assertEqual(visible_buttons, ["녹화", "녹화 중지", "AI 학습", "AI 플레이"])

        (self.root / "vision_exam" / "results.jsonl").unlink()
        (self.root / "vision_exam_v2" / "status.json").unlink()
        self._refresh()
        self.assertFalse(p.exam_summary.isVisibleTo(p))
        self.assertEqual(p.exam_summary.text(), "")

    def test_training_completion_refreshes_summary_and_ignores_corrupt_files(self):
        p = self.page

        def train_and_write(root, cancel, emit, **kw):
            self._write_fixed_exam([
                dict(time=10, exam_id="abcdefgh1234", score=88.0, previous_score=84.5,
                     action=88, attack=88, dodge=88, aim=88, frames=50,
                     regressed=False, outcome="성능 향상"),
            ])
            self._write_new_exam(dict(
                ready=False, expected=5, required=20, score=None,
                action=0, attack=0, aim=0, dodge=0,
                matched=0, predicted=0, precision=0, recall=0, exam_id="v2",
            ))
            return "학습 완료"

        self.api.bridge.train_vision.side_effect = train_and_write
        p.vision_train.click()
        if p._worker:
            p._worker.join(2)
        self.app.processEvents()
        self.assertTrue(p.exam_summary.isVisibleTo(p))
        self.assertEqual(
            p.exam_summary.text(),
            "고정 시험 84.50 → 88.00/100 (+3.50)\n새 시험 회피 5/20회 (15회 더 필요)",
        )

        (self.root / "vision_exam" / "results.jsonl").write_text("{bad json\n", encoding="utf-8")
        (self.root / "vision_exam_v2" / "status.json").write_text("{bad json", encoding="utf-8")
        self._refresh()
        self.assertFalse(p.exam_summary.isVisibleTo(p))
        self.assertEqual(p.exam_summary.text(), "")


if __name__ == "__main__":
    unittest.main()
