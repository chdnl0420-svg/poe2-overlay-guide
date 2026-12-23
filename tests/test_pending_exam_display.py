import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PySide6.QtWidgets import QApplication

from play_runtime.learning_page import LearningPage


class PendingExamDisplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["pending-exam", "-platform", "offscreen"])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        model = base / "vision-policy"
        model.mkdir()
        (model / "candidate.pt").touch()
        (model / "metrics.json").write_text('{"attack_recall":0.75,"promoted":true}')
        bridge = Mock()
        bridge.available.return_value = True
        bridge.model_ready.return_value = False
        modules = patch.dict(sys.modules, {
            "play_runtime.vision_bridge": bridge,
            "play_runtime.vision_session": Mock(),
            "play_runtime.vision_teacher": Mock(),
        })
        modules.start()
        self.addCleanup(modules.stop)
        self.root = base / "training"
        self.page = LearningPage(Mock(return_value=False), self.root)
        self.addCleanup(self.page.deleteLater)
        self.addCleanup(self.page.shutdown)

    def _write_v2_status(self, payload):
        path = self.root / "vision_exam_v2" / "status.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload), encoding="utf-8")

    def _write_prior_history(self, rows):
        path = self.root / "vision_exam" / "results.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    def test_pending_exam_hides_false_zero_bars_and_shows_remaining_reason(self):
        (self.root / "vision_latest.json").write_text(json.dumps({"train_dodge_events": 37}), encoding="utf-8")
        self._write_v2_status(dict(
            ready=False, expected=8, required=20, score=None,
            action=0.0, attack=0.0, aim=0.0, dodge=0.0,
            matched=0, predicted=0, precision=0.0, recall=0.0, exam_id="pending1",
        ))
        self.page._refresh_exam()
        self.assertEqual(self.page._exam_score_value.text(), "—")
        self.assertEqual(self.page._exam_status_badge.text(), "새 시험 준비 중")
        for key in ("action", "attack", "aim"):
            bar, label, _ = self.page._exam_bars[key]
            self.assertEqual(label.text(), "—", key)
            self.assertEqual(bar.value(), 0, key)
        dodge_bar, dodge_label, _ = self.page._exam_bars["dodge"]
        self.assertEqual(dodge_label.text(), "표본 부족")
        self.assertEqual(dodge_bar.value(), 0)
        meta = self.page._exam_meta.text()
        self.assertIn("회피 8/20회", meta)
        self.assertIn("독립 회피 12회 더 필요", meta)
        self.assertIn("학습 회피 37회", meta)
        self.assertNotIn("기존 고정 시험", meta)

    def test_pending_exam_shows_prior_fixed_exam_regression_and_improvement(self):
        self._write_v2_status(dict(
            ready=False, expected=8, required=20, score=None,
            action=0.0, attack=0.0, aim=0.0, dodge=0.0,
            matched=0, predicted=0, precision=0.0, recall=0.0, exam_id="pending2",
        ))
        base_row = dict(
            time=100, exam_id="abcdefgh1234", score=84.0, previous_score=90.0,
            action=80.0, attack=70.0, dodge=60.0, aim=50.0, frames=100,
            regressed=True, outcome="성능 하락",
        )
        self._write_prior_history([base_row])
        self.page._refresh_exam()
        self.assertEqual(self.page._exam_status_badge.text(), "새 시험 준비 중")
        for key in ("action", "attack", "aim"):
            self.assertEqual(self.page._exam_bars[key][1].text(), "—")
        self.assertEqual(self.page._exam_bars["dodge"][1].text(), "표본 부족")
        meta = self.page._exam_meta.text()
        self.assertIn("독립 회피 12회 더 필요", meta)
        self.assertIn("기존 고정 시험 84.00 (-6.00, 성능 하락)", meta)

        improved_row = dict(base_row, time=200, score=91.5, previous_score=90.0,
                            regressed=False, outcome="성능 향상")
        self._write_prior_history([base_row, improved_row])
        self.page._refresh_exam()
        meta = self.page._exam_meta.text()
        self.assertIn("기존 고정 시험 91.50 (+1.50, 성능 향상)", meta)

    def test_pending_exam_without_prior_score_diff_omits_diff(self):
        self._write_v2_status(dict(
            ready=False, expected=5, required=20, score=None,
            action=0.0, attack=0.0, aim=0.0, dodge=0.0,
            matched=0, predicted=0, precision=0.0, recall=0.0, exam_id="pending3",
        ))
        self._write_prior_history([dict(
            time=100, exam_id="abcdefgh1234", score=88.5, previous_score=None,
            action=85.0, attack=80.0, dodge=75.0, aim=70.0, frames=100,
            regressed=False, outcome="기준 점수",
        )])
        self.page._refresh_exam()
        meta = self.page._exam_meta.text()
        self.assertIn("독립 회피 15회 더 필요", meta)
        self.assertNotIn("기존 고정 시험", meta)

    def test_unscored_samples_met_and_ready_transition_and_reset(self):
        self._write_prior_history([dict(
            time=100, exam_id="abcdefgh1234", score=84.0, previous_score=90.0,
            action=80.0, attack=70.0, dodge=60.0, aim=50.0, frames=100,
            regressed=True, outcome="성능 하락",
        )])
        self._write_v2_status(dict(
            ready=True, expected=20, required=20, score=None,
            action=0.0, attack=0.0, aim=0.0, dodge=0.0,
            matched=0, predicted=0, precision=0.0, recall=0.0, exam_id="pending4",
        ))
        self.page._refresh_exam()
        self.assertEqual(self.page._exam_score_value.text(), "—")
        self.assertEqual(self.page._exam_status_badge.text(), "새 시험 준비 중")
        for key in ("action", "attack", "aim"):
            self.assertEqual(self.page._exam_bars[key][1].text(), "—")
            self.assertEqual(self.page._exam_bars[key][0].value(), 0)
        self.assertEqual(self.page._exam_bars["dodge"][1].text(), "표본 부족")
        self.assertIn("독립 회피 0회 남음, 평가 대기", self.page._exam_meta.text())
        self.assertIn("기존 고정 시험 84.00 (-6.00, 성능 하락)", self.page._exam_meta.text())

        self._write_v2_status(dict(
            ready=True, expected=20, required=20, score=83.5,
            action=90.0, attack=83.0, aim=70.0, dodge=65.0,
            matched=13, predicted=15, precision=86.7, recall=65.0, exam_id="ready1",
        ))
        self.page._refresh_exam()
        self.assertEqual(self.page._exam_score_value.text(), "83.50")
        self.assertEqual(self.page._exam_status_badge.text(), "시험 완료")
        self.assertEqual(self.page._exam_bars["action"][1].text(), "90.00")
        self.assertEqual(self.page._exam_bars["attack"][1].text(), "83.00")
        self.assertEqual(self.page._exam_bars["aim"][1].text(), "70.00")
        self.assertEqual(self.page._exam_bars["dodge"][1].text(), "65.00")
        self.assertEqual(self.page._exam_bars["action"][0].value(), 900)
        meta = self.page._exam_meta.text()
        self.assertNotIn("독립 회피", meta)
        self.assertNotIn("기존 고정 시험", meta)
        self.assertIn("일치 13회", meta)

        self._write_v2_status(dict(
            ready=False, expected=0, required=20, score=None,
            action=90.0, attack=83.0, aim=70.0, dodge=65.0,
            matched=0, predicted=0, precision=0.0, recall=0.0, exam_id="reset1",
        ))
        self.page._refresh_exam()
        for key in ("action", "attack", "aim"):
            self.assertEqual(self.page._exam_bars[key][1].text(), "—")
            self.assertEqual(self.page._exam_bars[key][0].value(), 0)
        self.assertEqual(self.page._exam_bars["dodge"][1].text(), "표본 부족")
        self.assertEqual(self.page._exam_bars["dodge"][0].value(), 0)
        self.assertIn("독립 회피 20회 더 필요", self.page._exam_meta.text())

    def test_ready_exam_keeps_genuine_zero_component_score(self):
        self._write_v2_status(dict(
            ready=True, expected=20, required=20, score=70.0,
            action=90.0, attack=80.0, aim=60.0, dodge=0.0,
            matched=0, predicted=0, precision=0.0, recall=0.0, exam_id="ready_zero",
        ))
        self.page._refresh_exam()
        self.assertEqual(self.page._exam_score_value.text(), "70.00")
        self.assertEqual(self.page._exam_status_badge.text(), "시험 완료")
        self.assertEqual(self.page._exam_bars["dodge"][1].text(), "0.00")
        self.assertEqual(self.page._exam_bars["action"][1].text(), "90.00")
