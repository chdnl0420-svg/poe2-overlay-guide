import json
import sys
import tempfile
from threading import Event
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QCheckBox, QPushButton

from play_runtime.learning_page import LearningPage


class SingleAiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["ai", "-platform", "offscreen"])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        model = self.root.parent / "vision-policy"
        model.mkdir(exist_ok=True)
        (model / "candidate.pt").touch()
        self.api = Mock()
        self.api.bridge.available.return_value = True
        self.api.bridge.model_ready.return_value = False
        self.api.bridge.train_vision.return_value = "학습 완료"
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

    def finish(self):
        if self.page._worker:
            self.page._worker.join(2)
        self.app.processEvents()
        self.assertIsNone(self.page._job)

    def test_visible_controls_progress_and_training_cancel(self):
        p = self.page
        p.resize(800, 600)
        p.show()
        self.addCleanup(p.close)
        self.app.processEvents()

        visible_buttons = [b.text() for b in p.findChildren(QPushButton) if b.isVisibleTo(p)]
        self.assertEqual(visible_buttons, ["녹화", "녹화 중지", "AI 학습", "AI 플레이"])
        visible_checkboxes = [c for c in p.findChildren(QCheckBox) if c.isVisibleTo(p)]
        self.assertEqual(visible_checkboxes, [])
        self.assertFalse(hasattr(p, "train_start"))
        self.assertTrue(p.history_tabs.isVisibleTo(p))
        self.assertTrue(p.api_cost_notice.isVisibleTo(p))
        self.assertIn("100", p.api_cost_notice.text())
        self.assertTrue(p.counts.isVisibleTo(p))
        self.assertFalse(p._exam_panel.isVisibleTo(p))

        entered = Event()

        def fake_train(root, cancel, emit, **kw):
            entered.set()
            return "학습 중지" if cancel.wait(2) else "학습 완료"

        self.api.bridge.train_vision.side_effect = fake_train
        p.vision_train.click()
        self.assertEqual(p.vision_train.text(), "학습 중지")
        self.assertFalse(p.record_start.isEnabled())
        self.assertTrue(entered.wait(2))
        p._progress("학습 진행 42% 검증 중")
        self.assertFalse(p._vision_progress_box.isHidden())
        self.assertEqual(p.vision_progress.value(), 42)
        self.assertIn("검증 중", p.vision_progress_detail.text())
        p.vision_train.click()
        self.assertTrue(p._cancel.is_set())
        self.finish()
        self.assertEqual(p.vision_train.text(), "AI 학습")
        self.assertTrue(p._vision_progress_box.isHidden())
        self.assertTrue(p.vision_auto.isChecked())
        self.assertTrue((self.root / "vision_auto.enabled").is_file())
        self.api.teacher.grade.assert_called_once()

    def test_play_button_toggle_and_esc_stop_preserve_confirmation(self):
        p = self.page
        self.api.bridge.model_ready.return_value = True
        p._sync()
        self.assertTrue(p.vision_play.isEnabled())
        self.api.session.run.side_effect = lambda root, cancel, emit, preview=False: (
            cancel.wait(2) and "정지" or "종료")

        with patch.object(p, "_confirm_vision_play", return_value=True) as confirm:
            p.vision_play.click()
            confirm.assert_called_once()
            self.assertEqual(p.vision_play.text(), "플레이 중지")
            self.assertTrue(p.vision_play.isEnabled())
            p.vision_play.click()
            self.assertTrue(p._cancel.is_set())
            self.finish()
            self.assertEqual(p.vision_play.text(), "AI 플레이")
            self.assertTrue(p.vision_auto.isChecked())
            self.assertTrue((self.root / "vision_auto.enabled").is_file())

            p.vision_play.click()
            self.assertEqual(p.vision_play.text(), "플레이 중지")
            p.eventFilter(p, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
            self.assertTrue(p._cancel.is_set())
            self.finish()
            self.assertEqual(p.vision_play.text(), "AI 플레이")

    def test_manual_default_teacher_and_idle_auto(self):
        p = self.page
        for _ in range(2):
            p.vision_train.click()
            self.finish()
        calls = [c[0] for c in self.api.mock_calls
                 if c[0] in ("teacher.grade", "bridge.train_vision")]
        self.assertEqual(calls, ["teacher.grade", "bridge.train_vision"] * 2)
        for call in self.api.bridge.train_vision.call_args_list:
            self.assertEqual(call.kwargs, {"teacher": True})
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
        self.assertEqual(self.api.bridge.train_vision.call_args.kwargs, {"manual": False})

    def test_manual_grade_api_errors_and_missing_key_fallback_to_local(self):
        p = self.page
        cases = [
            ("missing_key", {"status": "API 키 없음 로컬 학습만 진행", "attempts": 0}),
            ("failed_report", {"failed": True, "attempts": 1}),
            ("exception", RuntimeError("openai down")),
        ]
        for label, outcome in cases:
            self.api.bridge.train_vision.reset_mock()
            self.api.teacher.grade.reset_mock()
            if isinstance(outcome, Exception):
                self.api.teacher.grade.side_effect = outcome
                self.api.teacher.grade.return_value = None
            else:
                self.api.teacher.grade.side_effect = None
                self.api.teacher.grade.return_value = outcome
            with self.subTest(label=label):
                p.vision_train.click()
                self.finish()
                self.api.teacher.grade.assert_called_once()
                self.api.bridge.train_vision.assert_called_once()
                self.assertEqual(self.api.bridge.train_vision.call_args.kwargs, {})
        log_text = (self.root / "vision_auto.log").read_text(encoding="utf8")
        self.assertIn("API 채점", log_text)

    def test_manual_grade_cancelled_does_not_fallback(self):
        p = self.page

        def cancel_during_grade(root, cancel, emit):
            cancel.set()
            raise RuntimeError("interrupted")

        self.api.teacher.grade.side_effect = cancel_during_grade
        p.vision_train.click()
        self.finish()
        self.api.bridge.train_vision.assert_not_called()

        self.api.teacher.grade.side_effect = None
        self.api.teacher.grade.return_value = {"cancelled": True}
        p.vision_train.click()
        self.finish()
        self.api.bridge.train_vision.assert_not_called()

    def test_auto_judge_failure_continues_local_and_preserves_cancel(self):
        p = self.page
        session = self.root / "sessions/one/manifest.jsonl"
        session.parent.mkdir(parents=True)
        session.write_text("{}\n")
        pending = self.root / "vision_pending/batch1"
        pending.mkdir(parents=True)
        (pending / "closed.flag").touch()

        self.api.judge.judge_pending.side_effect = RuntimeError("judge timeout")
        p._auto_tick()
        self.finish()
        self.api.judge.judge_pending.assert_called_once()
        self.api.bridge.train_vision.assert_called_once()
        self.assertEqual(self.api.bridge.train_vision.call_args.kwargs, {"manual": False})

        session.write_text("{}\n{}\n")
        self.api.bridge.train_vision.reset_mock()
        self.api.judge.judge_pending.side_effect = None
        self.api.judge.judge_pending.return_value = dict(
            judged=0, accepted=0, unknown=0, failed=2, pending=2)
        p._auto_tick()
        self.finish()
        self.api.bridge.train_vision.assert_called_once()
        self.assertEqual(self.api.bridge.train_vision.call_args.kwargs, {"manual": False})
        self.assertIn("API 판정", (self.root / "vision_auto.log").read_text(encoding="utf8"))

        session.write_text("{}\n{}\n{}\n")
        self.api.bridge.train_vision.reset_mock()

        def cancel_in_judge(root, cancel, emit):
            p._cancel_vision()
            self.assertTrue(cancel.is_set())
            raise RuntimeError("cancelled judge")

        self.api.judge.judge_pending.side_effect = cancel_in_judge
        p._auto_tick()
        self.finish()
        self.api.bridge.train_vision.assert_not_called()
        self.assertTrue(p.vision_auto.isChecked())
        self.assertTrue((self.root / "vision_auto.enabled").is_file())
        p._auto_tick()
        self.assertIsNone(p._job)
        self.api.bridge.train_vision.assert_not_called()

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

    def test_idle_auto_skip_settles_without_retry_loop_and_manual_still_runs(self):
        p = self.page
        skip_messages = [
            "새 학습 자료가 없어 보류 자료를 자동 재시도하지 않고 기존 모델을 유지했습니다.",
            "새 학습 자료가 없고 보류 자료는 현재 기준 모델에서 이미 재평가해 기존 모델을 유지했습니다.",
            "학습 가능한 새 프레임이 없어 기존 모델을 유지했습니다.",
            "새 학습 자료가 없어 기존 모델을 유지했습니다.",
            "새 자료 없음",
        ]
        for idx, message in enumerate(skip_messages):
            self.api.bridge.train_vision.reset_mock()
            self.api.teacher.grade.reset_mock()
            self.api.bridge.train_vision.return_value = message
            session = self.root / f"sessions/s_{idx}/manifest.jsonl"
            session.parent.mkdir(parents=True, exist_ok=True)
            session.write_text("{}\n", encoding="utf8")
            with self.subTest(message=message):
                with patch("play_runtime.learning_page.time.monotonic", return_value=100 + idx * 10):
                    p._auto_tick()
                    self.finish()
                self.api.bridge.train_vision.assert_called_once()
                self.assertEqual(self.api.bridge.train_vision.call_args.kwargs, {"manual": False})
                self.assertEqual(p._retry_at, 0)
                self.assertEqual(p._tries, 0)
                self.assertTrue(p._attempt.is_file())
                with patch("play_runtime.learning_page.time.monotonic", return_value=100 + idx * 10 + 1):
                    p._auto_tick()
                self.assertIsNone(p._job)
                with patch("play_runtime.learning_page.time.monotonic", return_value=100 + idx * 10 + 600):
                    p._auto_tick()
                self.assertIsNone(p._job)
                self.api.bridge.train_vision.assert_called_once()

        self.api.bridge.train_vision.reset_mock()
        self.api.teacher.grade.reset_mock()
        self.api.bridge.train_vision.return_value = "학습 완료"
        p.vision_train.click()
        self.finish()
        self.api.teacher.grade.assert_called_once()
        self.api.bridge.train_vision.assert_called_once()
        self.assertEqual(self.api.bridge.train_vision.call_args.kwargs, {"teacher": True})

    def test_real_bridge_worker_mode_distinguishes_idle_auto_and_manual(self):
        from play_runtime import vision_bridge as real_bridge

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        training = base / "training"
        model_dir = base / "vision-policy"
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "candidate.pt").touch()
        session = training / "sessions/b1/manifest.jsonl"
        session.parent.mkdir(parents=True, exist_ok=True)
        session.write_text("{}\n", encoding="utf8")

        modes = []

        class FakeWorker:
            def __init__(self, mode, cancel=None):
                modes.append(mode)

            def receive(self, timeout):
                return {
                    "skipped": True,
                    "skip_reason": "deferred_auto_skipped" if modes[-1].endswith("_auto") else "deferred_already_retried",
                    "regressed": False,
                }

            def close(self):
                pass

        with patch.dict(sys.modules, {"play_runtime.vision_bridge": real_bridge}), \
                patch.object(real_bridge, "_base", return_value=base), \
                patch.object(real_bridge, "available", return_value=True), \
                patch.object(real_bridge, "_Worker", FakeWorker):
            page = LearningPage(lambda: False, training)
            self.addCleanup(page.deleteLater)
            self.addCleanup(page.shutdown)

            page._auto_tick()
            if page._worker:
                page._worker.join(2)
            self.app.processEvents()
            self.assertEqual(modes, ["train_auto"])
            self.assertEqual(page._tries, 0)
            self.assertEqual(page._retry_at, 0)

            page._auto_tick()
            self.assertIsNone(page._job)
            self.assertEqual(modes, ["train_auto"])

            self.api.teacher.grade.return_value = {"graded": 0, "attempts": 0}
            page.vision_train.click()
            if page._worker:
                page._worker.join(2)
            self.app.processEvents()
            self.assertEqual(modes, ["train_auto", "train_teacher"])

            self.api.teacher.grade.return_value = {"failed": True, "attempts": 0}
            page.vision_train.click()
            if page._worker:
                page._worker.join(2)
            self.app.processEvents()
            self.assertEqual(modes, ["train_auto", "train_teacher", "train"])
