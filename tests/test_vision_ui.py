import sys
import json
import tempfile
from threading import Event
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PySide6.QtWidgets import QApplication

from play_runtime import vision_bridge as _real_vision_bridge
from play_runtime import vision_session as _real_vision_session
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
        self.teacher = Mock()
        self.teacher.grade.return_value = {"graded": 1, "attempts": 1}
        modules = patch.dict(sys.modules, {"play_runtime.vision_bridge": self.bridge,
                                           "play_runtime.vision_session": self.session,
                                           "play_runtime.vision_teacher": self.teacher})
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
        self.assertTrue(page.vision_judge.isChecked())
        self.assertTrue(page.vision_auto.isChecked())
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
        self.bridge.model_ready.return_value = True
        page._sync()
        path = page.root / "sessions" / "one" / "manifest.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("{}\n")
        self.confirm.return_value = True
        page.vision_play.click()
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

    def test_auto_once_per_change_and_explicit_stop_suppression(self):
        page = self.page
        self.assertTrue(page.vision_auto.isChecked())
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

        path.write_text("{}\n{}\n{}\n")
        entered = Event()

        def slow_train(root, cancel, emit, **kw):
            entered.set()
            return "학습 중지" if cancel.wait(2) else "학습 완료"

        self.bridge.train_vision.side_effect = slow_train
        page._auto_tick()
        self.assertEqual(page.vision_train.text(), "학습 중지")
        self.assertTrue(entered.wait(2))
        page.vision_train.click()
        self.finish()
        self.assertEqual(self.bridge.train_vision.call_count, 3)
        self.assertTrue(page.vision_auto.isChecked())
        self.assertTrue((page.root / "vision_auto.enabled").is_file())
        self.assertTrue((page.root / "vision_judge.enabled").is_file())

        self.bridge.train_vision.side_effect = None
        self.bridge.train_vision.return_value = "학습 완료"
        page._auto_tick()
        self.assertIsNone(page._job)
        self.assertEqual(self.bridge.train_vision.call_count, 3)

        entered.clear()
        self.bridge.train_vision.side_effect = slow_train
        page.vision_train.click()
        self.assertTrue(entered.wait(2))
        page.vision_train.click()
        self.finish()
        self.assertEqual(self.bridge.train_vision.call_count, 4)

        self.bridge.train_vision.side_effect = None
        self.bridge.train_vision.return_value = "학습 완료"
        page._auto_tick()
        self.assertIsNone(page._job)
        self.assertEqual(self.bridge.train_vision.call_count, 4)

        path.write_text("{}\n{}\n{}\n{}\n")
        page._auto_tick()
        self.finish()
        self.assertEqual(self.bridge.train_vision.call_count, 5)

    def test_explicit_play_and_stop_toggle(self):
        page = self.page
        self.assertIn("75", page.vision_metrics.text())
        self.assertFalse(page.vision_play.isEnabled())
        self.bridge.model_ready.return_value = True
        page._sync()
        self.assertTrue(page.vision_play.isEnabled())
        self.confirm.assert_not_called()
        self.confirm.return_value = True
        self.session.run.side_effect = lambda root, cancel, emit, preview=False: (
            cancel.wait(2) and "정지" or "종료")
        page.vision_play.click()
        self.confirm.assert_called_once()
        self.assertTrue(page.is_recording())
        self.assertFalse(page.record_start.isEnabled())
        self.assertEqual(page.vision_play.text(), "AI 플레이 중 (Esc 종료)")
        page.vision_play.click()
        self.assertFalse(page._cancel.is_set())
        page._cancel_vision(reason="escape")
        self.assertTrue(page._cancel.is_set())
        self.finish()
        self.assertEqual(page.vision_play.text(), "AI 플레이")
        self.assertFalse(self.session.run.call_args.kwargs["preview"])
        self.assertTrue((page.root / "vision_auto.enabled").is_file())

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

    def test_manual_fallback_and_automation_guard(self):
        page = self.page
        self.assertTrue(page.teacher.isChecked())
        page.block_play.return_value = True
        page.vision_train.click()
        self.assertIsNone(page._job)
        page.block_play.return_value = False
        self.teacher.grade.return_value = {"status": "API 키 없음 로컬 학습만 진행", "attempts": 0}
        page.vision_train.click()
        self.finish()
        self.assertEqual(self.bridge.train_vision.call_args.args[:2], (page.root, page._cancel))
        self.assertFalse(self.bridge.train_vision.call_args.kwargs)
        self.session.run.assert_not_called()

    def test_practice_opt_in_confirmation_distinction_and_stop(self):
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtGui import QKeyEvent
        from PySide6.QtWidgets import QLabel, QPushButton

        page = self.page
        self.bridge.model_ready.return_value = False
        self.bridge.practice_ready.return_value = True
        page._sync()

        page.resize(800, 600)
        page.show()
        self.addCleanup(page.close)
        self.app.processEvents()
        visible_buttons = [b.text() for b in page.findChildren(QPushButton) if b.isVisibleTo(page)]
        self.assertEqual(visible_buttons, ["녹화", "녹화 중지", "AI 학습", "전체 재학습", "AI 플레이", "저장"])
        self.assertTrue(page.vision_play.isEnabled())
        self.assertEqual(page._vision_state_pill.text(), "연습 가능")
        self.assertIn("미달", page._vision_lock_label.text())
        self.assertIn("피드백", page._vision_lock_label.text())

        normal_dlg = page._build_vision_play_dialog(practice=False)
        practice_dlg = page._build_vision_play_dialog(practice=True)
        self.addCleanup(normal_dlg.deleteLater)
        self.addCleanup(practice_dlg.deleteLater)
        normal_text = " ".join(lbl.text() for lbl in normal_dlg.findChildren(QLabel))
        practice_text = " ".join(lbl.text() for lbl in practice_dlg.findChildren(QLabel))
        self.assertNotEqual(normal_dlg.windowTitle(), practice_dlg.windowTitle())
        self.assertIn("연습", practice_dlg.windowTitle())
        self.assertIn("미달", practice_text)
        self.assertIn("사망", practice_text)
        self.assertIn("피드백", practice_text)
        self.assertIn("장비", practice_text)
        self.assertIn("Esc", practice_text)
        self.assertNotIn("사망", normal_text)
        practice_btns = {b.text(): b for b in practice_dlg.findChildren(QPushButton)}
        self.assertIn("연습 플레이 시작", practice_btns)
        self.assertIn("취소", practice_btns)
        self.assertFalse(practice_btns["연습 플레이 시작"].autoDefault())
        self.assertEqual(practice_btns["연습 플레이 시작"].focusPolicy(), Qt.FocusPolicy.NoFocus)
        self.assertTrue(practice_btns["취소"].isDefault())

        self.confirm.return_value = False
        page.vision_play.click()
        self.confirm.assert_called_once_with(practice=True)
        self.assertIsNone(page._job)
        self.session.run.assert_not_called()

        self.confirm.reset_mock()
        self.confirm.return_value = True
        self.session.run.side_effect = lambda root, cancel, emit, **kw: (
            cancel.wait(2) and "정지" or "종료")
        page.vision_play.click()
        self.confirm.assert_called_once_with(practice=True)
        self.assertEqual(page.vision_play.text(), "AI 플레이 중 (Esc 종료)")
        self.assertEqual(page._vision_state_pill.text(), "연습 중")
        page.eventFilter(page, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
        self.assertTrue(page._cancel.is_set())
        self.finish()
        self.assertEqual(page.vision_play.text(), "AI 플레이")
        self.assertTrue(self.session.run.call_args.kwargs.get("practice"))
        self.assertFalse(self.session.run.call_args.kwargs.get("preview"))
        self.assertIsNotNone(self.session.run.call_args.kwargs.get("expected_files"))

        page.vision_play.click()
        self.assertEqual(self.confirm.call_count, 2)
        page.vision_play.click()
        self.assertFalse(page._cancel.is_set())
        page.eventFilter(page, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier))
        self.finish()

    def test_confirmation_verifies_same_files_and_mode_and_blocks_auto_practice(self):
        page = self.page
        folder = page.root.parent / "vision-policy"
        candidate = folder / "candidate.pt"
        metrics = folder / "metrics.json"
        candidate.write_bytes(b"first-candidate")
        metrics.write_text('{"promoted":false}', encoding="utf8")

        self.bridge.model_ready.return_value = False
        self.bridge.practice_ready.return_value = True
        page._sync()

        def mutate_candidate(*, practice=False):
            candidate.write_bytes(b"second-candidate")
            return True

        self.confirm.side_effect = mutate_candidate
        page.vision_play.click()
        self.assertIsNone(page._job)
        self.session.run.assert_not_called()
        self.assertIn("변경", page.vision_status.text())

        def mutate_metrics(*, practice=False):
            metrics.write_text('{"promoted":false,"changed":1}', encoding="utf8")
            return True

        self.confirm.side_effect = mutate_metrics
        page.vision_play.click()
        self.assertIsNone(page._job)
        self.session.run.assert_not_called()

        self.confirm.side_effect = None
        self.confirm.return_value = True
        self.bridge.model_ready.side_effect = [True, False]
        self.bridge.practice_ready.return_value = True
        page._vision("vision_play")
        self.bridge.model_ready.side_effect = None
        self.assertIsNone(page._job)
        self.session.run.assert_not_called()

        self.bridge.model_ready.return_value = False
        self.bridge.practice_ready.return_value = True
        page._sync()
        path = page.root / "sessions" / "one" / "manifest.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("{}\n")
        page._auto_tick()
        self.finish()
        self.session.run.assert_not_called()

    def test_real_bridge_rejects_corrupt_and_enables_legitimate_below_threshold(self):
        import hashlib
        real_bridge = _real_vision_bridge

        page = self.page
        folder = page.root.parent / "vision-policy"
        candidate = folder / "candidate.pt"
        metrics = folder / "metrics.json"

        with patch.dict(sys.modules, {"play_runtime.vision_bridge": real_bridge}):
            with patch.object(real_bridge, "available", return_value=True):
                candidate.write_bytes(b"")
                metrics.write_text('{"promoted":false}', encoding="utf8")
                page._sync()
                self.assertFalse(page.vision_play.isEnabled())

                candidate.write_bytes(b"real-candidate-bytes")
                valid_below = dict(
                    promoted=False,
                    sha256=hashlib.sha256(b"real-candidate-bytes").hexdigest(),
                    train_sessions=["s1"],
                    validation_sessions=["s2"],
                    validation_frames=80,
                    active_frames=50,
                    mouse_frames=10,
                    attacks=8,
                    dodges=2,
                    active_accuracy=.55,
                    baseline=.4,
                    attack_precision=.5,
                    attack_recall=.4,
                    dodge_recall=.2,
                    cursor_error=.25,
                    center_error=.3,
                )
                metrics.write_text(json.dumps(valid_below), encoding="utf8")
                page._sync()
                self.assertTrue(page.vision_play.isEnabled())
                self.assertEqual(page._vision_state_pill.text(), "연습 가능")

                overlap = dict(valid_below, validation_sessions=["s1"])
                metrics.write_text(json.dumps(overlap), encoding="utf8")
                page._sync()
                self.assertFalse(page.vision_play.isEnabled())
                self.assertEqual(page._vision_state_pill.text(), "플레이 잠김")

    def test_end_to_end_real_bridge_and_session_run(self):
        import hashlib
        real_bridge = _real_vision_bridge
        real_session = _real_vision_session

        page = self.page
        folder = page.root.parent / "vision-policy"
        candidate = folder / "candidate.pt"
        metrics = folder / "metrics.json"
        candidate.write_bytes(b"below-threshold-model")
        below = dict(
            promoted=False,
            sha256=hashlib.sha256(b"below-threshold-model").hexdigest(),
            train_sessions=["s1"],
            validation_sessions=["s2"],
            validation_frames=80,
            active_frames=50,
            mouse_frames=10,
            attacks=8,
            dodges=2,
            active_accuracy=.55,
            baseline=.4,
            attack_precision=.5,
            attack_recall=.4,
            dodge_recall=.2,
            cursor_error=.25,
            center_error=.3,
        )
        metrics.write_text(json.dumps(below), encoding="utf8")

        fake_play = Mock()
        with patch.dict(sys.modules, {
            "play_runtime.vision_bridge": real_bridge,
            "play_runtime.vision_session": real_session,
        }):
            with patch.object(real_bridge, "available", return_value=True), \
                 patch.object(real_session, "_play", fake_play):
                page._sync()
                self.assertTrue(page.vision_play.isEnabled())
                self.confirm.return_value = True
                page.vision_play.click()
                self.finish()
                self.confirm.assert_called_once_with(practice=True)
                fake_play.assert_called_once()
                self.assertIs(fake_play.call_args.kwargs.get("practice"), True)

                fake_play.reset_mock()
                self.confirm.reset_mock()
                candidate.write_bytes(b"qualified-model")
                qualified = dict(
                    below,
                    promoted=True,
                    sha256=hashlib.sha256(b"qualified-model").hexdigest(),
                    validation_frames=120,
                    active_frames=100,
                    mouse_frames=30,
                    attacks=30,
                    dodges=10,
                    active_accuracy=.9,
                    baseline=.5,
                    attack_precision=.9,
                    attack_recall=.9,
                    dodge_recall=.8,
                    cursor_error=.1,
                    center_error=.3,
                )
                metrics.write_text(json.dumps(qualified), encoding="utf8")
                page._sync()
                self.assertEqual(page._vision_state_pill.text(), "플레이 가능")
                page.vision_play.click()
                self.finish()
                self.confirm.assert_called_once_with(practice=False)
                fake_play.assert_called_once()
                self.assertIs(fake_play.call_args.kwargs.get("practice"), False)
