import os
import sys
import tempfile
from threading import Event
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PySide6.QtWidgets import QApplication

import play_runtime.learning_page as learning_page_mod
from play_runtime.learning_page import LearningPage


_STEP_TIMEOUT = 2.5
_FORBIDDEN_SUCCESS_OR_SECONDARY = (
    "학습 완료",
    "모델 채택 완료",
    "미리보기 저장 완료",
    "100%",
    "보조 시험",
    "WinError 10054",
)


class LearningFailureProgressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["learning-failure", "-platform", "offscreen"])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp_base = Path(tmp.name).resolve()
        self.appdata = self.tmp_base / "appdata"
        self.localappdata = self.tmp_base / "localappdata"
        self.appdata.mkdir(parents=True, exist_ok=True)
        self.localappdata.mkdir(parents=True, exist_ok=True)

        env_patch = patch.dict(
            os.environ,
            {
                "APPDATA": str(self.appdata),
                "LOCALAPPDATA": str(self.localappdata),
            },
        )
        env_patch.start()
        self.addCleanup(env_patch.stop)

        self.guide_dir = self.localappdata / "Poe2Guide"
        self.root = self.guide_dir / "training"
        self.policy_dir = self.guide_dir / "vision-policy"
        self.policy_dir.mkdir(parents=True, exist_ok=True)
        (self.policy_dir / "candidate.pt").write_bytes(b"fake-candidate")

        self._seed_recording("rec_001")

        self.api = Mock()
        self.api.bridge.available.return_value = True
        self.api.bridge.model_ready.return_value = False
        self.api.bridge.practice_ready.return_value = False
        self.api.bridge.train_vision.return_value = "화면 학습 완료 · 별도 세션 검증 통과"
        self.api.teacher.grade.return_value = {"graded": 1, "attempts": 1}
        self.api.judge.judge_pending.return_value = {
            "judged": 0,
            "accepted": 0,
            "unknown": 0,
            "failed": 0,
            "pending": 0,
        }
        self.api.session.run.return_value = "종료"
        self.api.companions.run_companions.return_value = {}
        self.api.companions.format_companion_lines.return_value = []

        modules = patch.dict(
            sys.modules,
            {
                "play_runtime.vision_bridge": self.api.bridge,
                "play_runtime.vision_teacher": self.api.teacher,
                "play_runtime.vision_judge": self.api.judge,
                "play_runtime.vision_session": self.api.session,
                "play_runtime.vision_companions": self.api.companions,
            },
        )
        modules.start()
        self.addCleanup(modules.stop)

        comp_patch = patch.object(learning_page_mod, "vision_companions", self.api.companions)
        comp_patch.start()
        self.addCleanup(comp_patch.stop)

        self.page = LearningPage(lambda: False, self.root)
        self.page.resize(860, 640)
        self.page.show()
        self.addCleanup(self.page.deleteLater)
        self.addCleanup(self.page.close)
        self.addCleanup(self.page.shutdown)
        self._pump_events()

    def _seed_recording(self, name: str, content: str = '{"t": 0.1}\n') -> Path:
        session = self.root / "sessions" / name
        session.mkdir(parents=True, exist_ok=True)
        manifest = session / "manifest.jsonl"
        manifest.write_text(content, encoding="utf-8")
        return manifest

    def _pump_events(self, cycles: int = 4) -> None:
        for _ in range(cycles):
            self.app.processEvents()

    def _wait_until(self, predicate, *, timeout: float = _STEP_TIMEOUT, label: str = "condition") -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.app.processEvents()
            if predicate():
                return
            time.sleep(0.01)
        self.app.processEvents()
        self.assertTrue(predicate(), f"Timed out waiting for {label}")

    def _finish_job(self, *, timeout: float = _STEP_TIMEOUT) -> None:
        if self.page._worker is not None:
            deadline = time.monotonic() + timeout
            while self.page._worker is not None and self.page._worker.is_alive() and time.monotonic() < deadline:
                self.app.processEvents()
                self.page._worker.join(0.02)
            if self.page._worker is not None:
                self.assertFalse(self.page._worker.is_alive(), "Worker thread did not exit within timeout")
        self._wait_until(lambda: self.page._job is None, timeout=timeout, label="job completion")
        self._pump_events()

    def _assert_primary_failure_visible_and_status(self, required_tokens: tuple[str, ...]) -> dict:
        page = self.page
        self.assertFalse(page.is_training())
        self.assertIsNone(page._job)
        self.assertEqual(page.vision_train.text(), "AI 학습")
        self.assertTrue(page.vision_status.isVisibleTo(page))

        status_label = page.vision_status.text()
        for token in required_tokens:
            self.assertIn(token, status_label)
        for forbidden in _FORBIDDEN_SUCCESS_OR_SECONDARY:
            self.assertNotIn(forbidden, status_label)

        self.assertFalse(page.operation.isVisibleTo(page))
        for forbidden in _FORBIDDEN_SUCCESS_OR_SECONDARY:
            self.assertNotIn(forbidden, page.operation.text())

        self.assertNotEqual(page.vision_progress.value(), 100)
        self.assertNotIn("100%", page._vision_progress_percent.text())
        if page._vision_progress_box.isVisibleTo(page):
            self.assertFalse(
                page.vision_progress.minimum() == 0 and page.vision_progress.maximum() == 0
            )
            progress_blob = " ".join((
                page.vision_progress_detail.text(),
                page._vision_progress_percent.text(),
            ))
            for forbidden in _FORBIDDEN_SUCCESS_OR_SECONDARY:
                self.assertNotIn(forbidden, progress_blob)

        status = page.learning_status()
        self.assertFalse(status["running"])
        self.assertEqual(status["stage"], "error")
        self.assertEqual(status["mode"], "idle")
        self.assertTrue(status["error"])
        self.assertIsNot(status["progress"]["percent"], 100)
        self.assertNotEqual(status["progress"]["percent"], 100)
        for token in required_tokens:
            self.assertIn(token, status["error"])
            self.assertIn(token, status["status_text"])
        for field in (status["error"], status["status_text"], status["progress"]["detail"]):
            for forbidden in _FORBIDDEN_SUCCESS_OR_SECONDARY:
                self.assertNotIn(forbidden, field)
        return status

    def test_returned_korean_failure_preserves_primary_failure_over_companion_and_auto_log(self):
        page = self.page

        def companion_secondary_noise(root, cancel, emit=None, *, log=None, **kwargs):
            if callable(emit):
                emit("UI 보조 시험 시작")
                emit("보조 시험 실행 중 (UI)")
                emit("UI 보조 시험 완료")
                emit("학습 진행 100% 보조 시험 완료")
                emit("이동 보조 시험 오류")
            if callable(log):
                log("보조 시험 실패 (이동: [WinError 10054] 원격 호스트에 의해 강제로 끊겼습니다)")
            raise ConnectionResetError("[WinError 10054] 원격 호스트에 의해 강제로 끊겼습니다")

        self.api.companions.run_companions.side_effect = companion_secondary_noise

        cases = (
            ("comma_mid_progress", "화면 학습 실패, 모델 학습 (WinError 5)", False),
            ("middle_dot_mid_progress", "화면 학습 실패 · 모델 학습 (WinError 5)", False),
            ("comma_after_premature_100", "화면 학습 실패, 모델 학습 (WinError 5)", True),
        )
        for label, failure_result, emit_100 in cases:
            with self.subTest(case=label):
                self.api.companions.run_companions.reset_mock()

                def fake_train(root, cancel, emit, _res=failure_result, _e100=emit_100, **kwargs):
                    emit("학습 진행 0% 학습 준비")
                    emit("학습 진행 55% 모델 학습 중")
                    if _e100:
                        emit("학습 진행 100% 모델 채택 완료")
                    return _res

                self.api.bridge.train_vision.side_effect = fake_train
                page.vision_train.click()
                self._finish_job()

                self.api.companions.run_companions.assert_not_called()
                status = self._assert_primary_failure_visible_and_status(("화면 학습 실패", "WinError 5"))
                self.assertIsNone(status["progress"]["percent"])
                self.assertFalse(status["progress"]["indeterminate"])

        self.api.companions.run_companions.reset_mock()
        self._seed_recording("rec_auto_fail", '{"t": 0.2}\n')
        self.api.bridge.train_vision.side_effect = (
            lambda root, cancel, emit, **kwargs: (
                emit("학습 진행 35% 모델 학습 중"),
                "화면 학습 실패, 모델 학습 (WinError 5)",
            )[1]
        )
        with patch("play_runtime.learning_page.time.monotonic", return_value=100.0):
            page._auto_tick()
            self._finish_job()

        status = self._assert_primary_failure_visible_and_status(("화면 학습 실패", "WinError 5"))
        self.assertIsNone(status["progress"]["percent"])
        self.assertFalse(page._attempt.is_file())
        log_text = (self.root / "vision_auto.log").read_text(encoding="utf-8")
        self.assertIn("화면 학습 실패", log_text)
        self.assertIn("WinError 5", log_text)
        self.assertIn("WinError 5", page.auto_history.text())

    def test_primary_raise_before_companions_skips_companions_and_reports_error(self):
        page = self.page
        self.api.companions.run_companions.side_effect = ConnectionResetError(
            "[WinError 10054] 원격 호스트에 의해 강제로 끊겼습니다"
        )

        def raising_train(root, cancel, emit, **kwargs):
            emit("학습 진행 0% 학습 준비")
            emit("학습 진행 45% 모델 학습 중")
            raise PermissionError("[WinError 5] 액세스가 거부되었습니다")

        self.api.bridge.train_vision.side_effect = raising_train
        page.vision_train.click()
        self._finish_job()

        self.api.companions.run_companions.assert_not_called()
        status = self._assert_primary_failure_visible_and_status(("WinError 5",))
        self.assertIn("실패", page.vision_status.text())
        self.assertIsNone(status["progress"]["percent"])

        self._seed_recording("rec_auto_raise", '{"t": 0.3}\n')
        with patch("play_runtime.learning_page.time.monotonic", return_value=200.0):
            page._auto_tick()
            self._finish_job()

        self.api.companions.run_companions.assert_not_called()
        self._assert_primary_failure_visible_and_status(("WinError 5",))
        log_text = (self.root / "vision_auto.log").read_text(encoding="utf-8")
        self.assertIn("WinError 5", log_text)

    def test_trailing_secondary_progress_success_and_error_events_never_hide_primary_failure(self):
        page = self.page
        trailing_events = (
            "학습 진행 100% 모델 채택 완료",
            "UI 보조 시험 완료",
            "보조 시험 실행 중 (이동)",
            "이동 보조 시험 오류",
            "보조 시험 실패 (이동: [WinError 10054])",
        )

        scenarios = (
            (
                "returned_failure",
                lambda root, cancel, emit, **kwargs: (
                    emit("학습 진행 30% 데이터 준비"),
                    "화면 학습 실패, 모델 학습 (WinError 5)",
                )[1],
                ("화면 학습 실패", "WinError 5"),
            ),
            (
                "raised_permission_error",
                Mock(side_effect=PermissionError("[WinError 5] 액세스가 거부되었습니다")),
                ("WinError 5",),
            ),
        )

        for label, train_side_effect, required in scenarios:
            with self.subTest(scenario=label):
                self.api.bridge.train_vision.side_effect = train_side_effect
                page.vision_train.click()
                self._finish_job()

                for message in trailing_events:
                    page.progress.emit(message)
                self._pump_events()
                for message in trailing_events:
                    page._progress(message)
                self._pump_events()

                status = self._assert_primary_failure_visible_and_status(required)
                self.assertIsNone(status["progress"]["percent"])

    def test_cancellation_during_primary_and_companion_stages_and_trailing_events(self):
        page = self.page

        entered_train = Event()

        def cancellable_train(root, cancel, emit, **kwargs):
            emit("학습 진행 42% 모델 학습 중")
            entered_train.set()
            cancel.wait(_STEP_TIMEOUT)
            return "학습 중지" if cancel.is_set() else "화면 학습 완료"

        self.api.bridge.train_vision.side_effect = cancellable_train
        page.vision_train.click()
        self._wait_until(entered_train.is_set, label="entered_train")
        self._wait_until(
            lambda: page.learning_status()["progress"]["percent"] == 42,
            label="primary progress 42",
        )

        page.vision_train.click()
        self.assertTrue(page._cancel.is_set())
        self._finish_job()

        page.progress.emit("학습 진행 100% 모델 채택 완료")
        page.progress.emit("UI 보조 시험 완료")
        self._pump_events()

        self.api.companions.run_companions.assert_not_called()
        self.assertEqual(page.vision_status.text(), "시각 AI 정지")
        self.assertFalse(page.operation.isVisibleTo(page))
        self.assertFalse(page._vision_progress_box.isVisibleTo(page))
        self.assertNotEqual(page.vision_progress.value(), 100)
        cancel_status = page.learning_status()
        self.assertFalse(cancel_status["running"])
        self.assertEqual(cancel_status["stage"], "idle")
        self.assertEqual(cancel_status["error"], "")
        self.assertIsNone(cancel_status["progress"]["percent"])

        entered_companions = Event()

        def ok_train(root, cancel, emit, **kwargs):
            emit("학습 진행 100% 모델 채택 완료")
            return "화면 학습 완료 · 별도 세션 검증 통과"

        def cancellable_companions(root, cancel, emit=None, *, log=None, **kwargs):
            if callable(emit):
                emit("UI 보조 시험 시작")
            entered_companions.set()
            cancel.wait(_STEP_TIMEOUT)
            return {"ui": {"status": "cancelled"}}

        self.api.bridge.train_vision.side_effect = ok_train
        self.api.companions.run_companions.side_effect = cancellable_companions

        page.vision_train.click()
        self._wait_until(entered_companions.is_set, label="entered_companions")
        page.vision_train.click()
        self.assertTrue(page._cancel.is_set())
        self._finish_job()

        self.assertEqual(page.vision_status.text(), "시각 AI 정지")
        self.assertFalse(page._vision_progress_box.isVisibleTo(page))
        self.assertNotEqual(page.vision_progress.value(), 100)
        comp_cancel_status = page.learning_status()
        self.assertFalse(comp_cancel_status["running"])
        self.assertEqual(comp_cancel_status["stage"], "idle")
        self.assertEqual(comp_cancel_status["error"], "")
        self.assertIsNone(comp_cancel_status["progress"]["percent"])

    def test_legacy_success_companion_error_logging_and_keep_model_preserved(self):
        page = self.page

        def ok_train(root, cancel, emit, **kwargs):
            emit("학습 진행 0% 학습 준비")
            emit("학습 진행 100% 모델 채택 완료")
            return "화면 학습 완료 · 별도 세션 검증 통과"

        def failing_companions(root, cancel, emit=None, *, log=None, **kwargs):
            if callable(emit):
                emit("UI 보조 시험 시작")
                emit("보조 시험 실행 중 (UI)")
            raise ConnectionResetError("[WinError 10054] 원격 호스트에 의해 강제로 끊겼습니다")

        self.api.bridge.train_vision.side_effect = ok_train
        self.api.companions.run_companions.side_effect = failing_companions

        with self.assertLogs("play_runtime.learning_page", level="WARNING") as captured:
            page.vision_train.click()
            self._finish_job()

        self.assertIn("화면 학습 완료", page.vision_status.text())
        self.assertTrue(page._attempt.is_file())
        ok_status = page.learning_status()
        self.assertFalse(ok_status["running"])
        self.assertEqual(ok_status["stage"], "idle")
        self.assertEqual(ok_status["error"], "")
        log_text = (self.root / "vision_auto.log").read_text(encoding="utf-8")
        self.assertIn("보조 시험", log_text)
        self.assertIn("WinError 10054", log_text)
        self.assertTrue(any("WinError 10054" in row for row in captured.output))

        self.api.companions.run_companions.side_effect = None
        self.api.companions.run_companions.return_value = {}
        for legacy_msg in (
            "검증 성능 하락으로 기존 모델과 지표를 유지했습니다.",
            "새 학습 자료가 없어 기존 모델을 유지했습니다.",
        ):
            with self.subTest(legacy_msg=legacy_msg):
                self.api.bridge.train_vision.side_effect = (
                    lambda root, cancel, emit, _m=legacy_msg, **kwargs: (
                        emit("학습 진행 100% 기존 모델 유지"),
                        _m,
                    )[1]
                )
                page.vision_train.click()
                self._finish_job()
                self.assertEqual(page.vision_status.text(), legacy_msg)
                settled = page.learning_status()
                self.assertFalse(settled["running"])
                self.assertEqual(settled["stage"], "idle")
                self.assertEqual(settled["error"], "")

    def test_recovery_clears_primary_failure_on_subsequent_success(self):
        page = self.page
        self.api.bridge.train_vision.side_effect = (
            lambda root, cancel, emit, **kwargs: "화면 학습 실패, 모델 학습 (WinError 5)"
        )
        page.vision_train.click()
        self._finish_job()
        self.assertEqual(page.learning_status()["stage"], "error")

        self.api.bridge.train_vision.side_effect = (
            lambda root, cancel, emit, **kwargs: (
                emit("학습 진행 0% 학습 준비"),
                emit("학습 진행 100% 모델 채택 완료"),
                "화면 학습 완료 · 별도 세션 검증 통과",
            )[2]
        )
        page.vision_train.click()
        self._finish_job()
        recovered = page.learning_status()
        self.assertFalse(recovered["running"])
        self.assertEqual(recovered["stage"], "idle")
        self.assertEqual(recovered["error"], "")
        self.assertIn("화면 학습 완료", page.vision_status.text())

    def test_failed_result_after_prior_100_clears_stale_progress_even_without_progress_events(self):
        page = self.page
        self.api.bridge.train_vision.side_effect = (
            lambda root, cancel, emit, **kwargs: (
                emit("학습 진행 0% 학습 준비"),
                emit("학습 진행 100% 모델 채택 완료"),
                "화면 학습 완료 · 별도 세션 검증 통과",
            )[2]
        )
        page.vision_train.click()
        self._finish_job()
        self.assertTrue(page._vision_progress_box.isVisibleTo(page))
        self.assertEqual(page.learning_status()["progress"]["percent"], 100)

        page._auto_job = True
        page._attempted = False
        page._vision_progress_seen = False
        page._job = "vision_train"
        page._done("", "화면 학습 실패, 모델 학습 (WinError 5)")
        self._pump_events()

        status = self._assert_primary_failure_visible_and_status(("화면 학습 실패", "WinError 5"))
        self.assertFalse(page._vision_progress_box.isVisibleTo(page))
        self.assertIsNone(status["progress"]["percent"])
        self.assertFalse(status["progress"]["indeterminate"])


if __name__ == "__main__":
    unittest.main()
