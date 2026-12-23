import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent, QShowEvent
from PySide6.QtWidgets import QApplication

from play_runtime import vision_companions
from play_runtime.learning_page import LearningPage

_MIDDLE_DOTS = ("·", "•", "ㆍ", "・", "∙", "⋅")


class LearningStageProgressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["stage-progress", "-platform", "offscreen"])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "training"
        self.policy_dir = self.base / "vision-policy"
        self.policy_dir.mkdir(parents=True, exist_ok=True)
        (self.policy_dir / "candidate.pt").touch()

        self.bridge = Mock()
        self.bridge.available.return_value = True
        self.bridge.model_ready.return_value = False
        self.bridge.practice_ready.return_value = False
        self.bridge.train_vision.return_value = "화면 학습 완료 · 별도 세션 검증 통과"

        self.teacher = Mock()
        self.teacher.grade.return_value = {"graded": 2, "attempts": 2}

        self.judge = Mock()
        self.judge.judge_pending.return_value = dict(
            judged=0, accepted=0, unknown=0, failed=0, pending=0
        )

        self.session = Mock()
        self.session.run.return_value = "종료"

        self.run_comp = Mock(return_value={})

        modules = patch.dict(
            sys.modules,
            {
                "play_runtime.vision_bridge": self.bridge,
                "play_runtime.vision_teacher": self.teacher,
                "play_runtime.vision_judge": self.judge,
                "play_runtime.vision_session": self.session,
            },
        )
        modules.start()
        self.addCleanup(modules.stop)

        comp_patch = patch.object(vision_companions, "run_companions", self.run_comp)
        comp_patch.start()
        self.addCleanup(comp_patch.stop)

        self.page = LearningPage(lambda: False, self.root)
        self.addCleanup(self.page.deleteLater)
        self.addCleanup(self.page.shutdown)
        self.page.resize(900, 640)
        self.page.show()
        self.addCleanup(self.page.close)
        self.app.processEvents()

    def _gate(self):
        ev = threading.Event()
        self.addCleanup(ev.set)
        return ev

    def _finish(self):
        if self.page._worker:
            self.page._worker.join(3)
        self.app.processEvents()
        self.assertIsNone(self.page._job)

    def _assert_no_middle_dots(self):
        p = self.page
        texts = [
            p.vision_status.text(),
            p.vision_progress_detail.text(),
            p._vision_progress_percent.text(),
            p.vision_progress.accessibleDescription(),
        ]
        for text in texts:
            for dot in _MIDDLE_DOTS:
                self.assertNotIn(dot, text, text)

    def _make_manifest(self, group, name, body='{"frame": 1}\n'):
        path = self.root / group / name / "manifest.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body, encoding="utf-8")
        return path

    def test_immediate_indeterminate_before_worker_launch_and_persists_through_sync_refresh(self):
        p = self.page
        self.assertFalse(p._vision_progress_box.isVisible())
        self.assertFalse(p.vision_progress.isVisible())

        worker_gate = self._gate()
        seen_before_launch = {}
        orig_launch = p._launch

        def inspect_before_launch(job, task, **kwargs):
            seen_before_launch["box_visible"] = p._vision_progress_box.isVisible()
            seen_before_launch["bar_visible"] = p.vision_progress.isVisible()
            seen_before_launch["range"] = (p.vision_progress.minimum(), p.vision_progress.maximum())
            seen_before_launch["detail"] = p.vision_progress_detail.text()
            seen_before_launch["badge"] = p._vision_progress_percent.text()
            seen_before_launch["mcp"] = p.learning_status()
            return orig_launch(job, task, **kwargs)

        def blocked_grade(root, cancel, emit):
            worker_gate.wait(3)
            return {"graded": 0, "attempts": 0}

        self.teacher.grade.side_effect = blocked_grade
        with patch.object(p, "_launch", side_effect=inspect_before_launch):
            p.vision_train.click()

        self.assertTrue(seen_before_launch["box_visible"])
        self.assertTrue(seen_before_launch["bar_visible"])
        self.assertEqual(seen_before_launch["range"], (0, 0))
        self.assertTrue(seen_before_launch["detail"])
        self.assertNotIn("%", seen_before_launch["badge"])
        self.assertIsNone(seen_before_launch["mcp"]["progress"]["percent"])
        self.assertTrue(seen_before_launch["mcp"]["progress"]["indeterminate"])
        self.assertEqual(
            seen_before_launch["mcp"]["progress"]["detail"],
            seen_before_launch["detail"],
        )

        self.app.processEvents()
        p._sync()
        p._sync_vision()
        p._refresh_exam()
        p.showEvent(QShowEvent())
        p.hide()
        p.show()
        self.app.processEvents()
        self.assertTrue(p._vision_progress_box.isVisible())
        self.assertTrue(p.vision_progress.isVisible())
        self.assertEqual((p.vision_progress.minimum(), p.vision_progress.maximum()), (0, 0))
        st = p.learning_status()
        self.assertTrue(st["running"])
        self.assertEqual(st["stage"], "training")
        self.assertIsNone(st["progress"]["percent"])
        self.assertTrue(st["progress"]["indeterminate"])
        self._assert_no_middle_dots()

        worker_gate.set()
        self._finish()

    def test_snapshot_emits_real_manifest_counts_without_extra_disk_pass(self):
        p = self.page
        self._make_manifest("sessions", "s1")
        self._make_manifest("sessions", "s2")
        self._make_manifest("vision_feedback", "api_f1")
        self._make_manifest("vision_feedback", "raw_ignored")

        emitted = []
        glob_calls = []
        orig_glob = Path.glob

        def counting_glob(self_path, pattern):
            if pattern == "*/manifest.jsonl":
                glob_calls.append(self_path.name)
            return orig_glob(self_path, pattern)

        with patch.object(Path, "glob", counting_glob):
            snap = p._snapshot(False, False, emit=emitted.append)

        self.assertEqual(len(snap), 3)
        self.assertEqual(glob_calls, ["sessions", "vision_feedback"])
        self.assertIn("학습 자료 확인 0/3건", emitted)
        self.assertIn("학습 자료 확인 1/3건", emitted)
        self.assertIn("학습 자료 확인 2/3건", emitted)
        self.assertIn("학습 자료 확인 3/3건", emitted)

        empty_emitted = []
        empty_root = self.base / "empty_training"
        empty_page = LearningPage(lambda: False, empty_root)
        self.addCleanup(empty_page.deleteLater)
        self.addCleanup(empty_page.shutdown)
        empty_snap = empty_page._snapshot(False, False, emit=empty_emitted.append)
        self.assertEqual(empty_snap, {})
        self.assertEqual(empty_emitted, ["학습 자료 확인 0/0건"])

    def test_full_pipeline_all_stages_visible_contracts_and_mcp_sync(self):
        p = self.page
        self._make_manifest("sessions", "s1")
        self._make_manifest("sessions", "s2")

        stage_keys = (
            "split",
            "split_done",
            "api",
            "api_cap",
            "neural",
            "validation",
            "adoption",
            "bridge100",
            "comp_ui_start",
            "comp_ui_done",
            "comp_nav_legacy",
            "comp_nav_skip",
            "comp_quest_err",
        )
        gates = {name: self._gate() for name in stage_keys}
        reached = {name: threading.Event() for name in stage_keys}

        def step(name, emit, msg):
            emit(msg)
            reached[name].set()
            gates[name].wait(3)

        def fake_grade(root, cancel, emit):
            step("split", emit, "시험 분리 2/5세션")
            step("split_done", emit, "시험 분리 5/5세션")
            step("api", emit, "API 채점 12/100 (상한)")
            step("api_cap", emit, "API 채점 100/100 (상한)")
            return {"graded": 100, "attempts": 100}

        def fake_train(root, cancel, emit, **kwargs):
            step("neural", emit, "학습 진행 35% 학습 8/16 프레임")
            step("validation", emit, "학습 진행 82% 별도 세션 검증 중")
            step("adoption", emit, "학습 진행 99% 모델 채택 검토")
            step("bridge100", emit, "학습 진행 100% 모델 채택 완료")
            return "화면 학습 완료 · 별도 세션 검증 통과"

        def fake_companions(root, cancel, emit, log=None):
            step("comp_ui_start", emit, "UI 보조 시험 시작")
            step("comp_ui_done", emit, "UI 보조 시험 완료")
            step("comp_nav_legacy", emit, "보조 시험 실행 중 (이동)")
            step("comp_nav_skip", emit, "이동 보조 시험 건너뜀")
            step("comp_quest_err", emit, "퀘스트 보조 시험 오류")
            return {}

        self.teacher.grade.side_effect = fake_grade
        self.bridge.train_vision.side_effect = fake_train
        self.run_comp.side_effect = fake_companions

        p.vision_train.click()

        self.assertTrue(reached["split"].wait(3))
        self.app.processEvents()
        self.assertTrue(p._vision_progress_box.isVisible())
        self.assertEqual((p.vision_progress.minimum(), p.vision_progress.maximum()), (0, 5))
        self.assertEqual(p.vision_progress.value(), 2)
        self.assertEqual(p._vision_progress_percent.text(), "2/5세션")
        self.assertNotIn("%", p._vision_progress_percent.text())
        self.assertIn("시험 분리", p.vision_progress_detail.text())
        st = p.learning_status()
        self.assertIsNone(st["progress"]["percent"])
        self.assertFalse(st["progress"]["indeterminate"])
        self.assertIn("시험 분리", st["progress"]["detail"])
        self._assert_no_middle_dots()
        gates["split"].set()

        self.assertTrue(reached["split_done"].wait(3))
        self.app.processEvents()
        self.assertEqual((p.vision_progress.minimum(), p.vision_progress.maximum()), (0, 5))
        self.assertEqual(p.vision_progress.value(), 5)
        self.assertEqual(p._vision_progress_percent.text(), "5/5세션")
        self.assertNotEqual(p._vision_progress_percent.text(), "완료")
        self.assertIsNone(p.learning_status()["progress"]["percent"])
        gates["split_done"].set()

        for key, expected_num in (("api", "12/100"), ("api_cap", "100/100")):
            self.assertTrue(reached[key].wait(3), key)
            self.app.processEvents()
            self.assertTrue(p._vision_progress_box.isVisible(), key)
            self.assertEqual((p.vision_progress.minimum(), p.vision_progress.maximum()), (0, 0), key)
            self.assertIn(expected_num, p._vision_progress_percent.text(), key)
            self.assertNotIn("%", p._vision_progress_percent.text(), key)
            self.assertIn("상한", p.vision_progress_detail.text(), key)
            st = p.learning_status()
            self.assertIsNone(st["progress"]["percent"], key)
            self.assertTrue(st["progress"]["indeterminate"], key)
            self.assertEqual(st["progress"]["detail"], p.vision_progress_detail.text(), key)
            self._assert_no_middle_dots()
            gates[key].set()

        self.assertTrue(reached["neural"].wait(3))
        self.app.processEvents()
        self.assertTrue(p._vision_progress_box.isVisible())
        self.assertEqual((p.vision_progress.minimum(), p.vision_progress.maximum()), (0, 100))
        self.assertEqual(p.vision_progress.value(), 35)
        self.assertEqual(p._vision_progress_percent.text(), "35%")
        st = p.learning_status()
        self.assertEqual(st["progress"]["percent"], 35)
        self.assertFalse(st["progress"]["indeterminate"])
        self._assert_no_middle_dots()
        gates["neural"].set()

        self.assertTrue(reached["validation"].wait(3))
        self.app.processEvents()
        self.assertEqual(p.vision_progress.value(), 82)
        self.assertIn("검증", p.vision_progress_detail.text())
        gates["validation"].set()

        self.assertTrue(reached["adoption"].wait(3))
        self.app.processEvents()
        self.assertEqual(p.vision_progress.value(), 99)
        self.assertIn("채택", p.vision_progress_detail.text())
        gates["adoption"].set()

        self.assertTrue(reached["bridge100"].wait(3))
        self.app.processEvents()
        self.assertTrue(p._vision_progress_box.isVisible())
        self.assertEqual((p.vision_progress.minimum(), p.vision_progress.maximum()), (0, 0))
        self.assertIn("기본", p._vision_progress_percent.text())
        self.assertIn("보조 시험", p.vision_progress_detail.text())
        self.assertNotEqual(p._vision_progress_percent.text(), "완료")
        st = p.learning_status()
        self.assertTrue(st["running"])
        self.assertIsNone(st["progress"]["percent"])
        self.assertTrue(st["progress"]["indeterminate"])
        self._assert_no_middle_dots()
        gates["bridge100"].set()

        for key, expected_detail, expected_badge in (
            ("comp_ui_start", "UI 보조 시험 시작", "UI 진행 중"),
            ("comp_ui_done", "UI 보조 시험 완료", "UI 완료"),
            ("comp_nav_legacy", "보조 시험 실행 중 (이동)", "이동 진행 중"),
            ("comp_nav_skip", "이동 보조 시험 건너뜀", "이동 건너뜀"),
            ("comp_quest_err", "퀘스트 보조 시험 오류", "퀘스트 오류"),
        ):
            self.assertTrue(reached[key].wait(3), key)
            self.app.processEvents()
            self.assertTrue(p._vision_progress_box.isVisible(), key)
            self.assertEqual((p.vision_progress.minimum(), p.vision_progress.maximum()), (0, 0), key)
            self.assertEqual(p.vision_progress_detail.text(), expected_detail, key)
            self.assertEqual(p._vision_progress_percent.text(), expected_badge, key)
            st = p.learning_status()
            self.assertTrue(st["running"], key)
            self.assertIsNone(st["progress"]["percent"], key)
            self.assertTrue(st["progress"]["indeterminate"], key)
            self.assertEqual(st["progress"]["detail"], expected_detail, key)
            self._assert_no_middle_dots()
            gates[key].set()

        self._finish()
        self.assertTrue(p._vision_progress_box.isVisible())
        self.assertEqual((p.vision_progress.minimum(), p.vision_progress.maximum()), (0, 100))
        self.assertEqual(p.vision_progress.value(), 100)
        self.assertEqual(p._vision_progress_percent.text(), "완료")
        self.assertIn("화면 학습 완료", p.vision_progress_detail.text())
        st = p.learning_status()
        self.assertFalse(st["running"])
        self.assertEqual(st["stage"], "idle")
        self.assertEqual(st["progress"]["percent"], 100)
        self.assertFalse(st["progress"]["indeterminate"])
        self._assert_no_middle_dots()

    def test_api_plain_fraction_and_generic_frame_counts_and_api_fallback_continue(self):
        p = self.page
        gate_api = self._gate()
        reached_api = threading.Event()
        gate_fallback = self._gate()
        reached_fallback = threading.Event()
        gate_frames = self._gate()
        reached_frames = threading.Event()

        def failing_grade(root, cancel, emit):
            emit("API 채점 7/100")
            reached_api.set()
            gate_api.wait(3)
            raise RuntimeError("api down")

        def local_train(root, cancel, emit, **kwargs):
            reached_fallback.set()
            gate_fallback.wait(3)
            emit("프레임 확인 4/10프레임")
            reached_frames.set()
            gate_frames.wait(3)
            return "학습 완료"

        self.teacher.grade.side_effect = failing_grade
        self.bridge.train_vision.side_effect = local_train
        self.run_comp.side_effect = RuntimeError("companion boom")
        p.vision_train.click()

        self.assertTrue(reached_api.wait(3))
        self.app.processEvents()
        self.assertEqual((p.vision_progress.minimum(), p.vision_progress.maximum()), (0, 0))
        self.assertIn("7/100", p._vision_progress_percent.text())
        self.assertNotIn("%", p._vision_progress_percent.text())
        self.assertIn("상한", p.vision_progress_detail.text())
        gate_api.set()

        self.assertTrue(reached_fallback.wait(3))
        self.app.processEvents()
        self.assertTrue(p._vision_progress_box.isVisible())
        self.assertEqual((p.vision_progress.minimum(), p.vision_progress.maximum()), (0, 0))
        self.assertEqual(p._vision_progress_percent.text(), "로컬 전환")
        gate_fallback.set()

        self.assertTrue(reached_frames.wait(3))
        self.app.processEvents()
        self.assertEqual((p.vision_progress.minimum(), p.vision_progress.maximum()), (0, 10))
        self.assertEqual(p.vision_progress.value(), 4)
        self.assertEqual(p._vision_progress_percent.text(), "4/10프레임")
        self.assertNotIn("%", p._vision_progress_percent.text())
        st_frames = p.learning_status()
        self.assertIsNone(st_frames["progress"]["percent"])
        self.assertFalse(st_frames["progress"]["indeterminate"])
        self.assertEqual(st_frames["progress"]["detail"], "프레임 확인 4/10프레임")
        gate_frames.set()

        self._finish()
        self.bridge.train_vision.assert_called_once()
        self.assertEqual(self.bridge.train_vision.call_args.kwargs, {})
        self.assertTrue(p._vision_progress_box.isVisible())
        self.assertEqual(p._vision_progress_percent.text(), "완료")
        self._assert_no_middle_dots()

    def test_final_outcomes_retained_validation_failure_and_manual_skipped(self):
        p = self.page
        cases = [
            ("검증 성능 하락으로 기존 모델과 지표를 유지했습니다.", "기존 유지"),
            ("검증 기준 미달로 기존 합격 모델을 유지했습니다.", "기존 유지"),
            ("화면 학습 완료 · 검증 기준 미달로 미리보기만 가능합니다.", "검증 미달"),
            ("새 학습 자료가 없어 기존 모델을 유지했습니다.", "건너뜀"),
        ]
        for result_text, expected_badge in cases:
            with self.subTest(result=result_text):
                self.bridge.train_vision.return_value = result_text
                p.vision_train.click()
                self._finish()
                self.assertTrue(p._vision_progress_box.isVisible())
                self.assertEqual((p.vision_progress.minimum(), p.vision_progress.maximum()), (0, 100))
                self.assertEqual(p.vision_progress.value(), 100)
                self.assertEqual(p._vision_progress_percent.text(), expected_badge)
                self.assertNotEqual(p._vision_progress_percent.text(), "완료")
                self._assert_no_middle_dots()
                st = p.learning_status()
                self.assertFalse(st["progress"]["indeterminate"])
                self.assertEqual(st["progress"]["label"], expected_badge)

        self.bridge.train_vision.return_value = "화면 학습 실패 · 모델 학습 (RuntimeError)"
        p.vision_train.click()
        self._finish()
        self.assertFalse(p._vision_progress_box.isVisible())
        self.assertIsNone(p.learning_status()["progress"]["percent"])

    def test_cancel_esc_error_restart_and_late_callbacks_leave_no_stale_progress(self):
        p = self.page
        captured_emit = []
        entered = threading.Event()
        release = self._gate()

        def slow_train(root, cancel, emit, **kwargs):
            captured_emit.append(emit)
            emit("학습 진행 55% 모델 학습 중")
            entered.set()
            cancel.wait(3)
            release.wait(3)
            return "학습 중지" if cancel.is_set() else "학습 완료"

        self.bridge.train_vision.side_effect = slow_train
        p.vision_train.click()
        self.assertTrue(entered.wait(3))
        self.app.processEvents()
        self.assertEqual(p.vision_progress.value(), 55)

        p.eventFilter(
            p,
            QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier),
        )
        self.assertFalse(p._cancel.is_set())
        self.assertTrue(p.is_training())

        p.vision_train.click()
        self.assertTrue(p._cancel.is_set())
        release.set()
        self._finish()
        self.assertFalse(p._vision_progress_box.isVisible())
        self.assertEqual(p.vision_progress.value(), 0)
        self.assertEqual(p.vision_progress_detail.text(), "")

        captured_emit[0]("학습 진행 91% 늦은 콜백")
        p._progress("학습 진행 92% 종료 후 직접 콜백")
        self.app.processEvents()
        self.assertFalse(p._vision_progress_box.isVisible())
        self.assertEqual(p.vision_progress_detail.text(), "")
        self.assertEqual(p.operation.text(), "")

        self.bridge.train_vision.side_effect = RuntimeError("worker crash")
        p.vision_train.click()
        self._finish()
        self.assertFalse(p._vision_progress_box.isVisible())
        st_err = p.learning_status()
        self.assertEqual(st_err["stage"], "error")
        self.assertIsNone(st_err["progress"]["percent"])
        self.assertFalse(st_err["progress"]["indeterminate"])

        restart_gate = self._gate()
        restart_entered = threading.Event()

        def second_train(root, cancel, emit, **kwargs):
            restart_entered.set()
            restart_gate.wait(3)
            return "화면 학습 완료 · 별도 세션 검증 통과"

        self.bridge.train_vision.side_effect = second_train
        p.vision_train.click()
        self.assertTrue(p._vision_progress_box.isVisible())
        self.assertEqual((p.vision_progress.minimum(), p.vision_progress.maximum()), (0, 0))
        self.assertNotIn("55", p.vision_progress_detail.text())
        self.assertNotIn("crash", p.vision_progress_detail.text())

        captured_emit[0]("학습 진행 88% 이전 실행 늦은 콜백")
        self.app.processEvents()
        self.assertEqual((p.vision_progress.minimum(), p.vision_progress.maximum()), (0, 0))
        self.assertNotIn("이전 실행", p.vision_progress_detail.text())

        self.assertTrue(restart_entered.wait(3))
        restart_gate.set()
        self._finish()
        self.assertTrue(p._vision_progress_box.isVisible())
        self.assertEqual(p._vision_progress_percent.text(), "완료")

        third_gate = self._gate()
        third_entered = threading.Event()

        def third_train(root, cancel, emit, **kwargs):
            third_entered.set()
            third_gate.wait(3)
            return "학습 완료"

        self.bridge.train_vision.side_effect = third_train
        p.vision_train.click()
        self.assertTrue(p._vision_progress_box.isVisible())
        self.assertEqual((p.vision_progress.minimum(), p.vision_progress.maximum()), (0, 0))
        self.assertNotEqual(p._vision_progress_percent.text(), "완료")
        self.assertTrue(third_entered.wait(3))
        third_gate.set()
        self._finish()

    def test_auto_idle_noop_and_auto_skip_keep_progress_invisible(self):
        p = self.page
        p._auto_tick()
        self.app.processEvents()
        self.assertIsNone(p._job)
        self.assertFalse(p._vision_progress_box.isVisible())

        pending = self.root / "vision_pending" / "b1"
        pending.mkdir(parents=True, exist_ok=True)
        (pending / "closed.flag").touch()
        p._auto_tick()
        self._finish()
        self.assertFalse(p._vision_progress_box.isVisible())
        self.assertIsNone(p.learning_status()["progress"]["percent"])
        self.assertFalse(p.learning_status()["progress"]["indeterminate"])

        self._make_manifest("sessions", "auto_s1")
        self.bridge.train_vision.return_value = (
            "새 학습 자료가 없어 보류 자료를 자동 재시도하지 않고 기존 모델을 유지했습니다."
        )
        p._auto_tick()
        self._finish()
        self.assertFalse(p._vision_progress_box.isVisible())

    def test_learning_status_sanitizes_secrets_and_paths_in_progress(self):
        p = self.page
        gate = self._gate()
        reached = threading.Event()

        def secret_grade(root, cancel, emit):
            emit(r"API 채점 실패 (Bearer sk-secret999 at C:\Users\Admin\key.txt), 로컬 학습 진행")
            reached.set()
            gate.wait(3)
            return {"failed": True, "error": "Bearer sk-secret999"}

        self.teacher.grade.side_effect = secret_grade
        p.vision_train.click()
        self.assertTrue(reached.wait(3))
        self.app.processEvents()
        st = p.learning_status()
        dumped = json.dumps(st, ensure_ascii=False).lower()
        for forbidden in ("sk-secret999", "bearer", "c:\\users", "key.txt"):
            self.assertNotIn(forbidden, dumped)
        gate.set()
        self._finish()


if __name__ == "__main__":
    unittest.main()
