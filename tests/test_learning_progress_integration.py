import os
import re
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
_PERCENT_RE = re.compile(r"\b(\d{1,3})\s*%")


class _StageGate:
    """Lockstep barrier between the worker thread and the Qt main thread."""

    def __init__(self):
        self._waiting = Event()
        self._released = Event()
        self._aborted = Event()
        self.current_step = None
        self.current_message = None

    def pause(self, step: str, message: str | None, cancel: Event | None = None) -> bool:
        self.current_step = step
        self.current_message = message
        self._released.clear()
        self._waiting.set()
        deadline = time.monotonic() + _STEP_TIMEOUT
        while time.monotonic() < deadline:
            if self._released.is_set() or self._aborted.is_set():
                return True
            if cancel is not None and cancel.is_set():
                return False
            self._released.wait(0.01)
        return self._released.is_set()

    def wait_until_paused(self, app: QApplication, *, timeout: float = _STEP_TIMEOUT) -> str:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            app.processEvents()
            if self._waiting.is_set():
                step = self.current_step
                self._waiting.clear()
                return step
            time.sleep(0.01)
        raise AssertionError("Timed out waiting for worker stage barrier")

    def release(self) -> None:
        self._released.set()

    def abort(self) -> None:
        self._aborted.set()
        self._released.set()


class LearningProgressIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["learning-progress", "-platform", "offscreen"])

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

        self._create_fake_recording("rec_001")

        self.api = Mock()
        self.api.bridge.available.return_value = True
        self.api.bridge.model_ready.return_value = False
        self.api.bridge.practice_ready.return_value = False
        self.api.bridge.train_vision.return_value = "학습 완료"
        self.api.teacher.grade.return_value = {"graded": 0, "attempts": 0}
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
        self.addCleanup(self._pump_events)
        self.addCleanup(self.page.deleteLater)
        self.addCleanup(self.page.close)
        self.addCleanup(self.page.shutdown)
        self._pump_events()

    def _create_fake_recording(self, name: str) -> Path:
        session = self.root / "sessions" / name
        frames = session / "frames"
        frames.mkdir(parents=True, exist_ok=True)
        (frames / "frame_00000001.jpg").write_bytes(b"\xff\xd8\xff\xd9")
        (session / "manifest.jsonl").write_text(
            '{"t": 0.1, "frame": "frames/frame_00000001.jpg", "actions": ["move_up"]}\n',
            encoding="utf-8",
        )
        return session

    def _attach_progress_spy(self) -> tuple[list[str], list[tuple[str, bool, bool]]]:
        """Observe every progress message delivered through the Qt event loop."""
        received: list[str] = []
        visibility_trace: list[tuple[str, bool, bool]] = []

        def record(message: str) -> None:
            received.append(message)
            if self.page.is_training() and not self.page._cancel.is_set():
                visibility_trace.append((
                    message,
                    self.page._vision_progress_box.isVisibleTo(self.page),
                    self.page.vision_progress.isVisibleTo(self.page),
                ))

        self.page.progress.connect(record)
        run_signal = getattr(self.page, "_run_progress", None)
        if run_signal is not None:
            run_signal.connect(lambda _run_id, msg: record(msg))
        return received, visibility_trace

    def _pump_events(self, cycles: int = 3) -> None:
        for _ in range(cycles):
            self.app.processEvents()

    def _wait_until(self, predicate, *, timeout: float = _STEP_TIMEOUT, label: str = "condition"):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.app.processEvents()
            if predicate():
                return
            time.sleep(0.01)
        self.app.processEvents()
        self.assertTrue(predicate(), f"Timed out waiting for {label}")

    def _finish_job(self, *, timeout: float = _STEP_TIMEOUT):
        if self.page._worker is not None:
            deadline = time.monotonic() + timeout
            while self.page._worker is not None and self.page._worker.is_alive() and time.monotonic() < deadline:
                self.app.processEvents()
                self.page._worker.join(0.02)
            if self.page._worker is not None:
                self.assertFalse(self.page._worker.is_alive(), "Worker thread did not exit within timeout")
        self._wait_until(lambda: self.page._job is None, timeout=timeout, label="job completion")
        self._pump_events()

    def _visible_ui_text(self) -> str:
        parts = []
        for widget in (
            self.page.vision_progress_detail,
            self.page._vision_progress_percent,
            self.page.vision_status,
        ):
            if widget.isVisibleTo(self.page):
                text = widget.text().strip()
                if text:
                    parts.append(text)
        return " | ".join(parts)

    def _assert_progress_visible(self, phase: str) -> None:
        self.assertTrue(
            self.page._vision_progress_box.isVisibleTo(self.page),
            f"[{phase}] _vision_progress_box must be visible",
        )
        self.assertFalse(
            self.page._vision_progress_box.isHidden(),
            f"[{phase}] _vision_progress_box must not be hidden",
        )
        self.assertTrue(
            self.page.vision_progress.isVisibleTo(self.page),
            f"[{phase}] vision_progress must be visible",
        )
        self.assertFalse(
            self.page.vision_progress.isHidden(),
            f"[{phase}] vision_progress must not be hidden",
        )

    def _assert_indeterminate_or_wait_state(self, phase: str, *, forbidden_percents=()) -> None:
        self._assert_progress_visible(phase)
        bar = self.page.vision_progress
        is_indeterminate = bar.minimum() == 0 and bar.maximum() == 0
        pct_text = self.page._vision_progress_percent.text().strip()
        percent_match = _PERCENT_RE.search(pct_text)
        status = self.page.learning_status()
        mcp_percent = status["progress"]["percent"]

        self.assertTrue(status["running"], f"[{phase}] MCP status must report running=True")
        self.assertIsNone(
            mcp_percent,
            f"[{phase}] unknown-total phase must not report a measured MCP percent (got {mcp_percent!r})",
        )
        self.assertIsNone(
            percent_match,
            f"[{phase}] unknown-total phase must not display a fake percentage label (got {pct_text!r})",
        )
        if not is_indeterminate:
            self.assertTrue(
                bool(pct_text or self.page.vision_progress_detail.text().strip()),
                f"[{phase}] non-(0,0) wait state must display an explicit wait/stage text",
            )
            for forbidden in forbidden_percents:
                self.assertNotEqual(
                    bar.value(),
                    forbidden,
                    f"[{phase}] progress bar must not show bogus value {forbidden}",
                )
        for forbidden in forbidden_percents:
            self.assertNotIn(
                f"{forbidden}%",
                pct_text,
                f"[{phase}] progress percent label must not claim {forbidden}%",
            )

    def _assert_measured_progress(self, expected_percent: int, phase: str) -> None:
        self._assert_progress_visible(phase)
        bar = self.page.vision_progress
        self.assertEqual(
            (bar.minimum(), bar.maximum()),
            (0, 100),
            f"[{phase}] measured progress must use determinate (0, 100) range",
        )
        self.assertEqual(
            bar.value(),
            expected_percent,
            f"[{phase}] vision_progress.value() expected {expected_percent}, got {bar.value()}",
        )
        pct_text = self.page._vision_progress_percent.text().strip()
        self.assertIn(
            f"{expected_percent}%",
            pct_text,
            f"[{phase}] percent label expected {expected_percent}%, got {pct_text!r}",
        )
        status = self.page.learning_status()
        self.assertEqual(
            status["progress"]["percent"],
            expected_percent,
            f"[{phase}] MCP learning_status progress.percent expected {expected_percent}, got {status['progress']}",
        )

    def _assert_meaningful_stage_ui(self, phase: str, expected_tokens: tuple[str, ...]) -> None:
        ui_text = self._visible_ui_text()
        self.assertTrue(ui_text, f"[{phase}] expected visible user-facing stage text")
        self.assertTrue(
            any(token in ui_text for token in expected_tokens),
            f"[{phase}] visible UI {ui_text!r} did not reflect stage tokens {expected_tokens!r}",
        )

    def test_manual_learning_click_to_completion_stages_and_progress_contract(self):
        page = self.page
        self.assertFalse(page._vision_progress_box.isVisibleTo(page))

        gate = _StageGate()
        self.addCleanup(gate.abort)
        received_messages, visibility_trace = self._attach_progress_spy()
        stage_calls: list[str] = []

        orig_snapshot = page._snapshot

        def barrier_snapshot(*args, **kwargs):
            cancel = kwargs.get("cancel", page._cancel)
            if not gate.pause("before_first_progress", None, cancel):
                return None
            return orig_snapshot(*args, **kwargs)

        snap_patch = patch.object(page, "_snapshot", side_effect=barrier_snapshot)
        snap_patch.start()
        self.addCleanup(snap_patch.stop)

        def emit_and_pause(step: str, emit, message: str, cancel: Event) -> None:
            emit(message)
            gate.pause(step, message, cancel)

        def fake_grade(root, cancel, emit):
            stage_calls.append("teacher")
            emit_and_pause("exam_split", emit, "시험 분리 1/5세션", cancel)
            if cancel.is_set():
                return {"cancelled": True}
            emit_and_pause("api_grade_cap", emit, "API 채점 7/100 (상한)", cancel)
            if cancel.is_set():
                return {"cancelled": True}
            return {"graded": 7, "attempts": 7}

        def fake_train(root, cancel, emit, **kwargs):
            stage_calls.append("train")
            if cancel.is_set():
                return "학습 중지"
            emit_and_pause("train_35", emit, "학습 진행 35% 모델 학습 중", cancel)
            if cancel.is_set():
                return "학습 중지"
            emit_and_pause("train_100", emit, "학습 진행 100% 학습 완료", cancel)
            return "학습 중지" if cancel.is_set() else "학습 완료"

        def fake_companions(root, cancel, emit=None, *, log=None, **kwargs):
            stage_calls.append("companions")
            assert callable(emit), "run_companions must receive a progress emitter"
            companion_steps = (
                ("companion_ui_start", "UI 보조 시험 시작"),
                ("companion_ui_done", "UI 보조 시험 완료"),
                ("companion_nav_start", "이동 보조 시험 시작"),
                ("companion_nav_skip", "이동 보조 시험 건너뜀"),
                ("companion_quest_start", "퀘스트 보조 시험 시작"),
                ("companion_quest_error", "퀘스트 보조 시험 오류"),
            )
            for step_name, msg in companion_steps:
                if cancel.is_set():
                    return {"cancelled": True}
                emit_and_pause(step_name, emit, msg, cancel)
            return {
                "ui": {"status": "ran"},
                "navigation": {"status": "skipped"},
                "quest": {"status": "error", "error": "fake quest error"},
            }

        self.api.teacher.grade.side_effect = fake_grade
        self.api.bridge.train_vision.side_effect = fake_train
        self.api.companions.run_companions.side_effect = fake_companions

        page.vision_train.click()
        self._pump_events()

        # Immediately on click, before the worker emits any progress, the bar must already be visible.
        self._assert_indeterminate_or_wait_state("click_immediate", forbidden_percents=(7, 35, 100))

        observed_steps: list[str] = []
        ui_snapshots: dict[str, str] = {}
        total_expected_steps = 11

        for _ in range(total_expected_steps):
            step = gate.wait_until_paused(self.app)
            observed_steps.append(step)
            msg = gate.current_message
            if msg is not None:
                self._wait_until(
                    lambda expected=msg: bool(received_messages) and received_messages[-1] == expected,
                    label=f"progress delivery for {step} ({msg})",
                )
            self._pump_events()
            ui_snapshots[step] = self._visible_ui_text()

            if step == "before_first_progress":
                self.assertEqual(received_messages, [])
                self._assert_indeterminate_or_wait_state(step, forbidden_percents=(7, 35, 100))
                self._assert_meaningful_stage_ui(step, ("준비", "학습", "시작"))
            elif step == "exam_split":
                self._assert_progress_visible(step)
                bar = page.vision_progress
                status = page.learning_status()
                self.assertTrue(status["running"])
                self.assertIsNone(
                    status["progress"]["percent"],
                    f"[{step}] exam split must not report overall percent (got {status['progress']})",
                )
                is_indeterminate = bar.minimum() == 0 and bar.maximum() == 0
                is_session_fraction = (bar.minimum(), bar.maximum(), bar.value()) == (0, 5, 1)
                self.assertTrue(
                    is_indeterminate or is_session_fraction,
                    f"[{step}] expected indeterminate (0,0) or 1/5 fraction bar, got "
                    f"({bar.minimum()}, {bar.maximum()}, val={bar.value()})",
                )
                self._assert_meaningful_stage_ui(step, ("시험 분리", "1/5"))
                self.assertNotEqual(ui_snapshots[step], ui_snapshots["before_first_progress"])
            elif step == "api_grade_cap":
                # 7/100 (상한) is a cap counter, NOT 7% completion.
                self._assert_indeterminate_or_wait_state(step, forbidden_percents=(7, 35, 100))
                self._assert_meaningful_stage_ui(step, ("API 채점", "7/100"))
                self.assertNotEqual(ui_snapshots[step], ui_snapshots["exam_split"])
            elif step == "train_35":
                self._assert_measured_progress(35, step)
                self._assert_meaningful_stage_ui(step, ("35%", "모델 학습", "학습"))
                self.assertNotEqual(ui_snapshots[step], ui_snapshots["api_grade_cap"])
            elif step == "train_100":
                self._assert_progress_visible(step)
                self._assert_meaningful_stage_ui(step, ("100%", "완료"))
                self.assertNotEqual(ui_snapshots[step], ui_snapshots["train_35"])
                bar = page.vision_progress
                if not (bar.minimum() == 0 and bar.maximum() == 0):
                    self.assertEqual((bar.minimum(), bar.maximum(), bar.value()), (0, 100, 100))
            elif step == "companion_ui_start":
                self._assert_indeterminate_or_wait_state(step, forbidden_percents=(7, 35, 100))
                self._assert_meaningful_stage_ui(step, ("UI", "보조 시험"))
            elif step == "companion_ui_done":
                self._assert_indeterminate_or_wait_state(step, forbidden_percents=(7, 35, 100))
                self._assert_meaningful_stage_ui(step, ("UI", "완료"))
                self.assertNotEqual(ui_snapshots[step], ui_snapshots["companion_ui_start"])
            elif step == "companion_nav_start":
                self._assert_indeterminate_or_wait_state(step, forbidden_percents=(7, 35, 100))
                self._assert_meaningful_stage_ui(step, ("이동", "보조 시험"))
            elif step == "companion_nav_skip":
                self._assert_indeterminate_or_wait_state(step, forbidden_percents=(7, 35, 100))
                self._assert_meaningful_stage_ui(step, ("이동", "건너뜀", "생략", "유지"))
                self.assertNotEqual(ui_snapshots[step], ui_snapshots["companion_nav_start"])
            elif step == "companion_quest_start":
                self._assert_indeterminate_or_wait_state(step, forbidden_percents=(7, 35, 100))
                self._assert_meaningful_stage_ui(step, ("퀘스트", "보조 시험"))
            elif step == "companion_quest_error":
                self._assert_indeterminate_or_wait_state(step, forbidden_percents=(7, 35, 100))
                self._assert_meaningful_stage_ui(step, ("퀘스트", "오류", "실패"))
                self.assertNotEqual(ui_snapshots[step], ui_snapshots["companion_quest_start"])
            else:
                self.fail(f"Unexpected stage step: {step}")

            gate.release()

        self._finish_job()

        # Progress widgets stayed continuously visible through every intermediate progress signal.
        self.assertTrue(visibility_trace, "Expected intermediate progress signals during run")
        for msg, box_visible, bar_visible in visibility_trace:
            self.assertTrue(box_visible, f"_vision_progress_box flickered hidden on {msg!r}")
            self.assertTrue(bar_visible, f"vision_progress flickered hidden on {msg!r}")

        # Genuine stage order: teacher -> neural training -> companion exams.
        self.assertEqual(stage_calls, ["teacher", "train", "companions"])
        self.assertEqual(
            observed_steps,
            [
                "before_first_progress",
                "exam_split",
                "api_grade_cap",
                "train_35",
                "train_100",
                "companion_ui_start",
                "companion_ui_done",
                "companion_nav_start",
                "companion_nav_skip",
                "companion_quest_start",
                "companion_quest_error",
            ],
        )

        # Final completed UI & MCP contract.
        self.assertFalse(page.is_training())
        self.assertEqual(page.vision_train.text(), "AI 학습")
        self._assert_progress_visible("completed")
        self.assertEqual((page.vision_progress.minimum(), page.vision_progress.maximum()), (0, 100))
        self.assertEqual(page.vision_progress.value(), 100)
        final_status = page.learning_status()
        self.assertFalse(final_status["running"])
        self.assertEqual(final_status["progress"]["percent"], 100)
        self._assert_meaningful_stage_ui("completed", ("완료", "학습 완료"))

    def test_cancel_and_second_run_clear_stale_progress(self):
        page = self.page
        gate = _StageGate()
        self.addCleanup(gate.abort)
        received_messages, _ = self._attach_progress_spy()

        run_index = {"value": 0}
        stale_emitters: list = []
        orig_snapshot = page._snapshot

        def barrier_snapshot(*args, **kwargs):
            run_index["value"] += 1
            idx = run_index["value"]
            cancel = kwargs.get("cancel", page._cancel)
            if not gate.pause(f"run{idx}_before_first", None, cancel):
                return None
            return orig_snapshot(*args, **kwargs)

        snap_patch = patch.object(page, "_snapshot", side_effect=barrier_snapshot)
        snap_patch.start()
        self.addCleanup(snap_patch.stop)

        def fake_grade(root, cancel, emit):
            idx = run_index["value"]
            emit("API 채점 7/100 (상한)")
            if not gate.pause(f"run{idx}_api_cap", "API 채점 7/100 (상한)", cancel):
                return {"cancelled": True}
            return {"graded": 7, "attempts": 7}

        def fake_train(root, cancel, emit, **kwargs):
            idx = run_index["value"]
            if idx == 1:
                stale_emitters.append(emit)
                emit("학습 진행 35% 모델 학습 중")
                gate.pause("run1_train_35", "학습 진행 35% 모델 학습 중", cancel)
                return "학습 중지" if cancel.is_set() else "학습 완료"
            if idx == 2:
                emit("학습 진행 35% 모델 학습 중")
                gate.pause("run2_train_35", "학습 진행 35% 모델 학습 중", cancel)
                emit("학습 진행 100% 학습 완료")
                gate.pause("run2_train_100", "학습 진행 100% 학습 완료", cancel)
                return "학습 완료"
            return "학습 완료"

        self.api.teacher.grade.side_effect = fake_grade
        self.api.bridge.train_vision.side_effect = fake_train
        self.api.companions.run_companions.return_value = {}

        # Run 1: advance to 35%, then cancel via real toggle button click.
        page.vision_train.click()
        self.assertEqual(gate.wait_until_paused(self.app), "run1_before_first")
        self.assertEqual(received_messages, [])
        self._assert_indeterminate_or_wait_state("run1_before_first", forbidden_percents=(7, 35, 100))
        gate.release()

        self.assertEqual(gate.wait_until_paused(self.app), "run1_api_cap")
        self._wait_until(lambda: "API 채점 7/100 (상한)" in received_messages, label="run1 api_cap")
        self._assert_indeterminate_or_wait_state("run1_api_cap", forbidden_percents=(7, 35, 100))
        gate.release()

        self.assertEqual(gate.wait_until_paused(self.app), "run1_train_35")
        self._wait_until(lambda: "학습 진행 35% 모델 학습 중" in received_messages, label="run1 train_35")
        self._assert_measured_progress(35, "run1_train_35")

        page.vision_train.click()
        self.assertTrue(page._cancel.is_set())
        gate.release()
        self._finish_job()

        self.assertFalse(page._vision_progress_box.isVisibleTo(page))
        self.assertIsNone(page.learning_status()["progress"]["percent"])
        self.assertNotEqual(page.vision_progress.value(), 35)

        # Late progress signal from cancelled run 1 must not pollute idle UI or run 2.
        stale_emitters[0]("학습 진행 88% 이전 실행 잔여")
        self._pump_events()
        self.assertFalse(page._vision_progress_box.isVisibleTo(page))
        self.assertIsNone(page.learning_status()["progress"]["percent"])

        # Run 2 (after cancel): must show fresh indeterminate wait state from click with no stale 35%/88%.
        received_messages.clear()
        page.vision_train.click()
        self.assertEqual(gate.wait_until_paused(self.app), "run2_before_first")
        self.assertEqual(received_messages, [])
        self._assert_indeterminate_or_wait_state("run2_before_first", forbidden_percents=(7, 35, 88, 100))
        self.assertNotIn("35%", self._visible_ui_text())
        self.assertNotIn("모델 학습 중", self._visible_ui_text())

        stale_emitters[0]("학습 진행 88% 이전 실행 잔여")
        self._pump_events()
        self._assert_indeterminate_or_wait_state("run2_ignores_stale_emit", forbidden_percents=(35, 88, 100))
        gate.release()

        self.assertEqual(gate.wait_until_paused(self.app), "run2_api_cap")
        self._wait_until(lambda: "API 채점 7/100 (상한)" in received_messages, label="run2 api_cap")
        self._assert_indeterminate_or_wait_state("run2_api_cap", forbidden_percents=(7, 35, 100))
        gate.release()

        self.assertEqual(gate.wait_until_paused(self.app), "run2_train_35")
        self._wait_until(lambda: "학습 진행 35% 모델 학습 중" in received_messages, label="run2 train_35")
        self._assert_measured_progress(35, "run2_train_35")
        gate.release()

        self.assertEqual(gate.wait_until_paused(self.app), "run2_train_100")
        self._wait_until(lambda: "학습 진행 100% 학습 완료" in received_messages, label="run2 train_100")
        gate.release()
        self._finish_job()

        self.assertEqual(page.vision_progress.value(), 100)
        self.assertEqual(page.learning_status()["progress"]["percent"], 100)

        # Run 3 (after 100% completion): must NOT leak stale 100% before first progress or during prep.
        received_messages.clear()
        page.vision_train.click()
        self.assertEqual(gate.wait_until_paused(self.app), "run3_before_first")
        self.assertEqual(received_messages, [])
        self._assert_indeterminate_or_wait_state("run3_before_first", forbidden_percents=(7, 35, 100))
        self.assertNotIn("100%", self._visible_ui_text())
        self.assertNotIn("학습 완료", self._visible_ui_text())
        gate.release()

        self.assertEqual(gate.wait_until_paused(self.app), "run3_api_cap")
        self._wait_until(lambda: "API 채점 7/100 (상한)" in received_messages, label="run3 api_cap")
        self._assert_indeterminate_or_wait_state("run3_api_cap", forbidden_percents=(7, 35, 100))
        self.assertNotIn("100%", self._visible_ui_text())
        gate.release()
        self._finish_job()

        self.assertEqual(page.vision_train.text(), "AI 학습")
        self.assertFalse(page.learning_status()["running"])


if __name__ == "__main__":
    unittest.main()
