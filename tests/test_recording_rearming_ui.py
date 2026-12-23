import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PySide6 import QtCore, QtWidgets

from play_runtime.learning_page import LearningPage, _Progress

REARMING_LABEL = "게임 화면 전환 확인 중"


class RecordingRearmingUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(
            ["learning", "-platform", "offscreen"]
        )

    def setUp(self):
        self.busy = Mock(return_value=False)
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name) / "training"

        self.state = dict(
            running=True,
            stage="recording",
            frames=10,
            ui_frames=0,
            events=2,
            reason="",
            message="녹화 중",
            session="demo",
            target=(1, 2, 3),
        )
        self.recorder = Mock()
        self.recorder.status.return_value = self.state
        self.recorder.cancel.side_effect = lambda: self.state.update(running=False)
        self.factory = Mock(return_value=self.recorder)
        modules = patch.dict(
            sys.modules,
            {
                "ai_direction_guide": SimpleNamespace(is_town_zone=lambda zone_name: False),
                "play_runtime.demo_recording": SimpleNamespace(DemoRecorder=self.factory),
                "play_runtime.vision_bridge": Mock(available=Mock(return_value=True)),
            },
        )
        modules.start()
        self.addCleanup(modules.stop)
        self.page = LearningPage(self.busy, self.root)
        self.addCleanup(self.page.deleteLater)
        self.addCleanup(self.page.shutdown)

    def test_progress_rearming_uses_dedicated_korean_label_and_stays_non_live(self):
        progress = _Progress(10.0)
        state = dict(running=True, stage="recording", reason="", frames=5, ui_frames=0, events=1)
        self.assertEqual(progress.read(state, 11.0)[0], "녹화 중")
        self.assertTrue(progress.live)

        state.update(
            stage="paused",
            reason="rearming",
            ui_frames=1,
            activity_frames=2,
            activity_ui_frames=1,
        )
        title, detail = progress.read(state, 11.5)
        self.assertEqual(title, REARMING_LABEL)
        self.assertNotIn("프레임 변화 없음", detail)
        self.assertFalse(progress.live)

        title, detail = progress.read(state, 15.0)
        self.assertEqual(title, REARMING_LABEL)
        self.assertNotIn("프레임 변화 없음", detail)
        self.assertFalse(progress.live)

        state.update(stage="recording", reason="")
        self.assertNotEqual(progress.read(state, 15.5)[0], "녹화 중")
        self.assertFalse(progress.live)

        state["frames"] = 6
        self.assertEqual(progress.read(state, 16.0)[0], "녹화 중")
        self.assertTrue(progress.live)

        state.update(running=False, stage="paused", reason="rearming")
        self.assertEqual(progress.read(state, 16.5)[0], "녹화 종료")
        self.assertFalse(progress.live)

    def test_progress_keeps_pause_label_distinct_for_idle_focus_and_unsafe(self):
        for reason in ("", "idle", "focus_lost", "unsafe_screen"):
            with self.subTest(reason=reason):
                progress = _Progress(0.0)
                state = dict(
                    running=True,
                    stage="paused",
                    reason=reason,
                    frames=4,
                    ui_frames=0,
                    events=1,
                )
                title, _ = progress.read(state, 1.0)
                self.assertEqual(title, "일시 정지")
                self.assertNotEqual(title, REARMING_LABEL)
                self.assertFalse(progress.live)

    def test_poll_rearming_displays_korean_label_non_live_without_extra_timers_or_controls(self):
        timers_before = set(self.page.findChildren(QtCore.QTimer))
        buttons_before = set(self.page.findChildren(QtWidgets.QAbstractButton))
        self.page._badge = Mock()

        with patch.object(self.page, "_refresh_history"):
            self.page._start(resume=True)
            self.assertEqual(self.page._rec_pill.text(), "녹화 중")
            self.assertTrue(self.page._tracking.live)

            self.state.update(stage="paused", reason="rearming", message="")
            self.page._poll()

            self.assertTrue(self.page.is_recording())
            self.assertFalse(self.page._tracking.live)
            self.assertEqual(self.page._rec_pill.text(), REARMING_LABEL)
            self.assertIn("#352712", self.page._rec_pill.styleSheet())
            self.assertNotIn("#3a1925", self.page._rec_pill.styleSheet())
            self.assertFalse(self.page._live.isHidden())
            self.assertIn(REARMING_LABEL, self.page._live.text())
            self.assertIn(REARMING_LABEL, self.page.operation.text())
            self.assertNotIn("rearming", self.page.operation.text())
            badge_args = self.page._badge.present.call_args.args
            self.assertEqual(badge_args[1], REARMING_LABEL)
            self.assertEqual(badge_args[3], "#ffbf47")
            self.assertEqual(set(self.page.findChildren(QtCore.QTimer)), timers_before)
            self.assertEqual(set(self.page.findChildren(QtWidgets.QAbstractButton)), buttons_before)

            self.state.update(
                stage="paused",
                reason="rearming",
                message="녹화 대기 게임 화면 전환 확인 중",
            )
            self.page._poll()

            self.assertFalse(self.page._tracking.live)
            self.assertEqual(self.page._rec_pill.text(), REARMING_LABEL)
            self.assertIn(REARMING_LABEL, self.page._live.text())
            self.assertIn("녹화 대기 게임 화면 전환 확인 중", self.page.operation.text())
            self.assertNotIn("rearming", self.page.operation.text())
            self.assertEqual(self.page._badge.present.call_args.args[1], REARMING_LABEL)
            self.assertEqual(self.page._badge.present.call_args.args[3], "#ffbf47")

            self.state.update(stage="recording", reason="", message="녹화 중")
            self.page._poll()
            self.assertFalse(self.page._tracking.live)
            self.assertNotEqual(self.page._rec_pill.text(), "녹화 중")

            self.state.update(frames=11)
            self.page._poll()
            self.assertTrue(self.page._tracking.live)
            self.assertEqual(self.page._rec_pill.text(), "녹화 중")
            self.assertEqual(self.page._badge.present.call_args.args[3], "#ff6870")

    def test_poll_preserves_idle_focus_lost_and_unsafe_screen_pause_labels(self):
        self.page._badge = Mock()
        cases = (
            ("idle", "", "60초 무활동 대기"),
            ("idle", "녹화 대기 게임 화면 확인 중", "녹화 대기 게임 화면 확인 중"),
            ("focus_lost", "", "게임 창 복귀 대기"),
            ("focus_lost", "녹화 대기 원래 게임 창으로 돌아오세요.", "게임 창 복귀 대기"),
            ("unsafe_screen", "", "보호 화면 감지"),
            (
                "unsafe_screen",
                "녹화 대기 채팅과 메뉴를 닫고 로딩 완료를 기다리세요.",
                "채팅과 메뉴를 닫고",
            ),
        )
        with patch.object(self.page, "_refresh_history"):
            self.page._start(resume=True)
            for reason, message, expected_detail in cases:
                with self.subTest(reason=reason, has_message=bool(message)):
                    self.state.update(stage="paused", reason=reason, message=message)
                    self.page._poll()
                    self.assertFalse(self.page._tracking.live)
                    self.assertEqual(self.page._rec_pill.text(), "일시 정지")
                    self.assertIn(expected_detail, self.page.operation.text())
                    self.assertNotIn(REARMING_LABEL, self.page.operation.text())
                    self.assertEqual(self.page._badge.present.call_args.args[1], "일시 정지")
                    self.assertEqual(self.page._badge.present.call_args.args[3], "#ffbf47")


if __name__ == "__main__":
    unittest.main()
