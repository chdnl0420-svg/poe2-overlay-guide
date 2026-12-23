import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PySide6 import QtCore, QtWidgets

from play_runtime.learning_page import LearningPage


class RecordingStatusUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(
            ["recording-status-ui", "-platform", "offscreen"]
        )

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "training"
        self.state = dict(
            running=True,
            stage="recording",
            reason="",
            message="녹화 중",
            error="",
            session="seg-1",
            target=(101, 202, 303),
            frames=0,
            events=0,
            ui_frames=0,
            observation_frames=0,
            activity_frames=0,
            activity_ui_frames=0,
            recorded_seconds=0.0,
            active_seconds=0.0,
            recording_folders=("seg-1",),
        )
        self.recorder = Mock()
        self.recorder.status.side_effect = lambda: dict(self.state)
        self.recorder.pending.return_value = False
        self.recorder.cancel.side_effect = lambda: self.state.update(running=False, reason="stopped")
        self.recorder.stop.side_effect = lambda: self.state.update(running=False, reason="stopped")
        self.factory = Mock(return_value=self.recorder)

        modules = patch.dict(
            sys.modules,
            {
                "ai_direction_guide": SimpleNamespace(is_town_zone=lambda zone: False),
                "play_runtime.demo_recording": SimpleNamespace(DemoRecorder=self.factory),
                "play_runtime.vision_bridge": Mock(available=Mock(return_value=True)),
            },
        )
        modules.start()
        self.addCleanup(modules.stop)

        self.page = LearningPage(Mock(return_value=False), self.root)
        self.addCleanup(self.page.deleteLater)
        self.addCleanup(self.page.shutdown)

    def test_no_new_buttons_and_korean_tooltip_explains_60s_and_mouse_ui_counts(self):
        self.page.resize(800, 600)
        self.page.show()
        self.addCleanup(self.page.close)
        self.app.processEvents()

        visible_buttons = [
            b.text() for b in self.page.findChildren(QtWidgets.QPushButton) if b.isVisibleTo(self.page)
        ]
        self.assertEqual(visible_buttons, ["녹화", "녹화 중지", "AI 학습", "AI 플레이"])
        visible_checkboxes = [
            c for c in self.page.findChildren(QtWidgets.QCheckBox) if c.isVisibleTo(self.page)
        ]
        self.assertEqual(visible_checkboxes, [])

        counts_tip = self.page.counts.toolTip()
        pill_tip = self.page._rec_pill.toolTip()
        self.assertTrue(counts_tip)
        self.assertEqual(counts_tip, pill_tip)
        self.assertIn("60초", counts_tip)
        self.assertIn("마우스", counts_tip)
        self.assertIn("UI", counts_tip)

    def test_counts_displayed_separately_without_summing_and_active_seconds_never_added_to_field_history(self):
        self.page._badge = Mock()
        self.state.update(
            frames=100,
            events=12,
            ui_frames=20,
            activity_frames=150,
            activity_ui_frames=35,
            recorded_seconds=10.0,
            active_seconds=75.0,
        )
        with patch.object(self.page, "_refresh_history"):
            self.page._start(resume=True)
            self.page._display_history(0, ([], {"prev": 3600.0, "seg-1": 2.0}, 0))
            self.page._poll()

            text = self.page.counts.text()
            # Separate counts without summing overlapping frames/ui/activity
            self.assertIn("필드 프레임 100", text)
            self.assertIn("입력 12", text)
            self.assertIn("활동 150장", text)
            self.assertIn("활동 UI 35장", text)
            self.assertIn("별도 UI 20장", text)
            self.assertNotIn("250", text)  # frames + activity_frames
            self.assertNotIn("170", text)  # ui_frames + activity_frames
            self.assertNotIn("55", text)   # ui_frames + activity_ui_frames
            self.assertNotIn("120", text)  # frames + ui_frames

            # Field-only cumulative vs current active duration distinction
            self.assertIn("필드 누적 01:00:10", text)
            self.assertIn("이번 활성 00:01:15", text)
            self.assertNotIn("01:01:15", text)
            self.assertNotIn("01:01:25", text)

            # On stop: recorded_seconds (10s) folds into field history, active_seconds (75s) NEVER does
            self.state.update(running=False, reason="stopped")
            self.page._poll()
            stopped_text = self.page.counts.text()
            self.assertIn("필드 누적 01:00:10", stopped_text)
            self.assertIn("이번 활성 00:01:15", stopped_text)
            self.assertAlmostEqual(self.page._saved_seconds, 3610.0, places=3)

            # Stopped status remains readable even if recorder stop dict omits activity keys
            self.state.pop("activity_frames", None)
            self.state.pop("activity_ui_frames", None)
            self.state.pop("active_seconds", None)
            self.state.pop("recorded_seconds", None)
            stopped_status = self.page.recording_status()
            self.assertFalse(stopped_status["running"])
            self.assertEqual(stopped_status["stage"], "idle")
            self.assertEqual(stopped_status["activity_frames"], 150)
            self.assertEqual(stopped_status["activity_ui_frames"], 35)
            self.assertEqual(stopped_status["active_seconds"], 75.0)
            self.assertEqual(stopped_status["recorded_seconds"], 10.0)

            # New session resets per-run counters and active_seconds while keeping field history at 01:00:10
            self.state.update(
                running=True,
                stage="focus",
                reason="",
                session="seg-2",
                recording_folders=("seg-2",),
                frames=0,
                events=0,
                ui_frames=0,
                observation_frames=0,
                activity_frames=0,
                activity_ui_frames=0,
                recorded_seconds=0.0,
                active_seconds=0.0,
            )
            self.page._start(resume=True)
            reset_status = self.page.recording_status()
            self.assertTrue(reset_status["running"])
            self.assertEqual(reset_status["stage"], "starting")
            self.assertEqual(reset_status["activity_frames"], 0)
            self.assertEqual(reset_status["activity_ui_frames"], 0)
            self.assertEqual(reset_status["active_seconds"], 0.0)
            self.assertEqual(reset_status["recorded_seconds"], 0.0)
            self.assertIn("필드 누적 01:00:10", self.page.counts.text())
            self.assertIn("이번 활성 00:00:00", self.page.counts.text())

    def test_activity_ui_frames_progress_shows_ui_recording_on_pill_and_badge_and_live_mcp_stage(self):
        self.page._badge = Mock()
        now = {"t": 100.0}
        with patch("play_runtime.learning_page.time.monotonic", side_effect=lambda: now["t"]), \
                patch.object(self.page, "_refresh_history"):
            self.page._start(resume=True)
            # Initially 0 frames and 0 activity -> starting
            st0 = self.page.recording_status()
            self.assertTrue(st0["running"])
            self.assertEqual(st0["stage"], "starting")
            self.assertEqual(self.page._rec_pill.text(), "시작 중")

            # Town/non-UI activity arrives (frames & events still 0) -> live recording, empty reason
            now["t"] = 101.0
            self.state.update(activity_frames=4, active_seconds=1.0, stage="recording", reason="")
            self.page._poll()
            st1 = self.page.recording_status()
            self.assertEqual(st1["stage"], "recording")
            self.assertEqual(st1["reason"], "")
            self.assertEqual(st1["activity_frames"], 4)
            self.assertEqual(st1["activity_ui_frames"], 0)
            self.assertEqual(self.page._rec_pill.text(), "녹화 중")
            self.assertEqual(self.page._badge.present.call_args.args[1], "녹화 중")

            # Saved activity_ui_frames increases -> pill and badge show "UI 녹화 중" (cyan tone)
            now["t"] = 102.0
            self.state.update(activity_frames=7, activity_ui_frames=3, active_seconds=2.0)
            self.page._poll()
            st2 = self.page.recording_status()
            self.assertEqual(st2["stage"], "recording")
            self.assertEqual(st2["reason"], "")
            self.assertEqual(st2["activity_ui_frames"], 3)
            self.assertEqual(self.page._rec_pill.text(), "UI 녹화 중")
            self.assertIn("#112e42", self.page._rec_pill.styleSheet())
            self.assertEqual(self.page._badge.present.call_args.args[1], "UI 녹화 중")
            self.assertIn("활동 UI 3장", self.page._badge.present.call_args.args[2])

            # Continuous activity for > 60s never causes false stalled alert
            for step in range(1, 35):
                now["t"] = 102.0 + step * 1.5
                self.state["activity_frames"] += 1
                self.state["active_seconds"] += 1.5
                self.page._poll()
                self.assertEqual(self.page._rec_pill.text(), "녹화 중")
                self.assertNotIn("진행 멈춤", self.page.operation.text())
                self.assertNotIn("프레임 변화 없음", self.page.operation.text())

    def test_distinct_pause_reasons_vs_separate_2s_stale_stream_diagnostic(self):
        self.page._badge = Mock()
        now = {"t": 200.0}
        with patch("play_runtime.learning_page.time.monotonic", side_effect=lambda: now["t"]), \
                patch.object(self.page, "_refresh_history"):
            self.state.update(activity_frames=5, active_seconds=2.0)
            self.page._start(resume=True)
            self.assertEqual(self.page._rec_pill.text(), "녹화 중")

            # 1) Real stale stream: stage=recording with >2s no saved change -> "진행 멈춤", NOT idle
            now["t"] = 202.5
            self.page._poll()
            self.assertEqual(self.page._rec_pill.text(), "진행 멈춤")
            self.assertIn("프레임 변화 없음", self.page.operation.text())
            self.assertNotIn("유휴", self.page.operation.text())
            self.assertNotIn("idle", self.page.operation.text().lower())
            self.assertEqual(self.page._badge.present.call_args.args[1], "진행 멈춤")
            self.assertEqual(self.page._badge.present.call_args.args[3], "#ffbf47")

            # 2) stage=paused reason=idle alone means 60s inactivity pause
            now["t"] = 263.0
            self.state.update(stage="paused", reason="idle", message="")
            self.page._poll()
            self.assertEqual(self.page._rec_pill.text(), "일시 정지")
            self.assertIn("60초", self.page.operation.text())
            self.assertNotIn("프레임 변화 없음", self.page.operation.text())
            self.assertNotIn("idle", self.page.operation.text().lower())
            st_idle = self.page.recording_status()
            self.assertEqual(st_idle["stage"], "paused")
            self.assertEqual(st_idle["reason"], "idle")

            # 3) Immediate distinct protection waits preserve privacy and stay distinct from idle
            protection_cases = (
                ("focus_lost", "", "게임 창 복귀 대기"),
                ("unsafe_screen", "", "보호 화면"),
                ("menu_or_edit", "", "메뉴"),
                ("frame_timeout", "", "지연"),
            )
            for reason, msg, expected_snippet in protection_cases:
                with self.subTest(reason=reason):
                    now["t"] += 1.0
                    self.state.update(stage="paused", reason=reason, message=msg)
                    self.page._poll()
                    self.assertEqual(self.page._rec_pill.text(), "일시 정지")
                    op = self.page.operation.text()
                    self.assertIn(expected_snippet, op)
                    self.assertNotIn("60초", op)
                    self.assertNotIn("유휴", op)
                    self.assertNotIn(reason, op)
                    st = self.page.recording_status()
                    self.assertEqual(st["stage"], "paused")
                    self.assertEqual(st["reason"], reason)

    def test_recording_status_reads_stopped_disk_snapshot_and_validates_nonnegative(self):
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "recorder_status.json").write_text(
            json.dumps(
                {
                    "running": False,
                    "stage": "save",
                    "reason": "stopped",
                    "error": "",
                    "frames": 12,
                    "events": 4,
                    "ui_frames": 3,
                    "observation_frames": 1,
                    "activity_frames": 27,
                    "activity_ui_frames": 9,
                    "recorded_seconds": 5.25,
                    "active_seconds": 19.75,
                }
            ),
            encoding="utf-8",
        )
        fresh = LearningPage(Mock(return_value=False), self.root)
        self.addCleanup(fresh.deleteLater)
        self.addCleanup(fresh.shutdown)

        st = fresh.recording_status()
        self.assertFalse(st["running"])
        self.assertEqual(st["stage"], "idle")
        self.assertEqual(st["frames"], 12)
        self.assertEqual(st["activity_frames"], 27)
        self.assertEqual(st["activity_ui_frames"], 9)
        self.assertEqual(st["recorded_seconds"], 5.25)
        self.assertEqual(st["active_seconds"], 19.75)

        # Invalid/negative values in live state are clamped/validated to nonnegative
        self.state.update(
            running=True,
            stage="recording",
            frames=-10,
            events="bad",
            ui_frames=True,
            activity_frames=-3,
            activity_ui_frames=-1,
            recorded_seconds=-5.0,
            active_seconds=float("nan"),
        )
        with patch.object(fresh, "_refresh_history"):
            fresh._start(resume=True)
            live_st = fresh.recording_status()
            self.assertEqual(live_st["frames"], 0)
            self.assertEqual(live_st["events"], 0)
            self.assertEqual(live_st["ui_frames"], 0)
            self.assertEqual(live_st["activity_frames"], 0)
            self.assertEqual(live_st["activity_ui_frames"], 0)
            self.assertEqual(live_st["recorded_seconds"], 0.0)
            self.assertEqual(live_st["active_seconds"], 0.0)
            self.assertEqual(live_st["stage"], "starting")


if __name__ == "__main__":
    unittest.main()
