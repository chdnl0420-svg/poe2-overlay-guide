import ast
import hashlib
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PySide6.QtWidgets import QApplication

import mcp_server
from play_runtime import guide_control
from play_runtime.learning_page import LearningPage


def _load_overlay_methods():
    source = Path(__file__).resolve().parents[1] / "overlay_ui.py"
    tree = ast.parse(source.read_text(encoding="utf-8-sig"))
    window = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Poe2OverlayWindow"
    )
    wanted = {
        "_handle_play_command",
        "_focus_self_for_vision_practice",
        "_focus_self_for_recording",
        "_defer_update_for_learning",
        "_release_learning_update_pause",
        "_start_update_check",
        "_on_update_check_ready",
        "_start_update_download",
        "_on_update_download_finished",
    }
    methods = [
        node
        for node in window.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    scope = {
        "re": __import__("re"),
        "threading": Mock(),
        "updater": Mock(),
        "Path": Path,
        "Any": object,
        "tempfile": tempfile,
        "QtWidgets": SimpleNamespace(
            QSystemTrayIcon=SimpleNamespace(MessageIcon=SimpleNamespace(Information=1))
        ),
    }
    exec(compile(ast.Module(methods, []), str(source), "exec"), scope)
    return scope


class StartRecordingMcpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["mcp-start-rec", "-platform", "offscreen"])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.policy_dir = self.base / "vision-policy"
        self.policy_dir.mkdir(parents=True, exist_ok=True)
        (self.policy_dir / "candidate.pt").write_bytes(b"candidate-model")
        (self.policy_dir / "metrics.json").write_text('{"promoted": false}', encoding="utf-8")
        self.candidate_sha = hashlib.sha256(b"candidate-model").hexdigest()

        self.bridge = Mock()
        self.bridge.available.return_value = True
        self.bridge.model_ready.return_value = False
        self.bridge.practice_ready.return_value = True
        self.bridge.train_vision.return_value = "학습 완료"

        self.session = Mock()
        self.session.run.return_value = "종료"

        self.teacher = Mock()
        self.teacher.grade.return_value = {"graded": 1, "attempts": 1}

        self.rec_state = dict(
            running=False,
            stage="idle",
            frames=0,
            events=0,
            ui_frames=0,
            observation_frames=0,
            recorded_seconds=0.0,
            reason="",
            error="",
            session=None,
        )
        self.start_calls = []
        self.recorder = Mock()
        self.recorder.status.side_effect = lambda: dict(self.rec_state)
        self.recorder.pending.side_effect = lambda: (self.root / "resume_recording.json").is_file()

        def fake_start(*, resume=False):
            self.start_calls.append({"resume": resume})
            self.rec_state.update(
                running=True,
                stage="waiting" if resume else "focus",
                frames=0,
                events=0,
                ui_frames=0,
                observation_frames=0,
                recorded_seconds=0.0,
                reason="",
                error="",
                session="demo-1",
            )
            self.root.mkdir(parents=True, exist_ok=True)
            (self.root / "resume_recording.json").write_text('{"flags": []}', encoding="utf-8")

        def fake_cancel():
            (self.root / "resume_recording.json").unlink(missing_ok=True)
            self.rec_state.update(running=False, stage="save", reason="stopped")

        def fake_stop():
            fake_cancel()

        self.recorder.start.side_effect = fake_start
        self.recorder.cancel.side_effect = fake_cancel
        self.recorder.stop.side_effect = fake_stop
        self.recorder_factory = Mock(return_value=self.recorder)

        modules = patch.dict(
            sys.modules,
            {
                "ai_direction_guide": SimpleNamespace(is_town_zone=lambda zone: False),
                "play_runtime.demo_recording": SimpleNamespace(DemoRecorder=self.recorder_factory),
                "play_runtime.vision_bridge": self.bridge,
                "play_runtime.vision_session": self.session,
                "play_runtime.vision_teacher": self.teacher,
            },
        )
        modules.start()
        self.addCleanup(modules.stop)

        self.root = self.base / "training"
        self.block_play = Mock(return_value=False)
        self.page = LearningPage(self.block_play, self.root)
        self.addCleanup(self.page.deleteLater)
        self.addCleanup(self.page.shutdown)

        self.overlay_scope = _load_overlay_methods()
        self.overlay = self._build_fake_overlay()
        self.server = mcp_server.Poe2GuideMCPServer(base_dir=self.base)

    def _build_fake_overlay(self):
        cls = type("FakeOverlay", (), self.overlay_scope)
        win = cls()
        win._quitting = False
        win.learning_page = self.page
        win.play_chat = Mock()
        win.play_chat.session = None
        win.play_chat.recording_active = self.page.is_recording
        win.version_cfg = {"version": "1.1.226", "github_repo": "test/repo", "installer_asset_name": "Setup.exe"}
        win._mcp_update_requested = False
        win._update_downloading = False
        win._update_auto_silent = False
        win.auto_update_enabled = False
        win._latest_update_info = None
        for attr in (
            "btn_check_update",
            "btn_install_update",
            "lbl_upd_status",
            "lbl_dash_update_pill",
            "pb_update",
            "_save_window_geometry",
            "quit_app",
            "showNormal",
            "raise_",
            "activateWindow",
        ):
            setattr(win, attr, Mock())
        win.btn_check_update.isEnabled.return_value = True
        return win

    def _finish_worker(self):
        if self.page._worker:
            self.page._worker.join(2)
        self.app.processEvents()

    def _call_mcp_ipc(self, tool_name, arguments=None):
        result_box = {}
        done = threading.Event()

        def client():
            try:
                result_box["resp"] = self.server.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "tools/call",
                        "params": {"name": tool_name, "arguments": arguments if arguments is not None else {}},
                    }
                )
            finally:
                done.set()

        thread = threading.Thread(target=client, daemon=True)
        thread.start()
        deadline = time.monotonic() + 3.5
        while not done.is_set() and time.monotonic() < deadline:
            guide_control.dispatch(self.base, self.overlay._handle_play_command)
            self.app.processEvents()
            time.sleep(0.01)
        thread.join(2)
        self.assertTrue(done.is_set())
        resp = result_box["resp"]
        text = resp["result"]["content"][0]["text"]
        return resp["result"]["isError"], text

    def _reset_focus_mocks(self):
        self.overlay.showNormal.reset_mock()
        self.overlay.raise_.reset_mock()
        self.overlay.activateWindow.reset_mock()

    def _assert_not_focused(self):
        self.overlay.showNormal.assert_not_called()
        self.overlay.raise_.assert_not_called()
        self.overlay.activateWindow.assert_not_called()

    def test_tool_schema_strict_boolean_validation_and_server_nonce_generation(self):
        listed = self.server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        tools = {t["name"]: t for t in listed["result"]["tools"]}
        self.assertIn("start_recording", tools)
        self.assertIn("start_recording", mcp_server.PLAY_TOOLS)
        self.assertIn("start_recording", guide_control.ACTIONS)
        self.assertIn("start_recording", guide_control.ARGS_ACTIONS)

        schema = tools["start_recording"]["inputSchema"]
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(schema["required"], ["confirmed"])
        self.assertEqual(schema["properties"], {"confirmed": {"type": "boolean"}})

        with patch.object(guide_control, "request") as ipc:
            bad_args_list = [
                {},
                {"confirmed": False},
                {"confirmed": "true"},
                {"confirmed": 1},
                {"confirmed": None},
                {"confirmed": [True]},
                {"confirmed": True, "extra": 1},
                {"confirmed": True, "resume": True},
                {"confirmed": True, "request_id": "forged", "issued_at": time.time()},
            ]
            for bad_args in bad_args_list:
                resp = self.server.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {"name": "start_recording", "arguments": bad_args},
                    }
                )
                self.assertTrue(resp["result"]["isError"], bad_args)
            ipc.assert_not_called()

            ipc.return_value = {"running": True, "stage": "starting"}
            before = time.time()
            r1 = self.server.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {"name": "start_recording", "arguments": {"confirmed": True}},
                }
            )
            r2 = self.server.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {"name": "start_recording", "arguments": {"confirmed": True}},
                }
            )
            after = time.time()
            self.assertFalse(r1["result"]["isError"])
            self.assertFalse(r2["result"]["isError"])
            self.assertEqual(ipc.call_count, 2)
            p1 = ipc.call_args_list[0].kwargs["args"]
            p2 = ipc.call_args_list[1].kwargs["args"]
            self.assertEqual(set(p1), {"confirmed", "request_id", "issued_at"})
            self.assertIs(p1["confirmed"], True)
            self.assertIsInstance(p1["request_id"], str)
            self.assertTrue(len(p1["request_id"]) >= 16)
            self.assertNotEqual(p1["request_id"], p2["request_id"])
            self.assertGreaterEqual(p1["issued_at"], before - 0.1)
            self.assertLessEqual(p2["issued_at"], after + 0.1)

    def test_stale_expired_replay_and_malformed_requests_rejected_without_auto_start(self):
        # Fresh launch never auto-starts recording
        self.assertFalse(self.page.is_recording())
        self.assertFalse(self.page.resume_on_launch())
        self.assertEqual(self.start_calls, [])

        # Direct handler strict validation
        bad_payloads = [
            None,
            {},
            {"confirmed": True},
            {"confirmed": False, "request_id": "id1", "issued_at": time.time()},
            {"confirmed": 1, "request_id": "id2", "issued_at": time.time()},
            {"confirmed": "true", "request_id": "id3", "issued_at": time.time()},
            {"confirmed": True, "request_id": "", "issued_at": time.time()},
            {"confirmed": True, "request_id": "   ", "issued_at": time.time()},
            {"confirmed": True, "request_id": "x" * 129, "issued_at": time.time()},
            {"confirmed": True, "request_id": 123, "issued_at": time.time()},
            {"confirmed": True, "request_id": "id4", "issued_at": True},
            {"confirmed": True, "request_id": "id5", "issued_at": "now"},
            {"confirmed": True, "request_id": "id6", "issued_at": time.time() - 10.0},
            {"confirmed": True, "request_id": "id7", "issued_at": time.time() + 10.0},
            {"confirmed": True, "request_id": "id8", "issued_at": float("nan")},
            {"confirmed": True, "request_id": "id9", "issued_at": time.time(), "extra": True},
        ]
        for payload in bad_payloads:
            res = self.page.start_recording_mcp(
                payload,
                on_confirmed_start=self.overlay._focus_self_for_recording,
            )
            self.assertEqual(set(res), {"error"}, payload)
            self.assertTrue(res["error"], payload)
        self._assert_not_focused()
        self.assertEqual(self.start_calls, [])

        # Expired .request file on disk is discarded without invoking handler
        folder = self.base / "mcp_control"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "expired.request").write_text(
            json.dumps(
                {
                    "action": "start_recording",
                    "expires": time.time() - 5.0,
                    "args": {"confirmed": True, "request_id": "stale-file", "issued_at": time.time() - 5.0},
                }
            ),
            encoding="utf-8",
        )
        guide_control.dispatch(self.base, self.overlay._handle_play_command)
        self.assertFalse(list(folder.glob("*.request")))
        self.assertEqual(self.start_calls, [])
        self._assert_not_focused()

        # Consume-once: replay of same request_id is rejected even after stopping
        req = {"confirmed": True, "request_id": "once-only-1", "issued_at": time.time()}
        first = self.page.start_recording_mcp(
            req,
            on_confirmed_start=self.overlay._focus_self_for_recording,
        )
        self.assertEqual(first["error"], "")
        self.assertTrue(first["running"])
        self.assertEqual(first["stage"], "starting")
        self.overlay.showNormal.assert_called_once()

        self.page._stop()
        self._finish_worker()
        self._reset_focus_mocks()

        replay = self.page.start_recording_mcp(
            req,
            on_confirmed_start=self.overlay._focus_self_for_recording,
        )
        self.assertEqual(set(replay), {"error"})
        self.assertTrue(replay["error"])
        self._assert_not_focused()
        self.assertEqual(len(self.start_calls), 1)
        # Manual stop cleared resume intent so launch will not auto-resume
        self.assertFalse(self.page.resume_on_launch())
        self.assertEqual(len(self.start_calls), 1)

    def test_confirmed_start_calls_ui_start_focuses_and_distinguishes_starting_from_recording(self):
        with patch.object(self.page, "_start", wraps=self.page._start) as start_spy:
            is_err, text = self._call_mcp_ipc("start_recording", {"confirmed": True})
            self.assertFalse(is_err, text)
            start_spy.assert_called_once_with()

        self.assertEqual(self.start_calls, [{"resume": False}])
        self.overlay.showNormal.assert_called_once()
        self.overlay.raise_.assert_called_once()
        self.overlay.activateWindow.assert_called_once()
        self.overlay.play_chat.send.assert_not_called()
        self.overlay.play_chat.start_session.assert_not_called()
        self.bridge.train_vision.assert_not_called()
        self.teacher.grade.assert_not_called()
        self.session.run.assert_not_called()

        # Right after start (focus stage, 0 frames): starting, NOT recording
        started = json.loads(text)
        self.assertTrue(started["running"])
        self.assertEqual(started["stage"], "starting")
        self.assertEqual(started["frames"], 0)
        self.assertTrue(started["resume_pending"])

        # Existing 4 UI buttons preserved with accurate enabled state
        self.assertEqual(
            (
                self.page.record_start.text(),
                self.page.record_stop.text(),
                self.page.vision_train.text(),
                self.page.vision_play.text(),
            ),
            ("녹화", "녹화 중지", "AI 학습", "AI 플레이"),
        )
        self.assertFalse(self.page.record_start.isEnabled())
        self.assertTrue(self.page.record_stop.isEnabled())

        # Capture stage with 0 frames -> still starting
        self.rec_state.update(stage="capture", frames=0, ui_frames=0, observation_frames=0)
        is_err, st_text = self._call_mcp_ipc("get_recording_status")
        self.assertFalse(is_err, st_text)
        self.assertEqual(json.loads(st_text)["stage"], "starting")

        # Recording stage with 0 frames yet -> still starting
        self.rec_state.update(stage="recording", frames=0, ui_frames=0, observation_frames=0)
        is_err, st_text = self._call_mcp_ipc("get_recording_status")
        self.assertFalse(is_err, st_text)
        self.assertEqual(json.loads(st_text)["stage"], "starting")

        # Once frames arrive -> recording
        self.rec_state.update(stage="recording", frames=5, events=2, recorded_seconds=1.25)
        is_err, st_text = self._call_mcp_ipc("get_recording_status")
        self.assertFalse(is_err, st_text)
        st = json.loads(st_text)
        self.assertTrue(st["running"])
        self.assertEqual(st["stage"], "recording")
        self.assertEqual(st["frames"], 5)
        self.assertEqual(st["events"], 2)

        # UI-only / observation frames also count as recording
        self.rec_state.update(stage="recording", frames=0, ui_frames=2, observation_frames=0)
        is_err, st_text = self._call_mcp_ipc("get_recording_status")
        self.assertFalse(is_err, st_text)
        self.assertEqual(json.loads(st_text)["stage"], "recording")

        # Paused and waiting remain distinct
        self.rec_state.update(stage="paused", reason="focus_lost")
        is_err, st_text = self._call_mcp_ipc("get_recording_status")
        self.assertFalse(is_err, st_text)
        self.assertEqual(json.loads(st_text)["stage"], "paused")

        self.rec_state.update(stage="waiting", reason="")
        is_err, st_text = self._call_mcp_ipc("get_recording_status")
        self.assertFalse(is_err, st_text)
        self.assertEqual(json.loads(st_text)["stage"], "waiting")

        # Stop via MCP restores idle and buttons
        is_err, stop_text = self._call_mcp_ipc("stop_recording")
        self.assertFalse(is_err, stop_text)
        self.assertTrue(json.loads(stop_text)["stopped"])
        self.assertTrue(self.page.record_start.isEnabled())
        self.assertFalse(self.page.record_stop.isEnabled())

    def test_recorder_start_failure_returns_sanitized_error_and_status(self):
        self.recorder.start.side_effect = RuntimeError(
            r"POE2를 실행하세요 C:\Users\Admin\secret.txt"
        )
        is_err, text = self._call_mcp_ipc("start_recording", {"confirmed": True})
        self.assertTrue(is_err, text)
        self.assertNotIn(r"c:\users", text.lower())
        self.assertFalse(self.page.is_recording())

        is_err, st_text = self._call_mcp_ipc("get_recording_status")
        self.assertFalse(is_err, st_text)
        st = json.loads(st_text)
        self.assertFalse(st["running"])
        self.assertEqual(st["stage"], "error")
        self.assertTrue(st["error"])
        self.assertNotIn(r"c:\users", st["error"].lower())

    def test_respects_all_busy_states_and_never_interrupts_other_tasks(self):
        # 1) Already recording
        self.page._start()
        self._reset_focus_mocks()
        is_err, _ = self._call_mcp_ipc("start_recording", {"confirmed": True})
        self.assertTrue(is_err)
        self._assert_not_focused()
        self.assertEqual(len(self.start_calls), 1)
        self.assertTrue(self.page.is_recording())

        # 2) Manual stop in progress
        release_stop = threading.Event()
        self.recorder.stop.side_effect = lambda: release_stop.wait(2)
        self.page._stop()
        self.assertEqual(self.page._job, "stop")
        is_err, _ = self._call_mcp_ipc("start_recording", {"confirmed": True})
        self.assertTrue(is_err)
        self._assert_not_focused()
        self.assertEqual(self.page._job, "stop")
        release_stop.set()
        self._finish_worker()
        self.recorder.stop.side_effect = lambda: self.recorder.cancel()

        # 3) Active local play via block_play
        self.block_play.return_value = True
        is_err, _ = self._call_mcp_ipc("start_recording", {"confirmed": True})
        self.assertTrue(is_err)
        self._assert_not_focused()
        self.overlay.play_chat.send.assert_not_called()
        self.block_play.return_value = False

        # 4) Active local play via overlay play_chat.session
        live_session = Mock()
        live_session.is_alive.return_value = True
        self.overlay.play_chat.session = live_session
        is_err, _ = self._call_mcp_ipc("start_recording", {"confirmed": True})
        self.assertTrue(is_err)
        self._assert_not_focused()
        self.overlay.play_chat.send.assert_not_called()
        self.overlay.play_chat.session = None

        # 5) Active learning / paid API training (never cancelled or interrupted)
        train_entered = threading.Event()
        train_release = threading.Event()

        def slow_train(root, cancel, emit, **kwargs):
            train_entered.set()
            train_release.wait(2)
            return "학습 중지" if cancel.is_set() else "학습 완료"

        self.bridge.train_vision.side_effect = slow_train
        self.page.vision_train.click()
        self.assertTrue(train_entered.wait(2))
        is_err, _ = self._call_mcp_ipc("start_recording", {"confirmed": True})
        self.assertTrue(is_err)
        self._assert_not_focused()
        self.assertTrue(self.page.is_training())
        self.assertFalse(self.page._cancel.is_set())
        self.assertFalse(self.page._judge_cancel.is_set())
        train_release.set()
        self._finish_worker()

        # 6) Active vision AI play / practice play (never cancelled or interrupted)
        play_entered = threading.Event()
        play_release = threading.Event()

        def slow_play(root, cancel, emit, **kwargs):
            play_entered.set()
            play_release.wait(2)
            return "정지"

        self.session.run.side_effect = slow_play
        practice_res = self.page.start_vision_practice_mcp(
            {
                "confirmed": True,
                "model_sha256": self.candidate_sha,
                "request_id": "practice-busy-1",
                "issued_at": time.time(),
            }
        )
        self.assertNotIn("error", practice_res)
        self.assertTrue(play_entered.wait(2))
        is_err, _ = self._call_mcp_ipc("start_recording", {"confirmed": True})
        self.assertTrue(is_err)
        self._assert_not_focused()
        self.assertTrue(self.page.is_playing())
        self.assertFalse(self.page._cancel.is_set())
        play_release.set()
        self._finish_worker()

        # 7) Update active states: downloading, checking (MCP / button), and for_update pause
        self.overlay._update_downloading = True
        is_err, _ = self._call_mcp_ipc("start_recording", {"confirmed": True})
        self.assertTrue(is_err)
        self._assert_not_focused()
        self.overlay._update_downloading = False

        self.overlay._mcp_update_requested = True
        is_err, _ = self._call_mcp_ipc("start_recording", {"confirmed": True})
        self.assertTrue(is_err)
        self._assert_not_focused()
        self.overlay._mcp_update_requested = False

        self.overlay.btn_check_update.isEnabled.return_value = False
        is_err, _ = self._call_mcp_ipc("start_recording", {"confirmed": True})
        self.assertTrue(is_err)
        self._assert_not_focused()
        self.overlay.btn_check_update.isEnabled.return_value = True

        # stop_recording(for_update=True) blocks start_recording until update resolves
        is_err, stop_upd = self._call_mcp_ipc("stop_recording", {"for_update": True})
        self.assertFalse(is_err, stop_upd)
        self.assertTrue(self.page.is_auto_paused_for_update())

        is_err, _ = self._call_mcp_ipc("start_recording", {"confirmed": True})
        self.assertTrue(is_err)
        self._assert_not_focused()
        self.assertTrue(self.page.is_auto_paused_for_update())

        # Once update check finishes without update (pause released), fresh start succeeds
        self.overlay._on_update_check_ready(
            SimpleNamespace(has_update=False, current_version="1.1.226", download_url=""),
            False,
        )
        self.assertFalse(self.page.is_auto_paused_for_update())

        # 8) Closing / quitting rejected
        self.overlay._quitting = True
        is_err, _ = self._call_mcp_ipc("start_recording", {"confirmed": True})
        self.assertTrue(is_err)
        self._assert_not_focused()
        self.overlay._quitting = False

        # 9) Conflict appearing during focus callback aborts before _start()
        def flip_busy_during_focus():
            self.block_play.return_value = True

        self.overlay.showNormal.side_effect = flip_busy_during_focus
        before_calls = len(self.start_calls)
        is_err, _ = self._call_mcp_ipc("start_recording", {"confirmed": True})
        self.assertTrue(is_err)
        self.assertEqual(len(self.start_calls), before_calls)
        self.assertFalse(self.page.is_recording())
        self.overlay.showNormal.side_effect = None
        self.block_play.return_value = False

        # 10) Clean start succeeds now
        self._reset_focus_mocks()
        is_err, ok_text = self._call_mcp_ipc("start_recording", {"confirmed": True})
        self.assertFalse(is_err, ok_text)
        self.assertTrue(json.loads(ok_text)["running"])
        self.assertEqual(json.loads(ok_text)["stage"], "starting")
        self.overlay.showNormal.assert_called_once()
        self.page._stop()
        self._finish_worker()

    def test_no_auto_learning_triggered_and_resume_mechanism_preserved(self):
        sample = self.root / "sessions" / "s1" / "manifest.jsonl"
        sample.parent.mkdir(parents=True, exist_ok=True)
        sample.write_text('{"frame": 1}\n', encoding="utf-8")

        self.bridge.train_vision.reset_mock()
        self.teacher.grade.reset_mock()

        is_err, text = self._call_mcp_ipc("start_recording", {"confirmed": True})
        self.assertFalse(is_err, text)
        self.page._auto_tick()
        self.app.processEvents()
        self.assertIsNone(self.page._job)
        self.bridge.train_vision.assert_not_called()
        self.teacher.grade.assert_not_called()

        # Existing crash-resume mechanism still works when resume_recording.json remains
        self.page.shutdown()
        self.assertTrue((self.root / "resume_recording.json").is_file())
        relaunched = LearningPage(self.block_play, self.root)
        self.addCleanup(relaunched.deleteLater)
        self.addCleanup(relaunched.shutdown)
        self.assertTrue(relaunched.resume_on_launch())
        self.assertEqual(self.start_calls[-1], {"resume": True})
        self.assertEqual(relaunched.recording_status()["stage"], "waiting")
        relaunched._stop()
        if relaunched._worker:
            relaunched._worker.join(2)
        self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
