import ast
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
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


class LearningRecordingMcpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["mcp-lr", "-platform", "offscreen"])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.policy_dir = self.base / "vision-policy"
        self.policy_dir.mkdir(parents=True, exist_ok=True)
        (self.policy_dir / "candidate.pt").write_bytes(b"candidate-model")
        (self.policy_dir / "metrics.json").write_text('{"promoted": false}', encoding="utf-8")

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
            running=True,
            stage="recording",
            frames=128,
            events=19,
            ui_frames=4,
            observation_frames=2,
            activity_frames=152,
            activity_ui_frames=11,
            recorded_seconds=12.5,
            active_seconds=21.75,
            reason="",
            error="",
            session="demo-1",
        )
        self.recorder = Mock()
        self.recorder.status.side_effect = lambda: dict(self.rec_state)
        self.recorder.pending.side_effect = lambda: (self.root / "resume_recording.json").is_file()

        def fake_start(*, resume=False):
            self.rec_state.update(running=True, stage="recording", reason="", error="")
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
        win.version_cfg = {"version": "1.1.219", "github_repo": "test/repo", "installer_asset_name": "Setup.exe"}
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

    def test_review_is_local_only_and_an_unfinished_review_blocks_play_on_restart(self):
        args = dict(study="safe-1", review_sha256="a"*64, confirmed=True)
        folder = self.root.parent / "guide_studies" / "safe-1"
        folder.mkdir(parents=True)
        plan = folder / "offline-review.json"
        plan.write_bytes(b"{}")
        import hashlib
        args["review_sha256"] = hashlib.sha256(plan.read_bytes()).hexdigest()
        def inspect(directory, output, fingerprint, cancel, *, publish):
            self.assertEqual(directory, folder)
            self.assertFalse(output.is_relative_to(folder))
            report = dict(stage="needs_evidence", identity="b"*64, tested=14, passed=11,
                          archive_passed=9, archive_total=12, held_passed=2, held_total=2,
                          activated=False, remaining=3, next="collect_verified_examples")
            publish(report)
        with patch("play_runtime.offline_review.review", side_effect=inspect) as inspect_mock:
            error, text = self._call_mcp_ipc("review_guide_policy", args)
            self.assertFalse(error, text)
            self._finish_worker()
            inspect_mock.assert_called_once()
        report = self.page.learning_status()["offline_review"]
        self.assertEqual(report["passed"], 11)
        self.assertFalse(report["activated"])
        self.assertFalse(self.page.vision_play.isEnabled())
        self.assertIn("9/12", self.page._vision_lock_label.text())
        self.assertTrue(self.page.record_start.isEnabled())
        self.assertFalse(self.page.vision_practice_status()["practice_ready"])
        self.session.run.assert_not_called()
        reopened = LearningPage(self.block_play, self.root)
        try:
            self.assertFalse(reopened._vision_allowed("vision_play"))
            self.assertFalse(reopened.is_training())
        finally:
            reopened.shutdown()
            reopened.close()

    def test_review_rejects_invalid_requests_before_start_and_honors_busy_state(self):
        args = dict(study="safe-1", review_sha256="a"*64, confirmed=True)
        with patch.object(guide_control, "request") as ipc:
            for change in (dict(study="../a"), dict(study="C:/x"), dict(review_sha256="XX"),
                           dict(confirmed=1), dict(confirmed=False), dict(extra=True)):
                self.assertTrue(self._call_mcp_ipc("review_guide_policy", dict(args, **change))[0])
            ipc.assert_not_called()
        self.page._recording = True
        try:
            self.assertTrue(self._call_mcp_ipc("review_guide_policy", args)[0])
            self.assertIsNone(self.page._job)
        finally:
            self.page._recording = False

    def test_review_escape_preserves_manual_stop_and_recording(self):
        args = dict(study="safe-2", review_sha256="a"*64, confirmed=True)
        def inspect(directory, output, fingerprint, cancel, *, publish):
            cancel.wait(2)
        with patch("play_runtime.offline_review.verify_request"), patch("play_runtime.offline_review.review", side_effect=inspect):
            with patch.object(self.page, "_record_stopped_snapshot") as record:
                error, text = self._call_mcp_ipc("review_guide_policy", args)
                self.assertFalse(error, text)
                self.assertTrue(self.page.is_training())
                self.assertTrue(self._call_mcp_ipc("review_guide_policy", args)[0])
                self.page.eventFilter(self.page, QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))
                self._finish_worker()
                self.assertTrue(self.page._cancel.is_set())
                self.assertFalse(self.page.is_training())
                self.assertFalse(self.page._vision_allowed("vision_play"))
                self.assertEqual(self.page.learning_status()["offline_review"]["stage"], "stopped")
                self.assertTrue(self.page.record_start.isEnabled())
                self.session.run.assert_not_called()
                record.assert_not_called()

    def test_app_with_missing_or_unsubstantiated_pass_report_never_allows_practice(self):
        guarded = LearningPage(self.block_play, self.root, require_review=True)
        try:
            self.assertFalse(guarded._vision_allowed("vision_play"))
            self.assertFalse(guarded.vision_practice_status()["practice_ready"])
        finally:
            guarded.shutdown()
            guarded.close()
        import hashlib
        from play_runtime.offline_review import publish_status
        policy, reward = self.page._score_model_paths()
        for file in (policy, reward):
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(file.name.encode())
        digest = lambda f: hashlib.sha256(f.read_bytes()).hexdigest()
        marker = self.root / "offline_review.json"
        publish_status(marker, dict(stage="review_passed", verified_policy=digest(policy),
                                    verified_reward=digest(reward), tested=14, passed=14, remaining=0))
        self.assertFalse(self.page._vision_allowed("vision_play"))
        self.session.run.assert_not_called()
        reward.write_bytes(b"other")
        self.assertFalse(self.page._vision_allowed("vision_play"))
        reward.write_bytes(reward.name.encode())
        policy.write_bytes(b"other")
        self.assertFalse(self.page._vision_allowed("vision_play"))
        marker.write_bytes(b"{")
        self.assertFalse(self.page._vision_allowed("vision_play"))

    def test_tool_discovery_and_strict_input_validation(self):
        listed = self.server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        tools = {t["name"]: t for t in listed["result"]["tools"]}
        for name in (
            "get_learning_status",
            "stop_learning",
            "get_recording_status",
            "stop_recording",
        ):
            self.assertIn(name, tools)
            self.assertFalse(tools[name]["inputSchema"]["additionalProperties"])
            self.assertIn(name, guide_control.ACTIONS)
            self.assertIn(name, mcp_server.PLAY_TOOLS)

        for name in ("stop_learning", "stop_recording"):
            props = tools[name]["inputSchema"]["properties"]
            self.assertEqual(props["for_update"]["type"], "boolean")
            self.assertNotIn("required", tools[name]["inputSchema"])

        with patch.object(guide_control, "request") as ipc:
            bad_calls = [
                ("get_learning_status", {"extra": 1}),
                ("get_recording_status", {"for_update": True}),
                ("stop_learning", {"for_update": "true"}),
                ("stop_learning", {"for_update": 1}),
                ("stop_learning", {"for_update": None}),
                ("stop_learning", {"extra": True}),
                ("stop_recording", {"for_update": "false"}),
                ("stop_recording", {"for_update": 0}),
                ("stop_recording", {"unknown": "x"}),
            ]
            for tool_name, bad_args in bad_calls:
                resp = self.server.handle_request(
                    {
                        "jsonrpc": "2.0",
                        "id": 2,
                        "method": "tools/call",
                        "params": {"name": tool_name, "arguments": bad_args},
                    }
                )
                self.assertTrue(resp["result"]["isError"], (tool_name, bad_args))
            ipc.assert_not_called()

        self.assertIn("error", self.page.stop_learning_mcp({"for_update": 1}))
        self.assertIn("error", self.page.stop_recording_mcp({"extra": True}))

    def test_read_only_statuses_report_fields_without_secret_paths_and_are_idempotent(self):
        self.page._last_learning_error = self.page._sanitize_status_text(
            r"Bearer sk-secret123 failed at C:\Users\Admin\AppData\Local\Poe2Guide\secret.json"
        )
        is_err1, text1 = self._call_mcp_ipc("get_learning_status")
        is_err2, text2 = self._call_mcp_ipc("get_learning_status")
        self.assertFalse(is_err1, text1)
        self.assertFalse(is_err2, text2)
        self.assertEqual(text1, text2)
        ldata = json.loads(text1)
        for key in ("running", "stage", "progress", "error", "last_stop_result", "auto_paused_for_update"):
            self.assertIn(key, ldata)
        self.assertFalse(ldata["running"])
        for forbidden in ("sk-secret", "bearer", "c:\\users", "appdata", "secret.json"):
            self.assertNotIn(forbidden, text1.lower())

        self.page._start()
        self.rec_state["error"] = r"Failed reading C:\Users\Admin\Documents\secret\file.txt"
        is_err3, text3 = self._call_mcp_ipc("get_recording_status")
        is_err4, text4 = self._call_mcp_ipc("get_recording_status")
        self.assertFalse(is_err3, text3)
        self.assertFalse(is_err4, text4)
        rdata = json.loads(text3)
        for key in (
            "running",
            "stage",
            "frames",
            "events",
            "ui_frames",
            "observation_frames",
            "activity_frames",
            "activity_ui_frames",
            "recorded_seconds",
            "active_seconds",
            "resume_pending",
            "auto_paused_for_update",
            "reason",
            "error",
            "last_stop_result",
        ):
            self.assertIn(key, rdata)
        self.assertTrue(rdata["running"])
        self.assertEqual(rdata["stage"], "recording")
        self.assertEqual(rdata["frames"], 128)
        self.assertEqual(rdata["activity_frames"], 152)
        self.assertEqual(rdata["activity_ui_frames"], 11)
        self.assertEqual(rdata["recorded_seconds"], 12.5)
        self.assertEqual(rdata["active_seconds"], 21.75)
        self.assertTrue(rdata["resume_pending"])
        for forbidden in ("c:\\users", "documents", "secret\\file.txt"):
            self.assertNotIn(forbidden, text3.lower())
        self.rec_state["error"] = ""
        self.page._stop()
        self._finish_worker()
        is_err5, text5 = self._call_mcp_ipc("get_recording_status")
        self.assertFalse(is_err5, text5)
        stopped_rdata = json.loads(text5)
        self.assertFalse(stopped_rdata["running"])
        self.assertEqual(stopped_rdata["stage"], "idle")
        self.assertEqual(stopped_rdata["activity_frames"], 152)
        self.assertEqual(stopped_rdata["activity_ui_frames"], 11)
        self.assertEqual(stopped_rdata["active_seconds"], 21.75)

    def test_stop_learning_cancels_manual_and_auto_and_persists_suppression_across_launch(self):
        self.assertFalse(self.page.learning_status()["auto_enabled"])
        is_err, again_text = self._call_mcp_ipc("stop_learning")
        self.assertFalse(is_err, again_text)
        again = json.loads(again_text)
        self.assertTrue(again["already_stopped"])
        self.assertTrue(again["stopped"])
        self.assertEqual(again["result"], "already_stopped")

        relaunched = LearningPage(self.block_play, self.root)
        self.addCleanup(relaunched.deleteLater)
        self.addCleanup(relaunched.shutdown)
        relaunched._auto_tick()
        self.app.processEvents()
        self.assertIsNone(relaunched._job)
        self.bridge.train_vision.assert_not_called()

    def test_stop_learning_reports_truthful_pending_when_worker_exceeds_wait(self):
        entered = threading.Event()
        release = threading.Event()

        def stubborn_train():
            entered.set()
            release.wait(2)
            return "학습 중지"

        self.page._MCP_STOP_WAIT_SEC = 0.05
        self.page._launch("vision_train", stubborn_train)
        self.assertTrue(entered.wait(2))

        is_err, text = self._call_mcp_ipc("stop_learning")
        self.assertFalse(is_err, text)
        data = json.loads(text)
        self.assertTrue(data["pending"])
        self.assertFalse(data["stopped"])
        self.assertTrue(data["running"])
        self.assertEqual(data["stage"], "stopping")
        self.assertEqual(data["result"], "pending")

        release.set()
        self._finish_worker()
        is_err, status_text = self._call_mcp_ipc("get_learning_status")
        self.assertFalse(is_err)
        self.assertFalse(json.loads(status_text)["running"])

    def test_stop_recording_verifies_stopped_intent_removed_pending_and_error(self):
        is_err, idle_stop_text = self._call_mcp_ipc("stop_recording")
        self.assertFalse(is_err, idle_stop_text)
        idle_stop = json.loads(idle_stop_text)
        self.assertTrue(idle_stop["already_stopped"])
        self.assertTrue(idle_stop["stopped"])
        self.assertFalse(idle_stop["resume_pending"])
        self.assertEqual(idle_stop["result"], "already_stopped")

        self.page._start()
        self.assertTrue((self.root / "resume_recording.json").is_file())
        is_err, stop_text = self._call_mcp_ipc("stop_recording")
        self.assertFalse(is_err, stop_text)
        stop_data = json.loads(stop_text)
        self.assertTrue(stop_data["stopped"])
        self.assertFalse(stop_data["pending"])
        self.assertFalse(stop_data["running"])
        self.assertFalse(stop_data["resume_pending"])
        self.assertEqual(stop_data["error"], "")
        self.assertEqual(stop_data["result"], "stopped")
        self.assertFalse((self.root / "resume_recording.json").is_file())

        release = threading.Event()
        self.recorder.stop.side_effect = lambda: release.wait(2)
        self.page._MCP_STOP_WAIT_SEC = 0.05
        self.page._start()
        is_err, pend_text = self._call_mcp_ipc("stop_recording")
        self.assertFalse(is_err, pend_text)
        pend = json.loads(pend_text)
        self.assertTrue(pend["pending"])
        self.assertFalse(pend["stopped"])
        self.assertEqual(pend["result"], "pending")
        release.set()
        self._finish_worker()

        self.page._MCP_STOP_WAIT_SEC = 1.5
        self.recorder.stop.side_effect = RuntimeError("disk_save_failed")
        self.page._start()
        is_err, err_text = self._call_mcp_ipc("stop_recording")
        self.assertFalse(is_err, err_text)
        err = json.loads(err_text)
        self.assertFalse(err["stopped"])
        self.assertFalse(err["pending"])
        self.assertEqual(err["result"], "error")
        self.assertIn("disk_save_failed", err["error"])

        self.recorder.stop.side_effect = lambda: None
        self.recorder.cancel.side_effect = lambda: None
        self.rec_state.update(running=True, error="")
        self.page._start()
        is_err, still_text = self._call_mcp_ipc("stop_recording")
        self.assertFalse(is_err, still_text)
        still = json.loads(still_text)
        self.assertFalse(still["stopped"])
        self.assertEqual(still["result"], "error")
        self.assertEqual(still["error"], "recorder_still_running")
        self.rec_state["running"] = False
        self.page._poll()

        self.recorder.pending.side_effect = lambda: True
        self.page._start()
        self.recorder.cancel.side_effect = lambda: self.rec_state.update(running=False)
        is_err, rem_text = self._call_mcp_ipc("stop_recording")
        self.assertFalse(is_err, rem_text)
        rem = json.loads(rem_text)
        self.assertFalse(rem["stopped"])
        self.assertTrue(rem["resume_pending"])
        self.assertEqual(rem["result"], "error")
        self.assertEqual(rem["error"], "resume_intent_remaining")
        self.recorder.pending.side_effect = lambda: (self.root / "resume_recording.json").is_file()

    def test_for_update_pauses_auto_training_prevents_race_releases_and_never_installs_on_stop(self):
        sample = self.root / "sessions" / "s2" / "manifest.jsonl"
        sample.parent.mkdir(parents=True, exist_ok=True)
        sample.write_text('{"frame": 1}\n', encoding="utf-8")

        self.page._start()
        is_err, deferred_text = self._call_mcp_ipc("update_guide")
        self.assertFalse(is_err, deferred_text)
        self.assertEqual(json.loads(deferred_text)["state"], "deferred")

        is_err, text = self._call_mcp_ipc("stop_recording", {"for_update": True})
        self.assertFalse(is_err, text)
        data = json.loads(text)
        self.assertTrue(data["stopped"])
        self.assertTrue(data["auto_paused_for_update"])
        self.overlay_scope["threading"].Thread.assert_not_called()
        self.overlay_scope["updater"].launch_installer_and_exit.assert_not_called()
        self.assertFalse(self.overlay._mcp_update_requested)

        self.page._auto_tick()
        self.app.processEvents()
        self.assertIsNone(self.page._job)
        self.bridge.train_vision.assert_not_called()

        is_err, upd_text = self._call_mcp_ipc("update_guide")
        self.assertFalse(is_err, upd_text)
        self.assertEqual(json.loads(upd_text)["state"], "checking")
        self.assertTrue(self.page.is_auto_paused_for_update())

        self.page._auto_tick()
        self.app.processEvents()
        self.assertIsNone(self.page._job)
        self.bridge.train_vision.assert_not_called()

        self.overlay._on_update_check_ready(
            SimpleNamespace(has_update=False, current_version="1.1.220", download_url=""),
            False,
        )
        self.assertFalse(self.page.is_auto_paused_for_update())

        is_err, lstop_dl = self._call_mcp_ipc("stop_learning", {"for_update": True})
        self.assertFalse(is_err, lstop_dl)
        self.assertTrue(self.page.is_auto_paused_for_update())
        self.overlay._update_downloading = True
        self.overlay._on_update_download_finished("", "network_error")
        self.assertFalse(self.page.is_auto_paused_for_update())

        self.page._update_pause_ttl = 0.05
        is_err, lstop_text = self._call_mcp_ipc("stop_learning", {"for_update": True})
        self.assertFalse(is_err, lstop_text)
        self.assertTrue(json.loads(lstop_text)["auto_paused_for_update"])
        time.sleep(0.08)
        self.assertFalse(self.page.is_auto_paused_for_update())

    def test_does_not_touch_vision_practice_or_local_play_and_preserves_esc(self):
        entered = threading.Event()
        seen_reason = []

        def practice_run(root, cancel, emit, **kwargs):
            entered.set()
            cancel.wait(2)
            seen_reason.append(getattr(cancel, "_vision_cancel_reason", None))
            return "정지"

        self.session.run.side_effect = practice_run
        sha = self.page.vision_practice_status()["model_sha256"]
        res = self.page.start_vision_practice_mcp(
            {"confirmed": True, "model_sha256": sha, "request_id": "r1", "issued_at": time.time()}
        )
        self.assertNotIn("error", res)
        self.assertTrue(entered.wait(2))

        is_err1, t1 = self._call_mcp_ipc("stop_learning")
        is_err2, t2 = self._call_mcp_ipc("stop_recording")
        self.assertFalse(is_err1, t1)
        self.assertFalse(is_err2, t2)
        self.assertTrue(json.loads(t1)["already_stopped"])
        self.assertTrue(json.loads(t2)["already_stopped"])
        self.assertTrue(self.page.is_playing())
        self.assertFalse(self.page._cancel.is_set())
        self.overlay.play_chat.send.assert_not_called()
        self.overlay.play_chat.start_session.assert_not_called()

        self.page.eventFilter(
            self.page,
            QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier),
        )
        self._finish_worker()
        self.assertEqual(seen_reason, ["escape"])


if __name__ == "__main__":
    unittest.main()
