import ast
import hashlib
import json
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent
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
    wanted = {"_handle_play_command", "_focus_self_for_vision_practice"}
    methods = [
        node
        for node in window.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    scope = {"re": __import__("re")}
    exec(compile(ast.Module(methods, []), str(source), "exec"), scope)
    return scope


class VisionPracticeMcpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication(["mcp-practice", "-platform", "offscreen"])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.policy_dir = self.base / "vision-policy"
        self.policy_dir.mkdir(parents=True, exist_ok=True)
        self.candidate = self.policy_dir / "candidate.pt"
        self.metrics = self.policy_dir / "metrics.json"
        self.candidate.write_bytes(b"practice-candidate-model-v1")
        self.metrics.write_text('{"promoted": false}', encoding="utf-8")
        self.candidate_sha = hashlib.sha256(b"practice-candidate-model-v1").hexdigest()

        self.bridge = Mock()
        self.bridge.available.return_value = True
        self.bridge.model_ready.return_value = False
        self.bridge.practice_ready.return_value = True
        self.bridge.train_vision.return_value = "학습 완료"

        self.session = Mock()
        self.session.run.return_value = "종료"

        self.teacher = Mock()
        self.teacher.grade.return_value = {"graded": 1, "attempts": 1}

        modules = patch.dict(
            sys.modules,
            {
                "play_runtime.vision_bridge": self.bridge,
                "play_runtime.vision_session": self.session,
                "play_runtime.vision_teacher": self.teacher,
            },
        )
        modules.start()
        self.addCleanup(modules.stop)

        self.block_play = Mock(return_value=False)
        self.page = LearningPage(self.block_play, self.base / "training")
        self.addCleanup(self.page.deleteLater)
        self.addCleanup(self.page.shutdown)

        confirm_patch = patch.object(self.page, "_confirm_vision_play", return_value=False)
        self.confirm = confirm_patch.start()
        self.addCleanup(confirm_patch.stop)

        self.overlay = self._build_fake_overlay()
        self.server = mcp_server.Poe2GuideMCPServer(base_dir=self.base)

    def _build_fake_overlay(self):
        scope = _load_overlay_methods()
        cls = type("FakeOverlay", (), scope)
        win = cls()
        win._quitting = False
        win.learning_page = self.page
        win.play_chat = Mock()
        win.play_chat.session = None
        win.play_chat.recording_active = self.page.is_recording
        win.showNormal = Mock()
        win.raise_ = Mock()
        win.activateWindow = Mock()
        return win

    def _finish_worker(self):
        if self.page._worker:
            self.page._worker.join(2)
        self.app.processEvents()
        self.assertIsNone(self.page._job)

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
                        "params": {"name": tool_name, "arguments": arguments or {}},
                    }
                )
            finally:
                done.set()

        thread = threading.Thread(target=client, daemon=True)
        thread.start()
        deadline = time.monotonic() + 3.0
        while not done.is_set() and time.monotonic() < deadline:
            guide_control.dispatch(self.base, self.overlay._handle_play_command)
            self.app.processEvents()
            time.sleep(0.01)
        thread.join(2)
        self.assertTrue(done.is_set())
        resp = result_box["resp"]
        text = resp["result"]["content"][0]["text"]
        return resp["result"]["isError"], text

    def test_mcp_tool_definitions_and_strict_argument_validation(self):
        listed = self.server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        tools = {t["name"]: t for t in listed["result"]["tools"]}
        for name in (
            "get_vision_practice_status",
            "start_vision_practice",
            "stop_vision_practice",
        ):
            self.assertIn(name, tools)
            self.assertFalse(tools[name]["inputSchema"]["additionalProperties"])

        start_schema = tools["start_vision_practice"]["inputSchema"]
        self.assertEqual(set(start_schema["required"]), {"confirmed", "model_sha256"})
        self.assertEqual(start_schema["properties"]["confirmed"]["type"], "boolean")

        with patch.object(guide_control, "request") as ipc:
            bad_calls = [
                ("get_vision_practice_status", {"extra": 1}),
                ("stop_vision_practice", {"extra": 1}),
                ("start_vision_practice", {}),
                ("start_vision_practice", {"confirmed": False, "model_sha256": self.candidate_sha}),
                ("start_vision_practice", {"confirmed": "true", "model_sha256": self.candidate_sha}),
                ("start_vision_practice", {"confirmed": 1, "model_sha256": self.candidate_sha}),
                ("start_vision_practice", {"confirmed": True, "model_sha256": "abc"}),
                ("start_vision_practice", {"confirmed": True, "model_sha256": self.candidate_sha.upper()}),
                ("start_vision_practice", {"confirmed": True, "model_sha256": self.candidate_sha, "extra": True}),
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

    def test_status_returns_required_sanitized_fields_without_secrets(self):
        diag_path = self.page.root / "vision_session_status.json"
        diag_path.parent.mkdir(parents=True, exist_ok=True)
        diag_path.write_text(
            json.dumps(
                {
                    "mode": "practice",
                    "running": False,
                    "state": "stopped",
                    "stage": "Bearer sk-secret123456",
                    "reason_code": "OPENAI_API_KEY=AIzaSySecretToken",
                    "reason": "password=mysecret",
                    "detail": "cookie=session_secret",
                    "retries": 2,
                    "failures": {"guard": 1, "api_key_leak": 9},
                    "vetoes": {"panel_veto": 3, "token_bad": 5},
                    "recoveries": {"focus_lost": 1},
                    "inputs": {
                        "frames": 120,
                        "predictions": 115,
                        "total": 44,
                        "actions": {"move_up": 20, "secret_key": 7},
                        "drops": {"cooldown": 4, "bearer_xyz": 2},
                    },
                }
            ),
            encoding="utf-8",
        )

        is_err, text = self._call_mcp_ipc("get_vision_practice_status")
        self.assertFalse(is_err, text)
        data = json.loads(text)

        self.assertEqual(
            set(data.keys()),
            {
                "active",
                "practice_ready",
                "model_sha256",
                "recording",
                "training",
                "stage",
                "counters",
                "reason",
                "performance_exam",
            },
        )
        self.assertFalse(data["active"])
        self.assertTrue(data["practice_ready"])
        self.assertEqual(data["model_sha256"], self.candidate_sha)
        self.assertFalse(data["recording"])
        self.assertFalse(data["training"])
        self.assertEqual(data["counters"]["frames"], 120)
        self.assertEqual(data["counters"]["predictions"], 115)
        self.assertEqual(data["counters"]["inputs"], 44)
        self.assertEqual(data["counters"]["retries"], 2)
        self.assertEqual(data["counters"]["actions"], {"move_up": 20})
        self.assertEqual(data["counters"]["drops"], {"cooldown": 4})
        self.assertEqual(data["counters"]["vetoes"], {"panel_veto": 3})
        self.assertEqual(data["counters"]["recoveries"], {"focus_lost": 1})
        self.assertEqual(data["counters"]["failures"], {"guard": 1})
        for leak in ("sk-secret", "AIzaSy", "Bearer", "mysecret", "session_secret", "api_key", "secret_key"):
            self.assertNotIn(leak.lower(), text.lower())
        self.overlay.showNormal.assert_not_called()
        self.overlay.play_chat.send.assert_not_called()

    def test_start_via_mcp_confirmed_focuses_self_and_preserves_button_modal(self):
        entered = threading.Event()
        seen_reason = []

        def fake_run(root, cancel, emit, **kwargs):
            entered.set()
            cancel.wait(2)
            seen_reason.append(getattr(cancel, "_vision_cancel_reason", None))
            return "연습 AI를 중지했습니다."

        self.session.run.side_effect = fake_run

        is_err, status_text = self._call_mcp_ipc("get_vision_practice_status")
        self.assertFalse(is_err)
        sha = json.loads(status_text)["model_sha256"]

        is_err, start_text = self._call_mcp_ipc(
            "start_vision_practice",
            {"confirmed": True, "model_sha256": sha},
        )
        self.assertFalse(is_err, start_text)
        start_data = json.loads(start_text)
        self.assertTrue(start_data["active"])
        self.assertEqual(start_data["model_sha256"], sha)
        self.assertTrue(entered.wait(2))
        self.confirm.assert_not_called()
        self.overlay.showNormal.assert_called_once()
        self.overlay.raise_.assert_called_once()
        self.overlay.activateWindow.assert_called_once()
        self.overlay.play_chat.send.assert_not_called()
        self.overlay.play_chat.start_session.assert_not_called()
        self.assertTrue(self.session.run.call_args.kwargs.get("practice"))
        self.assertFalse(self.session.run.call_args.kwargs.get("preview"))
        self.assertIsNotNone(self.session.run.call_args.kwargs.get("expected_files"))

        is_err, stop_text = self._call_mcp_ipc("stop_vision_practice")
        self.assertFalse(is_err, stop_text)
        self._finish_worker()
        self.assertEqual(seen_reason, ["manual_stop"])
        self.overlay.play_chat.send.assert_not_called()

        self.confirm.return_value = False
        self.page.vision_play.click()
        self.confirm.assert_called_once_with(practice=True)
        self.assertIsNone(self.page._job)

    def test_start_rejects_qualified_mismatch_snapshot_mutation_guards_and_replay(self):
        self.bridge.model_ready.return_value = True
        self.bridge.practice_ready.return_value = True
        is_err, text = self._call_mcp_ipc(
            "start_vision_practice",
            {"confirmed": True, "model_sha256": self.candidate_sha},
        )
        self.assertTrue(is_err)
        self.session.run.assert_not_called()
        self.overlay.showNormal.assert_not_called()
        self.overlay.play_chat.send.assert_not_called()

        self.bridge.model_ready.return_value = False
        self.bridge.practice_ready.return_value = False
        is_err, _ = self._call_mcp_ipc(
            "start_vision_practice",
            {"confirmed": True, "model_sha256": self.candidate_sha},
        )
        self.assertTrue(is_err)
        self.session.run.assert_not_called()
        self.overlay.showNormal.assert_not_called()

        self.bridge.practice_ready.return_value = True
        wrong_sha = "0" * 64
        is_err, _ = self._call_mcp_ipc(
            "start_vision_practice",
            {"confirmed": True, "model_sha256": wrong_sha},
        )
        self.assertTrue(is_err)
        self.session.run.assert_not_called()
        self.overlay.showNormal.assert_not_called()

        self.block_play.return_value = True
        is_err, _ = self._call_mcp_ipc(
            "start_vision_practice",
            {"confirmed": True, "model_sha256": self.candidate_sha},
        )
        self.assertTrue(is_err)
        self.block_play.return_value = False

        self.page._recording = True
        try:
            is_err, _ = self._call_mcp_ipc(
                "start_vision_practice",
                {"confirmed": True, "model_sha256": self.candidate_sha},
            )
            self.assertTrue(is_err)
        finally:
            self.page._recording = False

        self.page._job = "vision_train"
        try:
            is_err, _ = self._call_mcp_ipc(
                "start_vision_practice",
                {"confirmed": True, "model_sha256": self.candidate_sha},
            )
            self.assertTrue(is_err)
        finally:
            self.page._job = None

        self.overlay.showNormal.assert_not_called()

        def mutate_on_focus():
            self.candidate.write_bytes(b"mutated-after-status")

        self.overlay.showNormal.side_effect = mutate_on_focus
        is_err, _ = self._call_mcp_ipc(
            "start_vision_practice",
            {"confirmed": True, "model_sha256": self.candidate_sha},
        )
        self.assertTrue(is_err)
        self.session.run.assert_not_called()
        self.overlay.showNormal.side_effect = None

        fresh_sha = hashlib.sha256(b"mutated-after-status").hexdigest()
        req = {
            "confirmed": True,
            "model_sha256": fresh_sha,
            "request_id": "single-nonce-1",
            "issued_at": time.time(),
        }
        first = self.page.start_vision_practice_mcp(req)
        self.assertNotIn("error", first)
        self._finish_worker()

        replay = self.page.start_vision_practice_mcp(req)
        self.assertIn("error", replay)

        stale = self.page.start_vision_practice_mcp(
            {
                "confirmed": True,
                "model_sha256": fresh_sha,
                "request_id": "stale-nonce-2",
                "issued_at": time.time() - 10.0,
            }
        )
        self.assertIn("error", stale)
        self.overlay.play_chat.send.assert_not_called()

    def test_stop_only_stops_practice_not_training_recording_or_qualified(self):
        self.page._recording = True
        try:
            is_err, text = self._call_mcp_ipc("stop_vision_practice")
            self.assertFalse(is_err)
            self.assertFalse(json.loads(text)["active"])
            self.assertTrue(self.page._recording)
        finally:
            self.page._recording = False

        train_entered = threading.Event()
        train_release = threading.Event()

        def slow_train(root, cancel, emit, **kwargs):
            train_entered.set()
            train_release.wait(2)
            return "학습 중지" if cancel.is_set() else "학습 완료"

        self.bridge.train_vision.side_effect = slow_train
        self.page.vision_train.click()
        self.assertTrue(train_entered.wait(2))
        is_err, text = self._call_mcp_ipc("stop_vision_practice")
        self.assertFalse(is_err)
        self.assertFalse(self.page._cancel.is_set())
        train_release.set()
        self._finish_worker()

        self.bridge.model_ready.return_value = True
        self.bridge.practice_ready.return_value = False
        self.page._sync()
        self.confirm.return_value = True
        play_entered = threading.Event()
        play_release = threading.Event()

        def qualified_run(root, cancel, emit, **kwargs):
            play_entered.set()
            play_release.wait(2)
            return "종료"

        self.session.run.side_effect = qualified_run
        self.page.vision_play.click()
        self.assertTrue(play_entered.wait(2))
        is_err, text = self._call_mcp_ipc("stop_vision_practice")
        self.assertFalse(is_err)
        self.assertFalse(self.page._cancel.is_set())
        play_release.set()
        self._finish_worker()
        self.overlay.play_chat.send.assert_not_called()

    def test_cancel_reasons_escape_only_hotkey_and_stale_attribute_cleared(self):
        def start_practice():
            entered = threading.Event()
            observed = {}

            def worker(root, cancel, emit, **kwargs):
                observed["initial_has_attr"] = hasattr(cancel, "_vision_cancel_reason")
                entered.set()
                cancel.wait(2)
                observed["after_wait_reason"] = getattr(cancel, "_vision_cancel_reason", None)
                return "정지"

            self.session.run.side_effect = worker
            res = self.page.start_vision_practice_mcp(
                {
                    "confirmed": True,
                    "model_sha256": self.candidate_sha,
                    "request_id": f"req-{time.time_ns()}",
                    "issued_at": time.time(),
                }
            )
            self.assertNotIn("error", res)
            self.assertTrue(entered.wait(2))
            return observed

        obs1 = start_practice()
        self.assertFalse(obs1["initial_has_attr"])
        for key in (Qt.Key.Key_W, Qt.Key.Key_A, Qt.Key.Key_S, Qt.Key.Key_D, Qt.Key.Key_Space, Qt.Key.Key_Return):
            self.page.eventFilter(
                self.page,
                QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier),
            )
        self.page.eventFilter(
            self.page,
            QMouseEvent(
                QEvent.Type.MouseButtonPress,
                QPointF(10.0, 10.0),
                QPointF(10.0, 10.0),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
        self.assertFalse(self.page._cancel.is_set())
        self.assertFalse(hasattr(self.page._cancel, "_vision_cancel_reason"))

        self.page.eventFilter(
            self.page,
            QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier),
        )
        self._finish_worker()
        self.assertEqual(obs1["after_wait_reason"], "escape")

        obs2 = start_practice()
        self.assertFalse(obs2["initial_has_attr"])
        with patch("ctypes.windll.user32.GetAsyncKeyState", return_value=0x8000):
            self.page._check_escape()
        self._finish_worker()
        self.assertEqual(obs2["after_wait_reason"], "escape")

        obs3 = start_practice()
        self.assertFalse(obs3["initial_has_attr"])
        self.page.vision_play.click()
        self.assertFalse(self.page._cancel.is_set())
        self.page.eventFilter(self.page,QKeyEvent(QEvent.Type.KeyPress,Qt.Key.Key_Escape,Qt.KeyboardModifier.NoModifier))
        self._finish_worker()
        self.assertEqual(obs3["after_wait_reason"], "escape")

        obs4 = start_practice()
        self.assertFalse(obs4["initial_has_attr"])
        self.page.stop_vision_practice_mcp()
        self._finish_worker()
        self.assertEqual(obs4["after_wait_reason"], "manual_stop")

        obs5 = start_practice()
        self.assertFalse(obs5["initial_has_attr"])
        self.page.shutdown()
        self.assertEqual(obs5["after_wait_reason"], "app_close")

    def test_version_json_bumped_to_1_1_219(self):
        version_path = Path(__file__).resolve().parents[1] / "version.json"
        data = json.loads(version_path.read_text(encoding="utf-8"))
        raw_parts = str(data["version"]).strip().split(".")
        self.assertEqual(len(raw_parts), 3)
        self.assertTrue(all(part.isdigit() for part in raw_parts))
        version_parts = tuple(int(part) for part in raw_parts)
        self.assertGreaterEqual(version_parts, (1, 1, 219))
        self.assertIsInstance(data.get("release_notes"), str)
        self.assertTrue(data["release_notes"].strip())
        for name in (
            "get_vision_practice_status",
            "start_vision_practice",
            "stop_vision_practice",
        ):
            self.assertIn(name, mcp_server.PLAY_TOOLS)
            self.assertTrue(str(mcp_server.PLAY_TOOLS[name]).strip())


if __name__ == "__main__":
    unittest.main()
