from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock


class LearningUpdateGuardTests(TestCase):
    def setUp(self):
        # Load only the update methods without importing Qt or starting the app.
        source = Path(__file__).resolve().parents[1] / "overlay_ui.py"
        tree = ast.parse(source.read_text(encoding="utf-8-sig"))
        window = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                      and n.name == "Poe2OverlayWindow")
        methods = [n for n in window.body if isinstance(n, ast.FunctionDef)
                   and "update" in n.name and not n.decorator_list]
        self.threading = Mock()
        self.updater = Mock()
        scope = dict(threading=self.threading, updater=self.updater, Path=Path, Any=object)
        exec(compile(ast.Module(methods, []), str(source), "exec"), scope)
        self.ui = type("Window", (), {m.name: scope[m.name] for m in methods})()
        self.page = Mock()
        self.page.is_recording.return_value = True
        self.page.is_training.return_value = False
        self.ui.learning_page = self.page
        self.ui.version_cfg = {}
        self.ui._mcp_update_requested = False
        self.ui._update_downloading = False
        self.ui.auto_update_enabled = True
        self.ui._latest_update_info = SimpleNamespace(has_update=True, download_url="mock")
        for name in ("btn_check_update", "btn_install_update", "lbl_upd_status",
                     "lbl_dash_update_pill", "pb_update", "_save_window_geometry", "quit_app"):
            setattr(self.ui, name, Mock())

    def test_timer_retries_after_recording(self):
        self.ui._start_update_check(silent=True)
        self.threading.Thread.assert_not_called()
        self.page.is_recording.return_value = False
        self.ui._start_update_check(silent=True)
        self.threading.Thread.return_value.start.assert_called_once()

    def test_manual_actions_show_deferral(self):
        for action in (self.ui._start_update_check, self.ui._start_update_download):
            self.ui.lbl_upd_status.reset_mock()
            action()
            self.assertIn("보류", self.ui.lbl_upd_status.setText.call_args.args[0])
            self.threading.Thread.assert_not_called()

    def test_training_including_pause_blocks_check_result(self):
        self.page.is_recording.return_value = False
        self.page.is_training.return_value = True
        self.ui._start_update_download = Mock()
        for silent in (True, False):
            self.ui._on_update_check_ready(self.ui._latest_update_info, silent)
            self.ui.btn_check_update.setEnabled.assert_called_with(True)
            self.ui._start_update_download.assert_not_called()

    def test_recording_started_during_download(self):
        for auto in (True, False):
            self.ui._update_auto_silent = auto
            self.ui._update_downloading = True
            self.ui._on_update_download_finished("setup.exe", "")
            self.assertFalse(self.ui._update_downloading)
            self.ui.btn_install_update.setEnabled.assert_called_with(True)
            self.page.shutdown.assert_not_called()
            self.updater.launch_installer_and_exit.assert_not_called()
            self.ui.quit_app.assert_not_called()

    def test_before_page_initialization(self):
        del self.ui.learning_page
        self.ui._start_update_check(silent=True)
        self.threading.Thread.return_value.start.assert_called_once()
        self.ui._update_auto_silent = True
        self.ui._on_update_download_finished("setup.exe", "")
        self.updater.launch_installer_and_exit.assert_called_once_with(
            Path("setup.exe"), silent=True, exit_app=False)
        self.ui.quit_app.assert_called_once()
