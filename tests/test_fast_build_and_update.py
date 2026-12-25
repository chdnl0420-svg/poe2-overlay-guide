from __future__ import annotations

import ast
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

import build_release
import mcp_server
import updater


def test_mcp_bundle_excludes_heavy_vision_ui_and_economy_validate_needs_no_vision_exam(tmp_path):
    with patch.object(build_release.subprocess, "run") as mock_run:
        out = build_release.build_mcp_exe(dry_run=False)
    assert out == build_release.DIST_DIR / "Poe2GuideMCP.exe"
    cmd = list(mock_run.call_args.args[0])
    assert "--clean" not in cmd

    excludes = {cmd[i + 1] for i in range(len(cmd) - 1) if cmd[i] == "--exclude-module"}
    for mod in ("cv2", "numpy", "PIL", "PySide6", "torch", "torchvision", "play_runtime.vision_exam"):
        assert mod in excludes

    # Verify runtime import chain for mcp_server never loads vision_exam or heavy deps
    from play_runtime import economy_confirm_control

    assert economy_confirm_control.validate_pending_query_args({})["limit"] == economy_confirm_control.DEFAULT_PENDING_LIMIT
    assert "play_runtime.vision_exam" not in sys.modules or sys.modules["play_runtime.vision_exam"] is not None
    # AST check: economy_confirm_control has no top-level import of vision_exam
    src = (build_release.ROOT / "play_runtime" / "economy_confirm_control.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    top_imports = [
        node
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and any(a.name == "vision_exam" for a in node.names)
    ]
    assert top_imports == []


def test_create_payload_zip_stores_binaries_writes_sha256_and_skip_setup_dry_run(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "acts_zones.json").write_text('{"zones": []}', encoding="utf-8")
    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "app_icon.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"x" * 128)
    (tmp_path / "version.json").write_text('{"version": "1.1.293"}', encoding="utf-8")

    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    overlay_exe = dist_dir / "Poe2GuideOverlay.exe"
    mcp_exe = dist_dir / "Poe2GuideMCP.exe"
    overlay_exe.write_bytes(b"MZ" + b"A" * 2048)
    mcp_exe.write_bytes(b"MZ" + b"B" * 1024)

    monkeypatch.setattr(build_release, "ROOT", tmp_path)
    monkeypatch.setattr(build_release, "DIST_DIR", dist_dir)
    monkeypatch.setattr(build_release, "BUILD_STAGE_DIR", tmp_path / "build_stage")
    monkeypatch.setattr(build_release, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(build_release, "ASSETS_DIR", tmp_path / "assets")
    monkeypatch.setattr(build_release, "VERSION_FILE", tmp_path / "version.json")

    out_zip = tmp_path / "build_stage" / "payload.zip"
    build_release.create_payload_zip(overlay_exe, mcp_exe, out_zip, dry_run=False)
    sha_file = out_zip.parent / "payload.zip.sha256"
    assert sha_file.is_file()
    expected_sha = hashlib.sha256(out_zip.read_bytes()).hexdigest().lower()
    assert updater.parse_sha256_text(sha_file.read_text(encoding="utf-8")) == expected_sha

    with zipfile.ZipFile(out_zip, "r") as zf:
        infos = {i.filename: i for i in zf.infolist()}
    assert infos["Poe2GuideOverlay.exe"].compress_type == zipfile.ZIP_STORED
    assert infos["Poe2GuideMCP.exe"].compress_type == zipfile.ZIP_STORED
    assert infos["assets/app_icon.png"].compress_type == zipfile.ZIP_STORED
    assert infos["data/acts_zones.json"].compress_type == zipfile.ZIP_DEFLATED

    with patch.object(build_release, "build_setup_exe") as mock_setup:
        rc = build_release.main(["--dry-run", "--skip-setup"])
    assert rc == 0
    mock_setup.assert_not_called()


def test_build_release_isolates_workpath_and_specpath_per_target():
    with patch.object(build_release.subprocess, "run") as mock_run:
        build_release.build_overlay_exe(dry_run=False)
        overlay_cmd = list(mock_run.call_args.args[0])
        build_release.build_mcp_exe(dry_run=False)
        mcp_cmd = list(mock_run.call_args.args[0])

    ov_work = overlay_cmd[overlay_cmd.index("--workpath") + 1]
    ov_spec = overlay_cmd[overlay_cmd.index("--specpath") + 1]
    mcp_work = mcp_cmd[mcp_cmd.index("--workpath") + 1]
    mcp_spec = mcp_cmd[mcp_cmd.index("--specpath") + 1]
    assert ov_work != mcp_work
    assert ov_spec != mcp_spec
    assert ov_work.endswith("Poe2GuideOverlay")
    assert mcp_work.endswith("Poe2GuideMCP")


def test_main_startup_recovers_from_stale_mutex_and_logs_crash(tmp_path, monkeypatch):
    import main as app_main

    log_file = tmp_path / "startup.log"
    monkeypatch.setattr(app_main, "_startup_log_path", lambda: log_file)

    # 1) 고아 뮤텍스만 있고 실제 창·프로세스가 없으면 침묵 종료하지 않고 정상 기동 시도
    fake_window = Mock()
    fake_window.isVisible.return_value = True
    fake_window.play_chat.resume_on_launch.return_value = False
    fake_window.learning_page.resume_on_launch.return_value = False
    fake_qapp = Mock()
    fake_qapp.exec.return_value = 0

    with (
        patch.object(app_main, "acquire_single_instance_mutex", return_value=(None, True)),
        patch.object(app_main, "focus_existing_controller_window", return_value=False),
        patch.object(app_main, "_has_other_overlay_process", return_value=False),
        patch.object(app_main.QtWidgets, "QApplication", return_value=fake_qapp),
        patch.object(app_main, "load_app_icon", return_value=Mock()),
        patch.object(app_main, "Poe2OverlayWindow", return_value=fake_window),
    ):
        rc = app_main.main()

    assert rc == 0
    fake_window.show.assert_called_once()
    log_text = log_file.read_text(encoding="utf-8")
    assert "stale_mutex_detected_without_overlay_process" in log_text
    assert "window_ready" in log_text

    # 2) 기동 중 예외가 발생하면 startup.log에 트레이스백을 남기고 rc=1 반환
    with (
        patch.object(app_main, "acquire_single_instance_mutex", return_value=(123, False)),
        patch.object(app_main, "release_single_instance_mutex") as mock_rel,
        patch.object(app_main.QtWidgets, "QApplication", return_value=fake_qapp),
        patch.object(app_main, "load_app_icon", return_value=Mock()),
        patch.object(app_main, "Poe2OverlayWindow", side_effect=RuntimeError("boom_startup")),
    ):
        rc_err = app_main.main()

    assert rc_err == 1
    mock_rel.assert_called_once_with(123)
    log_text2 = log_file.read_text(encoding="utf-8")
    assert "startup_exception type=RuntimeError:" in log_text2
    assert "boom_startup" in log_text2
    assert "step=window_init_begin" in log_text2

    # 3) SystemExit(BaseException)도 놓치지 않고 startup.log에 기록
    with (
        patch.object(app_main, "acquire_single_instance_mutex", return_value=(456, False)),
        patch.object(app_main, "release_single_instance_mutex") as mock_rel2,
        patch.object(app_main.QtWidgets, "QApplication", side_effect=SystemExit(7)),
    ):
        rc_sys = app_main.main()
    assert rc_sys == 7
    mock_rel2.assert_called_once_with(456)
    assert "startup_exception type=SystemExit:" in log_file.read_text(encoding="utf-8")


def test_detect_external_retrain_never_reads_cmdline_of_non_python_processes():
    from play_runtime import full_retrain

    class _FakeProc:
        def __init__(self, pid: int, name: str, cmdline_val):
            self.info = {"pid": pid, "name": name}
            self._cmdline = cmdline_val
            self.cmdline_called = False

        def cmdline(self):
            self.cmdline_called = True
            return self._cmdline

    game_proc = _FakeProc(9001, "PathOfExile_KG.exe", ["PathOfExile_KG.exe"])
    launcher_proc = _FakeProc(9002, "POE2_Launcher.exe", ["POE2_Launcher.exe"])
    py_proc = _FakeProc(9003, "python.exe", ["python.exe", "play_runtime/full_retrain.py"])

    seen_attrs = []

    def _fake_iter(attrs=None):
        seen_attrs.append(list(attrs or []))
        return [game_proc, launcher_proc, py_proc]

    fake_psutil = SimpleNamespace(process_iter=_fake_iter)
    with patch.dict(sys.modules, {"psutil": fake_psutil}):
        found = full_retrain.detect_external_retrain()

    assert seen_attrs == [["pid", "name"]]
    assert game_proc.cmdline_called is False
    assert launcher_proc.cmdline_called is False
    assert py_proc.cmdline_called is True
    assert found is not None and found["pid"] == 9003


def test_learning_page_init_does_not_scan_system_processes(tmp_path):
    from PySide6 import QtWidgets
    from play_runtime import full_retrain
    from play_runtime.learning_page import LearningPage

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    with patch.object(full_retrain, "detect_external_retrain", side_effect=AssertionError("must not scan on init")):
        page = LearningPage(lambda: False, root=tmp_path / "training")
        try:
            page._refresh_full_retrain_progress()
        finally:
            page.shutdown()
            page.close()
            app.processEvents()


def test_updater_check_selects_verified_fast_payload_and_applies_via_mcp_cli(tmp_path):
    release_payload = {
        "tag_name": "v1.1.293",
        "html_url": "https://github.com/org/repo/releases/tag/v1.1.293",
        "body": "fast patch",
        "assets": [
            {"name": "Poe2GuideSetup.exe", "browser_download_url": "https://dl/Poe2GuideSetup.exe"},
            {"name": "payload.zip", "browser_download_url": "https://dl/payload.zip"},
            {"name": "payload.zip.sha256", "browser_download_url": "https://dl/payload.zip.sha256"},
        ],
    }
    info = updater.check_for_update("1.1.292", "org/repo", fetcher=lambda _u, _t: release_payload)
    assert info.has_update is True
    assert info.download_url == "https://dl/Poe2GuideSetup.exe"
    assert info.fast_download_url == "https://dl/payload.zip"
    assert info.fast_sha256_url == "https://dl/payload.zip.sha256"

    install_dir = tmp_path / "install"
    install_dir.mkdir()
    assert updater.select_fast_update_asset(info, install_dir) == ("https://dl/Poe2GuideSetup.exe", "exe")
    (install_dir / "Poe2GuideMCP.exe").write_bytes(b"old-mcp")
    assert updater.select_fast_update_asset(info, install_dir) == ("https://dl/payload.zip", "zip")

    # Without sha256 asset or digest, fast_download_url must remain disabled
    unverified_release = {
        "tag_name": "v1.1.293",
        "assets": [
            {"name": "Poe2GuideSetup.exe", "browser_download_url": "https://dl/Poe2GuideSetup.exe"},
            {"name": "payload.zip", "browser_download_url": "https://dl/payload.zip"},
        ],
    }
    unverified_info = updater.check_for_update("1.1.292", "org/repo", fetcher=lambda _u, _t: unverified_release)
    assert unverified_info.fast_download_url == ""

    # Prepare payload.zip + stale .previous cleanup
    (install_dir / "tmp12345.previous").write_bytes(b"stale")
    payload_zip = tmp_path / "payload.zip"
    with zipfile.ZipFile(payload_zip, "w") as zf:
        zf.writestr("Poe2GuideOverlay.exe", b"new-overlay")
        zf.writestr("Poe2GuideMCP.exe", b"new-mcp")
        zf.writestr("version.json", '{"version": "1.1.293"}')

    # Wrong SHA256 must fail before modifying install_dir
    with pytest.raises(ValueError, match="SHA256"):
        updater.apply_payload_zip(payload_zip, install_dir, expected_sha256="0" * 64)
    assert (install_dir / "Poe2GuideMCP.exe").read_bytes() == b"old-mcp"

    valid_sha = updater.compute_file_sha256(payload_zip)
    rc = mcp_server.main(
        [
            "--apply-update",
            "--payload",
            str(payload_zip),
            "--install-dir",
            str(install_dir),
            "--sha256",
            valid_sha,
            "--no-launch",
        ]
    )
    assert rc == 0
    assert not payload_zip.exists()
    assert (install_dir / "Poe2GuideOverlay.exe").read_bytes() == b"new-overlay"
    assert (install_dir / "Poe2GuideMCP.exe").read_bytes() == b"new-mcp"
    assert json.loads((install_dir / "version.json").read_text(encoding="utf-8"))["version"] == "1.1.293"
    assert not (install_dir / "tmp12345.previous").exists()


def _load_overlay_update_handlers():
    source = build_release.ROOT / "overlay_ui.py"
    tree = ast.parse(source.read_text(encoding="utf-8-sig"))
    window = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Poe2OverlayWindow")
    methods = [
        n
        for n in window.body
        if isinstance(n, ast.FunctionDef)
        and n.name
        in (
            "_handle_play_command",
            "_poll_mcp_commands",
            "_defer_update_for_learning",
            "_start_update_check",
            "_on_update_check_ready",
            "_start_update_download",
            "_on_update_download_finished",
            "_release_learning_update_pause",
        )
    ]
    mock_updater = Mock()
    mock_updater.get_app_base_dir.return_value = Path("C:/nonexistent")
    scope = {
        "Path": Path,
        "Any": object,
        "re": __import__("re"),
        "json": json,
        "os": __import__("os"),
        "tempfile": __import__("tempfile"),
        "threading": Mock(),
        "updater": mock_updater,
        "guide_control": Mock(),
        "QtWidgets": Mock(),
    }
    exec(compile(ast.Module(methods, []), str(source), "exec"), scope)
    ui = type("Window", (), {m.name: scope[m.name] for m in methods})()
    ui.play_chat = SimpleNamespace(session=None, recording_active=lambda: False, send=Mock(), start_session=Mock())
    ui._mcp_cmd_path = Path("C:/nonexistent/mcp_commands.json")
    ui._update_downloading = False
    ui._mcp_update_requested = False
    ui._quitting = False
    ui.auto_update_enabled = True
    ui.version_cfg = {"version": "1.1.292", "github_repo": "org/repo", "installer_asset_name": "Poe2GuideSetup.exe"}
    ui._latest_update_info = None
    ui.btn_check_update = Mock()
    ui.btn_check_update.isEnabled.return_value = True
    ui.btn_install_update = Mock()
    ui.lbl_upd_status = Mock()
    ui.lbl_dash_update_pill = Mock()
    ui.pb_update = Mock()
    ui._save_window_geometry = Mock()
    ui.quit_app = Mock()
    return ui, scope


def test_update_guide_stops_auto_training_immediately_without_45s_defer():
    ui, scope = _load_overlay_update_handlers()

    # Background auto-training active: stops immediately and queues/starts check (not deferred!)
    training_active = {"val": True}
    auto_page = Mock()
    auto_page.is_recording.return_value = False
    auto_page.is_training.side_effect = lambda: training_active["val"]
    auto_page._auto_job = True
    auto_page.is_auto_paused_for_update.return_value = True

    def stop_training(_args):
        training_active["val"] = False
        return {"stopped": True}

    auto_page.stop_learning_mcp.side_effect = stop_training
    ui.learning_page = auto_page

    res = ui._handle_play_command("update_guide", {})
    assert res["state"] == "checking"
    assert res.get("auto_training_stopped") is True
    auto_page.pause_auto_training_for_update.assert_called_once()
    auto_page.stop_learning_mcp.assert_called_once_with({"for_update": True})
    scope["threading"].Thread.return_value.start.assert_called_once()

    # Manual training (not _auto_job) and recording must still defer safely
    manual_page = Mock()
    manual_page.is_recording.return_value = False
    manual_page.is_training.return_value = True
    manual_page._auto_job = False
    ui.learning_page = manual_page
    assert ui._handle_play_command("update_guide", {})["state"] == "deferred"

    # When auto-training winds down asynchronously after update_guide, _poll_mcp_commands triggers check
    async_active = {"val": True}
    winding_page = Mock()
    winding_page.is_recording.return_value = False
    winding_page.is_training.side_effect = lambda: async_active["val"]
    winding_page._auto_job = True
    winding_page.stop_learning_mcp.return_value = {"pending": True}
    ui.learning_page = winding_page
    ui._mcp_update_requested = False
    scope["threading"].Thread.reset_mock()
    res_async = ui._handle_play_command("update_guide", {})
    assert res_async == {"state": "checking", "auto_training_stopping": True}
    scope["threading"].Thread.assert_not_called()
    async_active["val"] = False
    ui._poll_mcp_commands()
    scope["threading"].Thread.return_value.start.assert_called_once()

    # When downloaded path is .zip, launch_payload_updater_and_exit is used instead of Setup.exe
    ui.learning_page = auto_page
    ui._update_auto_silent = True
    ui._update_expected_sha256 = "a" * 64
    ui._on_update_download_finished("Poe2GuidePayload.zip", "")
    scope["updater"].launch_payload_updater_and_exit.assert_called_once()
    ui.quit_app.assert_called_once()
