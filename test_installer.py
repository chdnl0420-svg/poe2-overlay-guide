"""installer_gui.py 및 build_release.py 단위 + GUI 스모크 테스트."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path

import build_release
from updater import parse_semver
from installer_gui import (
    MCP_EXE_NAME,
    OVERLAY_EXE_NAME,
    build_installer_window,
    install_payload,
    load_installer_version,
    parse_installer_args,
)


def _create_dummy_payload(zip_path: Path) -> None:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(OVERLAY_EXE_NAME, b"dummy-overlay-exe")
        zf.writestr(MCP_EXE_NAME, b"dummy-mcp-exe")
        zf.writestr("version.json", json.dumps({"version": "1.0.0"}))
        zf.writestr("data/acts_zones.json", json.dumps({"zones": []}))


class TestInstallerPayload(unittest.TestCase):
    def test_install_payload_extracts_and_merges_mcp_with_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            payload_zip = tmp_dir / "payload.zip"
            install_dir = tmp_dir / "install_target"
            mcp_cfg = tmp_dir / "antigravity" / "mcp_config.json"
            mcp_cfg.parent.mkdir(parents=True, exist_ok=True)
            mcp_cfg.write_text(
                json.dumps({"mcpServers": {"other-server": {"command": "python", "args": ["x.py"]}}}),
                encoding="utf-8",
            )
            _create_dummy_payload(payload_zip)

            progress_events = []
            res = install_payload(
                payload_zip=payload_zip,
                install_dir=install_dir,
                register_antigravity=True,
                create_shortcuts=False,  # 테스트 환경 바탕화면 오염 방지
                progress_cb=lambda pct, msg: progress_events.append((pct, msg)),
                mcp_config_override=mcp_cfg,
                kill_running=False,
            )

            self.assertEqual(res["extracted_files"], 4)
            self.assertTrue((install_dir / OVERLAY_EXE_NAME).exists())
            self.assertTrue((install_dir / MCP_EXE_NAME).exists())
            self.assertTrue((install_dir / "data" / "acts_zones.json").exists())
            self.assertEqual(progress_events[-1][0], 100)

            # 백업 파일 및 병합 결과 검증
            backup_path = Path(res["mcp_result"]["backup_path"])
            self.assertTrue(backup_path.exists())
            merged = json.loads(mcp_cfg.read_text(encoding="utf-8"))
            self.assertIn("other-server", merged["mcpServers"])
            self.assertIn("poe2-guide", merged["mcpServers"])
            self.assertEqual(
                merged["mcpServers"]["poe2-guide"]["command"],
                str((install_dir / MCP_EXE_NAME).resolve()),
            )

    def test_build_release_dry_run(self):
        rc = build_release.main(["--dry-run"])
        self.assertEqual(rc, 0)
        self.assertGreaterEqual(parse_semver(load_installer_version()), (1, 0, 1))

    def test_parse_installer_args_variants(self):
        a_empty = parse_installer_args([])
        self.assertFalse(a_empty.silent)

        a_silent = parse_installer_args(["--silent", "--no-launch"])
        self.assertTrue(a_silent.silent)
        self.assertTrue(a_silent.no_launch)

        a_inno = parse_installer_args(["/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"])
        self.assertTrue(a_inno.silent)

    def test_copy_zip_member_with_retry_recovers_after_permission_errors(self):
        """Windows exe 핸들 잠금(PermissionError [Errno 13]) 시 대기·kill_cb 재호출 후 3회차에 정상 복사되어야 함."""
        from unittest.mock import patch
        from installer_gui import _copy_zip_member_with_retry

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            payload_zip = tmp_dir / "payload.zip"
            dest_file = tmp_dir / OVERLAY_EXE_NAME
            _create_dummy_payload(payload_zip)

            real_open = Path.open
            attempts = {"count": 0}
            kill_calls = []

            def _flaky_open(path_self, mode="r", *args, **kwargs):
                if path_self == dest_file and "w" in mode:
                    attempts["count"] += 1
                    if attempts["count"] <= 2:
                        raise PermissionError(13, "Permission denied", str(path_self))
                return real_open(path_self, mode, *args, **kwargs)

            with (
                zipfile.ZipFile(payload_zip, "r") as zf,
                patch.object(Path, "open", new=_flaky_open),
                patch("installer_gui.time.sleep") as mock_sleep,
            ):
                member = zf.getinfo(OVERLAY_EXE_NAME)
                _copy_zip_member_with_retry(
                    zf,
                    member,
                    dest_file,
                    max_retries=5,
                    delay_sec=0.1,
                    kill_cb=lambda: kill_calls.append(attempts["count"]),
                )

            self.assertEqual(attempts["count"], 3, "첫 2회 PermissionError 후 3회차에 성공해야 함")
            self.assertEqual(dest_file.read_bytes(), b"dummy-overlay-exe")
            self.assertGreaterEqual(len(kill_calls), 1, "1회차 실패 시 kill_cb가 재호출되어야 함")
            self.assertEqual(mock_sleep.call_count, 2)


class TestInstallerGUISmoke(unittest.TestCase):
    def test_installer_window_initializes_cleanly(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as tmp:
            dummy_zip = Path(tmp) / "payload.zip"
            _create_dummy_payload(dummy_zip)
            win = build_installer_window(payload_zip=dummy_zip)
            self.assertIn("POE2 가이드 설치 마법사", win.windowTitle())
            self.assertTrue(win.chk_mcp.isChecked())
            self.assertTrue(win.chk_shortcuts.isChecked())
            self.assertTrue(win.chk_launch.isChecked())
            self.assertEqual(win.progress_bar.value(), 0)
            win.close()
        app.processEvents()


if __name__ == "__main__":
    unittest.main(verbosity=2)


def test_installer_replaces_busy_mcp_without_killing_the_client(tmp_path, monkeypatch):
    from installer_gui import _copy_zip_member_with_retry
    dest = tmp_path / MCP_EXE_NAME
    dest.write_bytes(b"live server")
    archive = tmp_path / "test.zip"
    _create_dummy_payload(archive)
    original = Path.open
    def locked(path, mode="r", *args, **kwargs):
        if path == dest and "w" in mode and path.exists():
            raise PermissionError("in use")
        return original(path, mode, *args, **kwargs)
    monkeypatch.setattr(Path, "open", locked)
    with zipfile.ZipFile(archive, "r") as zf:
        _copy_zip_member_with_retry(zf, zf.getinfo(MCP_EXE_NAME), dest, max_retries=1)
    assert dest.read_bytes() == b"dummy-mcp-exe"
