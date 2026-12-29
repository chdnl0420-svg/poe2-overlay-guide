import hashlib
import io
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
from PySide6 import QtWidgets

from play_runtime import github_sync
from play_runtime import learning_page as lp


def _qt_app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_v11487_learning_page_hides_github_buttons_and_blocks_token_modal(tmp_path, monkeypatch):
    _qt_app()
    root = tmp_path / "training"
    root.mkdir(parents=True)
    page = lp.LearningPage(lambda: False, root)
    try:
        for attr in ("sync_connect_btn", "sync_upload_btn", "sync_download_btn", "_sync_state_pill", "_sync_status_label"):
            w = getattr(page, attr)
            assert w.parent() is page._hidden_controls
            assert not w.isVisible()

        monkeypatch.setattr(
            QtWidgets.QInputDialog,
            "getText",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("QInputDialog must never open")),
        )
        page._connect_github_sync()
        page._upload_recordings_clicked()
        page._download_models_clicked()

        calls = []
        monkeypatch.setattr(page, "_auto_sync_models_async", lambda *, force=False: calls.append(("models", force)))
        monkeypatch.setattr(page, "_upload_recordings_async", lambda *, auto=False: calls.append(("upload", auto)))
        page._startup_sync_async()
        page._scheduled_sync_models_async()
        assert ("models", True) in calls
        assert ("models", False) in calls
        assert calls.count(("upload", True)) == 2
    finally:
        page.shutdown()


def test_v11487_stop_recording_triggers_silent_upload_without_pytest_bypass(tmp_path, monkeypatch):
    _qt_app()
    root = tmp_path / "training"
    root.mkdir(parents=True)
    page = lp.LearningPage(lambda: False, root)
    try:
        uploads = []
        monkeypatch.setattr(page, "_upload_recordings_async", lambda *, auto=False: uploads.append(auto))
        monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
        page._job = "stop"
        page._recording = False
        page._done("", None)
        assert uploads == [True]
    finally:
        page.shutdown()


def test_v11487_zero_setup_gh_git_discovery_dpapi_cache_and_401_recovery(tmp_path, monkeypatch):
    monkeypatch.delenv("POE2_GITHUB_SYNC_TOKEN", raising=False)
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(github_sync.shutil, "which", lambda name: None)

    prog = tmp_path / "ProgramFiles"
    gh_exe = prog / "GitHub CLI" / "gh.exe"
    gh_exe.parent.mkdir(parents=True)
    gh_exe.write_bytes(b"gh")
    git_exe = prog / "Git" / "cmd" / "git.exe"
    git_exe.parent.mkdir(parents=True)
    git_exe.write_bytes(b"git")
    monkeypatch.setenv("ProgramFiles", str(prog))
    monkeypatch.setenv("ProgramFiles(x86)", str(tmp_path / "empty86"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "empty_local"))

    seen_cmds = []

    def fake_run_gh(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        if "-u" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout="ghp_owner_auto_token\n", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")

    monkeypatch.setattr(github_sync.subprocess, "run", fake_run_gh)
    auth_file = tmp_path / "github_sync_auth.dat"
    tok, src = github_sync.resolve_sync_token(auth_file)
    assert tok == "ghp_owner_auto_token" and src == "gh"
    assert any("-u" in c and "chdnl0420-svg" in c for c in seen_cmds)
    assert github_sync.load_sync_token_dpapi(auth_file) == "ghp_owner_auto_token"

    gh_exe.unlink()
    auth_file.unlink()
    git_calls = []

    def fake_run_git(cmd, **kwargs):
        git_calls.append((list(cmd), kwargs.get("env", {}), kwargs.get("input", "")))
        return subprocess.CompletedProcess(cmd, 0, stdout="protocol=https\nhost=github.com\npassword=ghp_git_cred_token\n", stderr="")

    monkeypatch.setattr(github_sync.subprocess, "run", fake_run_git)
    tok2, src2 = github_sync.resolve_sync_token(auth_file)
    assert tok2 == "ghp_git_cred_token" and src2 == "git"
    assert git_calls[0][1].get("GCM_INTERACTIVE") == "never"
    assert git_calls[0][1].get("GIT_TERMINAL_PROMPT") == "0"
    assert git_calls[0][1].get("GIT_ASKPASS") == ""
    assert git_calls[0][1].get("SSH_ASKPASS") == ""
    assert "-c" in git_calls[0][0] and "core.askPass=" in git_calls[0][0]
    assert "username=chdnl0420-svg" in git_calls[0][2]
    assert github_sync.load_sync_token_dpapi(auth_file) == "ghp_git_cred_token"

    github_sync.save_sync_token_dpapi("stale_expired_token", auth_file)
    monkeypatch.setenv("POE2_GITHUB_SYNC_TOKEN", "")
    monkeypatch.setattr(github_sync, "_gh_cli_token", lambda: "stale_gh_token")
    monkeypatch.setattr(github_sync, "_git_credential_token", lambda: "ghp_fresh_recovered")

    attempts = []

    def req_with_401(url, *, method="GET", token="", data=None, accept="", content_type=None, timeout=30.0, extra_headers=None, return_meta=False):
        attempts.append(token)
        if token in ("stale_expired_token", "stale_gh_token"):
            err = RuntimeError("GitHub HTTP 401: Bad credentials")
            err.http_code = 401
            err.headers = {}
            raise err
        return (304, b"", {}) if return_meta else (304, b"")

    monkeypatch.setattr(github_sync, "_request_bytes", req_with_401)
    res = github_sync.sync_latest_models(tmp_path / "training", auth_path=auth_file, force=True)
    assert attempts == ["stale_expired_token", "stale_gh_token", "ghp_fresh_recovered"]
    assert github_sync.load_sync_token_dpapi(auth_file) == "ghp_fresh_recovered"
    assert res["updated"] is False

    seen_upload_tokens = []
    sess = tmp_path / "training" / "sessions" / "sess1"
    (sess / "frames").mkdir(parents=True)
    (sess / "frames" / "frame_00000000.jpg").write_bytes(b"not_an_image_bytes")
    (sess / "manifest.jsonl").write_text("{}\n", encoding="utf-8")
    github_sync.save_sync_token_dpapi("stale_expired_token", auth_file)

    def req_upload_401(url, *, method="GET", token="", data=None, accept="", content_type=None, timeout=30.0, extra_headers=None, return_meta=False):
        seen_upload_tokens.append(token)
        if token in ("stale_expired_token", "stale_gh_token"):
            err = RuntimeError("GitHub HTTP 401: Bad credentials")
            err.http_code = 401
            err.headers = {}
            raise err
        if "/releases/tags/recordings-inbox" in url:
            return (200, json.dumps({"upload_url": "https://uploads.github.com/r/1/assets{?name}", "assets": []}).encode(), {})
        return (201, json.dumps({"id": 1}).encode(), {})

    monkeypatch.setattr(github_sync, "_request_bytes", req_upload_401)
    up_res = github_sync.upload_pending_recordings(tmp_path / "training", auth_path=auth_file)
    assert up_res["uploaded"] == 1
    assert seen_upload_tokens[0] == "stale_expired_token"
    assert "ghp_fresh_recovered" in seen_upload_tokens
