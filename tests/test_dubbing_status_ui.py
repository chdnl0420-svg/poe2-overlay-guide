from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6 import QtCore, QtWidgets

import build_release
import overlay_ui


MIDDLE_DOTS = ("\u00b7", "\u2022", "\u30fb")


class FakeDubbingEngine:
    def __init__(
        self,
        enabled: bool = False,
        api_key: str = "",
        on_status: Optional[Callable[[str], None]] = None,
        **kwargs: Any,
    ) -> None:
        self.enabled = bool(enabled)
        self.api_key = api_key
        self.on_status = on_status
        self.set_config_calls: List[tuple[bool, str]] = []
        self.test_speak_calls: List[tuple[str, str]] = []
        self.speak_dialogue_calls: List[tuple[str, str, str]] = []
        self.log_lines: List[str] = []
        self.stopped = False
        self.test_speak_return = True
        self.status_payload: Dict[str, Any] = {
            "provider": "idle",
            "reason": "",
            "cached": False,
            "cooldown_seconds": 0,
            "verified_free": False,
            "model": "",
        }

    def dubbing_status(self) -> Dict[str, Any]:
        return dict(self.status_payload)

    def set_config(self, enabled: bool, api_key: str = "") -> None:
        self.enabled = bool(enabled)
        self.api_key = api_key
        self.set_config_calls.append((bool(enabled), api_key))

    def stop(self) -> None:
        self.stopped = True

    def speak_dialogue(self, speaker: str, text: str, source: str = "npc_popup") -> bool:
        self.speak_dialogue_calls.append((speaker, text, source))
        return self.enabled

    def test_speak(self, text: str, speaker: str = "안내") -> bool:
        self.test_speak_calls.append((text, speaker))
        return self.test_speak_return

    def on_log_line(self, line: str) -> bool:
        self.log_lines.append(line)
        return False


class LegacyDubbingEngineWithoutStatus:
    def __init__(
        self,
        enabled: bool = False,
        on_status: Optional[Callable[[str], None]] = None,
        **kwargs: Any,
    ) -> None:
        self.enabled = bool(enabled)
        self.on_status = on_status
        self.stopped = False

    def set_config(self, enabled: bool, api_key: str = "") -> None:
        self.enabled = bool(enabled)

    def stop(self) -> None:
        self.stopped = True

    def speak_dialogue(self, speaker: str, text: str, source: str = "npc_popup") -> bool:
        return False

    def test_speak(self, text: str, speaker: str = "안내") -> bool:
        return True

    def on_log_line(self, line: str) -> bool:
        return False


@pytest.fixture(scope="module")
def qapp():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture
def isolated_overlay(qapp, monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "localappdata"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))

    def _block_io(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Network or subprocess must not be invoked from dubbing UI tests")

    monkeypatch.setattr(socket.socket, "connect", _block_io)
    monkeypatch.setattr(socket.socket, "connect_ex", _block_io)
    monkeypatch.setattr(socket, "create_connection", _block_io)
    monkeypatch.setattr(urllib.request, "urlopen", _block_io)
    monkeypatch.setattr(subprocess, "run", _block_io)
    monkeypatch.setattr(subprocess, "Popen", _block_io)

    created_windows: List[overlay_ui.Poe2OverlayWindow] = []

    class _StubLearningPage(QtWidgets.QWidget):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__()

        def is_recording(self) -> bool:
            return False

        def speed_line(self, line: str) -> None:
            return None

        def shutdown(self) -> None:
            return None

    class _StubPlayChat(QtWidgets.QWidget):
        decisionPending = QtCore.Signal(bool)

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__()
            self.recording_active = lambda: False

        def blocks_recording(self) -> bool:
            return False

    def _build(
        user_state: Optional[Dict[str, Any]] = None,
        engine_cls: Any = FakeDubbingEngine,
        initial_status: Optional[Dict[str, Any]] = None,
    ):
        state = {
            "guide_active": True,
            "dubbing_enabled": False,
            "ai_nav_enabled": True,
            "ai_nav_interval_sec": 45,
            "ai_nav_min_confidence_pct": 65,
            "ai_nav_arrival_delay_sec": 7,
        }
        if user_state:
            state.update(user_state)
        saved_states: List[Dict[str, Any]] = []
        created_engines: List[Any] = []

        def _engine_factory(*args: Any, **kwargs: Any) -> Any:
            eng = engine_cls(*args, **kwargs)
            if initial_status is not None and hasattr(eng, "status_payload"):
                eng.status_payload.update(initial_status)
            created_engines.append(eng)
            return eng

        fake_nav_engine = Mock()
        fake_nav_engine.get_search_target_text.return_value = "탐색 중"
        fake_nav_engine.get_next_call_status.return_value = ("대기", None)
        fake_nav_overlay = Mock()
        fake_stitcher = Mock()
        fake_stitcher.get_stats.return_value = {
            "target_dir": "NONE",
            "target_conf": 0.0,
            "zone_name": "테스트",
            "mode_label": "대기",
            "outline_pixels": 0,
            "subfloor_index": 0,
            "subfloor_count": 1,
        }
        fake_stitcher.analyze_open_directions.return_value = {
            "open_directions": [],
            "blocked_directions": [],
        }
        fake_stitcher.render_stitched_map_bgr.return_value = None

        monkeypatch.setattr(overlay_ui, "save_user_state", lambda s: saved_states.append(dict(s)))
        monkeypatch.setattr(overlay_ui.Poe2OverlayWindow, "_save_window_geometry", lambda self: None)

        with (
            patch.object(overlay_ui, "load_user_state", return_value=state),
            patch.object(overlay_ui, "KoreanDubbingEngine", side_effect=_engine_factory),
            patch.object(overlay_ui, "AiDirectionEngine", return_value=fake_nav_engine),
            patch.object(overlay_ui, "AiDirectionOverlay", return_value=fake_nav_overlay),
            patch.object(overlay_ui, "MinimapStitcher", return_value=fake_stitcher),
            patch.object(overlay_ui, "LearningPage", _StubLearningPage),
            patch.object(overlay_ui, "PlayChat", _StubPlayChat),
            patch.object(overlay_ui.Poe2OverlayWindow, "_init_timers", lambda self: None),
            patch.object(overlay_ui.Poe2OverlayWindow, "_init_log_connection", lambda self: None),
            patch.object(overlay_ui.Poe2OverlayWindow, "_setup_system_tray", lambda self: None),
            patch.object(overlay_ui.Poe2OverlayWindow, "_refresh_mcp_status", lambda self: None),
        ):
            win = overlay_ui.Poe2OverlayWindow()
            created_windows.append(win)
            qapp.processEvents()
            return win, created_engines[0], saved_states, fake_nav_engine, fake_nav_overlay

    yield _build

    for win in created_windows:
        win._quitting = True
        win.close()
    qapp.processEvents()


def _card_texts(win: overlay_ui.Poe2OverlayWindow) -> List[str]:
    card = win.chk_dubbing.parentWidget()
    assert card is not None
    texts: List[str] = []
    for widget in card.findChildren(QtWidgets.QWidget):
        if isinstance(widget, (QtWidgets.QLabel, QtWidgets.QCheckBox, QtWidgets.QPushButton)):
            texts.append(widget.text())
    return texts


def test_dubbing_card_initial_state_concise_no_middle_dots_no_false_verification(isolated_overlay):
    win, engine, _, _, _ = isolated_overlay(user_state={"dubbing_enabled": False})

    card = win.chk_dubbing.parentWidget()
    assert card is not None
    assert len(card.findChildren(QtWidgets.QCheckBox)) == 1
    assert len(card.findChildren(QtWidgets.QLineEdit)) == 0
    assert engine.api_key == ""
    assert not win.chk_dubbing.isChecked()

    all_texts = _card_texts(win)
    for text in all_texts:
        for dot in MIDDLE_DOTS:
            assert dot not in text, f"Middle dot found in dubbing card text: {text}"

    status_text = win.lbl_dub_status.text()
    assert "꺼짐" in status_text
    assert "무료 미확인" in status_text
    assert "무료 확인됨" not in status_text
    assert "Gemini 무료" not in status_text


def test_dubbing_status_displays_verified_gemini_free_and_cache(isolated_overlay, qapp):
    win, engine, _, _, _ = isolated_overlay(
        user_state={"dubbing_enabled": True},
        initial_status={
            "provider": "gemini_free",
            "reason": "ok",
            "cached": True,
            "cooldown_seconds": 0,
            "verified_free": True,
            "model": "gemini-2.5-flash-preview-tts",
        },
    )

    text = win.lbl_dub_status.text()
    assert "Gemini 무료" in text
    assert "무료 확인됨" in text
    assert "캐시" in text
    assert "초 대기" not in text
    for dot in MIDDLE_DOTS:
        assert dot not in text


def test_unverified_gemini_status_never_falsely_claims_verified_free(isolated_overlay, qapp):
    win, engine, _, _, _ = isolated_overlay(
        user_state={"dubbing_enabled": True},
        initial_status={
            "provider": "gemini_free",
            "reason": "unverified_free",
            "cached": False,
            "cooldown_seconds": 0,
            "verified_free": False,
            "model": "gemini-2.5-flash-preview-tts",
        },
    )

    text = win.lbl_dub_status.text()
    assert "무료 미확인" in text
    assert "무료 확인됨" not in text
    assert "Gemini 무료" not in text


def test_windows_fallback_shows_mapped_reason_and_cooldown_via_preserved_signal(isolated_overlay, qapp):
    win, engine, _, _, _ = isolated_overlay(user_state={"dubbing_enabled": True})

    engine.status_payload = {
        "provider": "windows",
        "reason": "rate_limited",
        "cached": False,
        "cooldown_seconds": 45,
        "verified_free": True,
        "model": "",
    }
    win.dubbing_status_changed.emit("rate_limited")
    qapp.processEvents()

    text = win.lbl_dub_status.text()
    assert "Windows" in text
    assert "무료 확인됨" in text
    assert "한도" in text
    assert "45초 대기" in text
    assert "캐시" not in text
    for dot in MIDDLE_DOTS:
        assert dot not in text


@pytest.mark.parametrize(
    "reason_code,expected_fragment",
    [
        ("no_api_key", "API 키"),
        ("paid_tier", "유료"),
        ("unverified_free", "무료"),
        ("network_error", "네트워크"),
        ("timeout", "시간 초과"),
        ("test_speak", "Windows"),
    ],
)
def test_strict_reason_code_mapping_produces_human_korean(
    isolated_overlay, qapp, reason_code: str, expected_fragment: str
):
    win, engine, _, _, _ = isolated_overlay(user_state={"dubbing_enabled": True})
    engine.status_payload = {
        "provider": "windows",
        "reason": reason_code,
        "cached": False,
        "cooldown_seconds": 0,
        "verified_free": False,
        "model": "",
    }
    win.dubbing_status_changed.emit(reason_code)
    qapp.processEvents()

    text = win.lbl_dub_status.text()
    assert "Windows" in text
    assert expected_fragment in text
    assert reason_code not in text


def test_secret_url_and_raw_error_never_leak_from_status_or_signal(isolated_overlay, qapp):
    win, engine, _, _, _ = isolated_overlay(user_state={"dubbing_enabled": True})
    secret_key = "AIzaSyFakeSecretKey9876543210ABC"
    secret_url = "https://example.invalid/v1beta/tts?key=" + secret_key
    raw_err = f"HTTPError 403 {secret_url} Traceback: Bearer sk-secret-token"

    engine.status_payload = {
        "provider": secret_url,
        "reason": raw_err,
        "cached": False,
        "cooldown_seconds": 0,
        "verified_free": "yes",
        "model": secret_url,
    }
    win.dubbing_status_changed.emit(f"⚠ {raw_err}")
    qapp.processEvents()

    text = win.lbl_dub_status.text()
    for forbidden in (secret_key, "https://", "example.invalid", "HTTPError", "Traceback", "Bearer", "sk-secret", "무료 확인됨"):
        assert forbidden not in text
    assert "무료 미확인" in text
    for dot in MIDDLE_DOTS:
        assert dot not in text


def test_toggle_preserves_enabled_setting_and_does_not_reset_navigation_options(isolated_overlay, qapp):
    win, engine, saved_states, fake_nav_engine, fake_nav_overlay = isolated_overlay(
        user_state={
            "dubbing_enabled": False,
            "ai_nav_enabled": True,
            "ai_nav_interval_sec": 45,
            "ai_nav_min_confidence_pct": 65,
            "ai_nav_arrival_delay_sec": 7,
        }
    )
    fake_nav_engine.reset_mock()
    fake_nav_overlay.reset_mock()

    win.chk_dubbing.setChecked(True)
    qapp.processEvents()

    assert win.dubbing_enabled is True
    assert saved_states[-1]["dubbing_enabled"] is True
    assert engine.set_config_calls[-1] == (True, "")
    fake_nav_engine.set_config.assert_not_called()
    fake_nav_overlay.set_min_confidence_pct.assert_not_called()
    assert win.ai_nav_enabled is True
    assert win.ai_nav_interval_sec == 45
    assert win.ai_nav_min_confidence_pct == 65
    assert win.ai_nav_arrival_delay_sec == 7

    win.chk_dubbing.setChecked(False)
    qapp.processEvents()

    assert win.dubbing_enabled is False
    assert saved_states[-1]["dubbing_enabled"] is False
    assert engine.set_config_calls[-1] == (False, "")
    assert engine.stopped is False
    fake_nav_engine.set_config.assert_not_called()
    fake_nav_overlay.set_min_confidence_pct.assert_not_called()

    win._quitting = True
    win.close()
    qapp.processEvents()
    assert engine.stopped is True


def test_existing_test_button_uses_freeform_windows_test_speak_and_handles_failure(isolated_overlay, qapp):
    win, engine, _, fake_nav_engine, fake_nav_overlay = isolated_overlay(
        user_state={"dubbing_enabled": False}
    )
    fake_nav_engine.reset_mock()
    fake_nav_overlay.reset_mock()

    win.btn_dub_test.click()
    qapp.processEvents()

    assert len(engine.test_speak_calls) == 1
    assert "클리어펠" in engine.test_speak_calls[0][0]
    fake_nav_engine.set_config.assert_not_called()
    fake_nav_overlay.set_min_confidence_pct.assert_not_called()

    engine.test_speak_return = False
    win.btn_dub_test.click()
    qapp.processEvents()
    text = win.lbl_dub_status.text()
    assert "실패" in text
    for dot in MIDDLE_DOTS:
        assert dot not in text


def test_legacy_engine_without_dubbing_status_still_renders_safely(isolated_overlay, qapp):
    win, _, _, _, _ = isolated_overlay(
        user_state={"dubbing_enabled": True},
        engine_cls=LegacyDubbingEngineWithoutStatus,
    )
    text = win.lbl_dub_status.text()
    assert "대기" in text
    assert "무료 미확인" in text
    assert "무료 확인됨" not in text


def test_build_release_packages_gemini_dubbing_modules_only_when_created(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "acts_zones.json").write_text("{}", encoding="utf-8")
    (tmp_path / "assets").mkdir()
    (tmp_path / "play_runtime").mkdir()
    (tmp_path / "quest_tracker_ocr.py").write_text("", encoding="utf-8")
    (tmp_path / "main.py").write_text("", encoding="utf-8")

    monkeypatch.setattr(build_release, "ROOT", tmp_path)
    monkeypatch.setattr(build_release, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(build_release, "ASSETS_DIR", tmp_path / "assets")
    monkeypatch.setattr(build_release, "APP_ICON_ICO", tmp_path / "assets" / "app_icon.ico")

    def _capture_cmd() -> List[str]:
        captured: List[List[str]] = []
        with patch.object(build_release, "_run", side_effect=lambda cmd, dry_run=False: captured.append(list(cmd))):
            build_release.build_overlay_exe(dry_run=True)
        return captured[0]

    def _flag_values(cmd: List[str], flag: str) -> List[str]:
        return [cmd[i + 1] for i in range(len(cmd) - 1) if cmd[i] == flag]

    cmd_without = _capture_cmd()
    hidden_without = _flag_values(cmd_without, "--hidden-import")
    assert "gemini_free_tier" not in hidden_without
    assert "gemini_dubbing" not in hidden_without

    (tmp_path / "gemini_free_tier.py").write_text("import ssl, urllib.request\n", encoding="utf-8")
    cmd_partial = _capture_cmd()
    hidden_partial = _flag_values(cmd_partial, "--hidden-import")
    assert "gemini_free_tier" in hidden_partial
    assert "gemini_dubbing" not in hidden_partial
    assert "ssl" in hidden_partial
    assert "urllib.request" in hidden_partial

    (tmp_path / "gemini_dubbing.py").write_text("import wave, http.client, certifi\n", encoding="utf-8")
    cmd_both = _capture_cmd()
    hidden_both = _flag_values(cmd_both, "--hidden-import")
    collect_data = _flag_values(cmd_both, "--collect-data")
    add_data = _flag_values(cmd_both, "--add-data")
    assert "gemini_free_tier" in hidden_both
    assert "gemini_dubbing" in hidden_both
    assert "wave" in hidden_both
    assert "http.client" in hidden_both
    assert "certifi" in hidden_both
    assert "certifi" in collect_data
    for entry in add_data:
        low = entry.lower()
        assert "dub_cache" not in low
        assert "user_state" not in low
        assert ".env" not in low


def test_build_release_rejects_symlink_gemini_modules_and_excludes_secrets_state_cache(tmp_path, monkeypatch):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "acts_zones.json").write_text("{}", encoding="utf-8")
    (tmp_path / "data" / "user_state.json").write_text('{"secret":"nope"}', encoding="utf-8")
    (tmp_path / "data" / ".env").write_text("API_KEY=secret", encoding="utf-8")
    (tmp_path / "data" / "dub_cache").mkdir()
    (tmp_path / "data" / "dub_cache" / "sample.wav").write_bytes(b"RIFF")
    (tmp_path / "assets").mkdir()
    (tmp_path / "play_runtime").mkdir()
    (tmp_path / "quest_tracker_ocr.py").write_text("", encoding="utf-8")
    (tmp_path / "main.py").write_text("", encoding="utf-8")
    (tmp_path / "version.json").write_text('{"version":"1.1.226","release_notes":"ok"}', encoding="utf-8")

    monkeypatch.setattr(build_release, "ROOT", tmp_path)
    monkeypatch.setattr(build_release, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(build_release, "ASSETS_DIR", tmp_path / "assets")
    monkeypatch.setattr(build_release, "APP_ICON_ICO", tmp_path / "assets" / "app_icon.ico")
    monkeypatch.setattr(build_release, "VERSION_FILE", tmp_path / "version.json")

    overlay_exe = tmp_path / "Poe2GuideOverlay.exe"
    mcp_exe = tmp_path / "Poe2GuideMCP.exe"
    overlay_exe.write_bytes(b"exe1")
    mcp_exe.write_bytes(b"exe2")
    out_zip = tmp_path / "payload.zip"

    build_release.create_payload_zip(overlay_exe, mcp_exe, out_zip, dry_run=False)
    with zipfile.ZipFile(out_zip, "r") as zf:
        names = set(zf.namelist())
    assert "data/acts_zones.json" in names
    assert "data/user_state.json" not in names
    assert "data/.env" not in names
    assert "data/dub_cache/sample.wav" not in names

    bad_target = tmp_path / "gemini_free_tier.py"
    orig_is_symlink = Path.is_symlink

    def _fake_is_symlink(self: Path) -> bool:
        if self == bad_target:
            return True
        return orig_is_symlink(self)

    monkeypatch.setattr(Path, "is_symlink", _fake_is_symlink)
    with pytest.raises(ValueError, match="Unsafe bundle path"):
        build_release.build_overlay_exe(dry_run=True)


def test_version_json_is_1_1_226_with_required_release_notes():
    data = json.loads((Path(__file__).resolve().parent.parent / "version.json").read_text(encoding="utf-8"))
    assert data["version"] == "1.1.226"
    notes = str(data.get("release_notes", ""))
    assert notes
    assert "Gemini" in notes
    assert "더빙" in notes
    assert "1.1.224" in notes
    assert "1.1.225" in notes
    assert "보관함" in notes
    for dot in MIDDLE_DOTS:
        assert dot not in notes
