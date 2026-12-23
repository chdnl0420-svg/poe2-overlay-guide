from pathlib import Path
import tempfile

import pytest

_LEGACY_FAKE_HWND_VISION_TESTS = frozenset({
    "test_vision_startup.py",
    "test_vision_session.py",
    "test_vision_session_history.py",
    "test_vision_esc_only.py",
    "test_vision_opportunity_session.py",
    "test_vision_recovery.py",
    "test_vision_click_walk_independent.py",
    "test_vision_dispatch_reasons.py",
    "test_vision_live_training.py",
    "test_vision_ranged.py",
})

_STATIC_FRAME_LEGACY_VISION_TESTS = frozenset({
    "test_vision_esc_only.py",
})


@pytest.fixture(autouse=True)
def _scoped_legacy_vision_liveness_probe(request, monkeypatch):
    test_file = Path(str(request.node.path)).name
    if test_file not in _LEGACY_FAKE_HWND_VISION_TESTS:
        return
    from play_runtime import vision_session as session
    from play_runtime.vision_liveness import LivenessConfig, Win32ProbeResult

    def _mock_win32_probe(hwnd, pid, process_create_time=None):
        if type(hwnd) is not int or hwnd <= 0 or type(pid) is not int or pid <= 0:
            return Win32ProbeResult(False, False, None, "invalid_target")
        return Win32ProbeResult(True, True, False, "")

    orig_build_liveness = session._build_liveness
    static_frame_harness = test_file in _STATIC_FRAME_LEGACY_VISION_TESTS
    fallback_missing_log = Path(tempfile.gettempdir()) / "__poe2_test_missing_client_log__.txt"

    def _wrapped_build_liveness(*, root=None, controller=None, config=None, log_path=None, win32_probe=None):
        eff_probe = win32_probe if win32_probe is not None else _mock_win32_probe
        eff_config = (
            LivenessConfig(frozen_screen_sec=3600.0, no_frame_timeout_sec=3600.0)
            if (static_frame_harness and config is None)
            else config
        )
        eff_log = (
            log_path
            if log_path is not None
            else (Path(root) / "__missing_test_client__.txt" if root is not None else fallback_missing_log)
        )
        return orig_build_liveness(
            root=root,
            controller=controller,
            config=eff_config,
            log_path=eff_log,
            win32_probe=eff_probe,
        )

    monkeypatch.setattr(session, "_build_liveness", _wrapped_build_liveness)
