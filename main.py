"""POE2 데드아이 아이스샷 실시간 가이드 오버레이 진입점."""
from __future__ import annotations

import ctypes
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
import traceback
from typing import Optional, Tuple
from PySide6 import QtWidgets

from overlay_ui import Poe2OverlayWindow, load_app_icon

SINGLE_INSTANCE_MUTEX_NAME = "Local\\Poe2GuideOverlaySingleInstance"
_ERROR_ALREADY_EXISTS = 183
_STARTUP_LOG_MAX_BYTES = 262144


def _startup_log_path() -> Path:
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        return Path(local_app) / "POE2GuideOverlay" / "startup.log"
    return Path.home() / ".poe2_guide_startup.log"


def _append_startup_log(message: str) -> None:
    try:
        log_path = _startup_log_path()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if log_path.exists() and log_path.stat().st_size > _STARTUP_LOG_MAX_BYTES:
            try:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-32768:]
                log_path.write_text(tail, encoding="utf-8")
            except OSError:
                pass
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(f"[{stamp}][pid={os.getpid()}] {message}\n")
    except Exception:
        pass


def _has_other_overlay_process() -> bool:
    """현재 프로세스(및 PyInstaller 부트로더 부모) 외에 실행 중인 Poe2GuideOverlay.exe가 있는지 확인."""
    if sys.platform != "win32":
        return False
    try:
        my_pids = {os.getpid(), os.getppid()}
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        proc = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq Poe2GuideOverlay.exe", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            timeout=3,
            creationflags=creationflags,
        )
        for line in (proc.stdout or "").splitlines():
            parts = [p.strip().strip('"') for p in line.split(",")]
            if len(parts) >= 2 and parts[0].lower() == "poe2guideoverlay.exe":
                try:
                    pid = int(parts[1])
                except ValueError:
                    continue
                if pid not in my_pids:
                    return True
        return False
    except Exception:
        return True


def acquire_single_instance_mutex(
    mutex_name: str = SINGLE_INSTANCE_MUTEX_NAME,
) -> Tuple[Optional[int], bool]:
    """Windows Named Mutex로 단일 인스턴스를 잠급니다. (handle, already_running) 반환."""
    if sys.platform != "win32":
        return None, False
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p]
        kernel32.CreateMutexW.restype = ctypes.c_void_p
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_bool

        handle = kernel32.CreateMutexW(None, False, mutex_name)
        last_err = ctypes.get_last_error()
        if last_err == _ERROR_ALREADY_EXISTS:
            if handle:
                kernel32.CloseHandle(handle)
            return None, True
        return (int(handle) if handle else None), False
    except Exception:
        return None, False


def release_single_instance_mutex(handle: Optional[int]) -> None:
    """획득한 단일 인스턴스 뮤텍스 핸들을 해제합니다."""
    if not handle or sys.platform != "win32":
        return
    try:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_bool
        kernel32.CloseHandle(ctypes.c_void_p(int(handle)))
    except Exception:
        pass


def focus_existing_controller_window(title_prefix: str = "POE2 가이드 컨트롤러") -> bool:
    """이미 실행 중인 'POE2 가이드 컨트롤러' 창을 찾아 복원하고 전면 활성화합니다."""
    if sys.platform != "win32":
        return False
    try:
        user32 = ctypes.windll.user32
        found_hwnds = []

        @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
        def _enum_cb(hwnd: int, _lparam: int) -> bool:
            length = user32.GetWindowTextLengthW(hwnd)
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                if title_prefix in buf.value:
                    found_hwnds.append(hwnd)
                    return False
            return True

        user32.EnumWindows(_enum_cb, 0)
        if not found_hwnds:
            return False
        hwnd = found_hwnds[0]
        user32.ShowWindow(hwnd, 9)  # SW_RESTORE
        user32.SetForegroundWindow(hwnd)
        return True
    except Exception:
        return False


def _set_windows_app_id(app_id: str) -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
        except Exception:
            pass


def main() -> int:
    _append_startup_log(f"start executable={sys.executable} cwd={os.getcwd()}")
    mutex_handle, already_running = acquire_single_instance_mutex()
    if already_running:
        focused = focus_existing_controller_window()
        if focused or _has_other_overlay_process():
            _append_startup_log(
                f"exit_duplicate_instance focused={focused}"
            )
            return 0
        _append_startup_log(
            "stale_mutex_detected_without_overlay_process continuing_startup"
        )
    try:
        _set_windows_app_id("POE2Guide.OverlayController.102")
        app = QtWidgets.QApplication(sys.argv)
        app.setQuitOnLastWindowClosed(False)
        app.setWindowIcon(load_app_icon())
        window = Poe2OverlayWindow()
        window.show()
        window.apply_native_icon()
        play_resumed = window.play_chat.resume_on_launch()
        if window.learning_page.resume_on_launch(play_resumed):
            window.switch_page(window.stack.indexOf(window.learning_page))
        elif play_resumed:
            window.switch_page(window.stack.indexOf(window.play_chat))
        _append_startup_log(
            f"window_ready visible={window.isVisible()} play_resumed={play_resumed}"
        )
        rc = app.exec()
        _append_startup_log(f"exit_clean rc={rc}")
        return rc
    except Exception:
        _append_startup_log("startup_exception:\n" + traceback.format_exc())
        return 1
    finally:
        release_single_instance_mutex(mutex_handle)


if __name__ == "__main__":
    if "--play-bot" in sys.argv:
        from play_runtime.poe2_local_reflex_bot import main as run_bot
        run_bot()
        raise SystemExit(0)
    if "--play-overlay" in sys.argv:
        from play_runtime.poe2_monster_debug_overlay import main as run_overlay
        run_overlay()
        raise SystemExit(0)
    raise SystemExit(main())
