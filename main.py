"""POE2 데드아이 아이스샷 실시간 가이드 오버레이 진입점."""
from __future__ import annotations

import atexit
import ctypes
from ctypes import wintypes
from datetime import datetime
import faulthandler
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import Any, Callable, Optional, Tuple
from xml.sax.saxutils import escape as _xml_escape
from PySide6 import QtCore, QtWidgets

from overlay_ui import Poe2OverlayWindow, load_app_icon

SINGLE_INSTANCE_MUTEX_NAME = "Local\\Poe2GuideOverlaySingleInstance"
_ERROR_ALREADY_EXISTS = 183
_STARTUP_LOG_MAX_BYTES = 262144
_FAULT_LOG_HANDLE: Any = None
_LAUNCHER_TASK_NAME = "POE2GuideOverlayLauncher"


def _overlay_state_dir() -> Path:
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        return Path(local_app) / "POE2GuideOverlay"
    return Path.home()


def _clean_exit_marker_path(state_dir: Optional[Path] = None, pid: Optional[int] = None) -> Path:
    target_pid = int(os.getpid() if pid is None else pid)
    return (state_dir or _overlay_state_dir()) / f"clean_exit_{target_pid}.marker"


def _update_restart_marker_path(state_dir: Optional[Path] = None, pid: Optional[int] = None) -> Path:
    target_pid = int(os.getpid() if pid is None else pid)
    return (state_dir or _overlay_state_dir()) / f"update_restart_{target_pid}.marker"


def _crash_history_path(state_dir: Optional[Path] = None) -> Path:
    return (state_dir or _overlay_state_dir()) / "crash_restarts.json"


def _write_lifecycle_marker(path: Path, pid: Optional[int] = None) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        marker_pid = int(os.getpid() if pid is None else pid)
        path.write_text(f"{marker_pid} {int(time.time())}", encoding="utf-8")
    except OSError:
        pass


def write_named_lifecycle_marker(
    kind_or_filename: str,
    state_dir: Optional[Path] = None,
    pid: Optional[int] = None,
) -> None:
    name = str(kind_or_filename or "").strip()
    if name == "clean_exit.marker":
        _write_lifecycle_marker(_clean_exit_marker_path(state_dir, pid=pid), pid=pid)
    elif name == "update_restart.marker":
        _write_lifecycle_marker(_update_restart_marker_path(state_dir, pid=pid), pid=pid)


def _clear_lifecycle_markers(state_dir: Optional[Path] = None, pid: Optional[int] = None) -> None:
    base = state_dir or _overlay_state_dir()
    for p in (_clean_exit_marker_path(base, pid=pid), _update_restart_marker_path(base, pid=pid)):
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass
    now = time.time()
    for pattern in ("clean_exit_*.marker", "update_restart_*.marker"):
        try:
            for stale in base.glob(pattern):
                if now - stale.stat().st_mtime > 86400:
                    stale.unlink(missing_ok=True)
        except OSError:
            pass


def _clear_crash_history(state_dir: Optional[Path] = None) -> None:
    try:
        _crash_history_path(state_dir).unlink(missing_ok=True)
    except OSError:
        pass


def _record_crash_restart_allowed(
    state_dir: Optional[Path] = None,
    *,
    max_restarts: int = 3,
    window_sec: float = 600.0,
    now_fn: Optional[Callable[[], float]] = None,
) -> bool:
    import json

    now = float((now_fn or time.time)())
    hist_path = _crash_history_path(state_dir)
    recent: list[float] = []
    if hist_path.is_file():
        try:
            loaded = json.loads(hist_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                recent = [
                    float(ts)
                    for ts in loaded
                    if isinstance(ts, (int, float)) and (now - window_sec) <= float(ts) <= (now + 60.0)
                ]
        except (OSError, ValueError, TypeError):
            recent = []
    if len(recent) >= int(max_restarts):
        return False
    recent.append(now)
    try:
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        hist_path.write_text(json.dumps(recent), encoding="utf-8")
    except OSError:
        pass
    return True


def should_restart_after_exit(
    exit_code: Optional[int],
    state_dir: Optional[Path] = None,
    parent_pid: Optional[int] = None,
) -> bool:
    clean_p = _clean_exit_marker_path(state_dir, pid=parent_pid)
    update_p = _update_restart_marker_path(state_dir, pid=parent_pid)
    has_clean = False
    has_update = False
    for p, flag_kind in ((clean_p, "clean"), (update_p, "update")):
        if p.is_file():
            matched = True
            if parent_pid is not None:
                try:
                    head = p.read_text(encoding="utf-8").strip().split()
                    if head and int(head[0]) != int(parent_pid):
                        matched = False
                except (OSError, ValueError):
                    matched = False
            if matched:
                if flag_kind == "clean":
                    has_clean = True
                else:
                    has_update = True
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
    if has_clean or exit_code == 0:
        _clear_crash_history(state_dir)
        return False
    if has_update:
        return False
    if exit_code is None:
        return False
    return True


def _clean_child_env() -> dict:
    try:
        import updater
        return updater._clean_pyinstaller_env()
    except Exception:
        return dict(os.environ)


def ensure_elevated_launcher_task(
    exe_path: Path,
    *,
    task_name: str = _LAUNCHER_TASK_NAME,
    runner: Optional[Callable[..., Any]] = None,
) -> bool:
    if sys.platform != "win32" and runner is None:
        return False
    exe_resolved = Path(exe_path).resolve()
    if runner is None and not exe_resolved.is_file():
        return False
    target = str(exe_resolved)
    run_fn = runner or subprocess.run
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    try:
        q = run_fn(
            ["schtasks", "/Query", "/TN", task_name, "/XML"],
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=creationflags,
        )
        if getattr(q, "returncode", 1) == 0 and target.lower() in str(getattr(q, "stdout", "") or "").lower():
            return True
    except Exception:
        pass
    xml_body = (
        '<?xml version="1.0" encoding="UTF-16"?>'
        '<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">'
        "<Principals><Principal id=\"Author\">"
        "<LogonType>InteractiveToken</LogonType>"
        "<RunLevel>HighestAvailable</RunLevel>"
        "</Principal></Principals>"
        "<Settings>"
        "<MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>"
        "<DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>"
        "<StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>"
        "<ExecutionTimeLimit>PT0S</ExecutionTimeLimit>"
        "<AllowHardTerminate>true</AllowHardTerminate>"
        "<Enabled>true</Enabled>"
        "</Settings>"
        "<Actions Context=\"Author\"><Exec>"
        f"<Command>{_xml_escape(target)}</Command>"
        f"<WorkingDirectory>{_xml_escape(str(Path(target).parent))}</WorkingDirectory>"
        "</Exec></Actions></Task>"
    )
    xml_dir: Optional[str] = None
    if sys.platform == "win32" and _is_process_elevated():
        win_temp = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Temp"
        if win_temp.is_dir():
            xml_dir = str(win_temp)
    fd, raw_xml = tempfile.mkstemp(prefix="poe2_task_", suffix=".xml", dir=xml_dir)
    xml_path = Path(raw_xml)
    try:
        with os.fdopen(fd, "w", encoding="utf-16") as fh:
            fh.write(xml_body)
        c = run_fn(
            ["schtasks", "/Create", "/TN", task_name, "/XML", str(xml_path), "/F"],
            capture_output=True,
            text=True,
            timeout=8,
            creationflags=creationflags,
        )
        return getattr(c, "returncode", 1) == 0
    except Exception:
        return False
    finally:
        try:
            xml_path.unlink(missing_ok=True)
        except OSError:
            pass


def _wait_process_exit(pid: int) -> Optional[int]:
    if sys.platform == "win32":
        SYNCHRONIZE = 0x00100000
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        INFINITE = 0xFFFFFFFF
        k32 = ctypes.windll.kernel32
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        k32.WaitForSingleObject.restype = wintypes.DWORD
        k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k32.GetExitCodeProcess.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
        h_proc = k32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if h_proc:
            try:
                wait_res = int(k32.WaitForSingleObject(h_proc, INFINITE))
                if wait_res != 0:
                    return None
                code = wintypes.DWORD(0)
                if k32.GetExitCodeProcess(h_proc, ctypes.byref(code)):
                    if int(code.value) == 259:
                        return None
                    return int(code.value)
                return None
            finally:
                k32.CloseHandle(h_proc)
    try:
        import psutil
        proc = psutil.Process(int(pid))
        return proc.wait()
    except Exception:
        return None


def _run_watchdog(
    parent_pid: int,
    exe_path: Path,
    *,
    state_dir: Optional[Path] = None,
    wait_fn: Optional[Callable[[int], Optional[int]]] = None,
    spawn_fn: Optional[Callable[..., Any]] = None,
    restart_delay_sec: float = 2.0,
    max_restarts: int = 3,
    window_sec: float = 600.0,
    now_fn: Optional[Callable[[], float]] = None,
) -> bool:
    waiter = wait_fn or _wait_process_exit
    exit_code = waiter(int(parent_pid))
    if not should_restart_after_exit(exit_code, state_dir=state_dir, parent_pid=int(parent_pid)):
        _append_startup_log(f"watchdog_exit_clean parent_pid={parent_pid} exit_code={exit_code}")
        return False
    if not _record_crash_restart_allowed(
        state_dir=state_dir,
        max_restarts=max_restarts,
        window_sec=window_sec,
        now_fn=now_fn,
    ):
        _append_startup_log(f"watchdog_restart_limit_reached parent_pid={parent_pid} exit_code={exit_code}")
        return False
    _append_startup_log(f"watchdog_crash_detected parent_pid={parent_pid} exit_code={exit_code} restarting=True")
    if restart_delay_sec > 0:
        time.sleep(float(restart_delay_sec))
    launcher = spawn_fn or subprocess.Popen
    flags = getattr(subprocess, "DETACHED_PROCESS", 0x00000008) | getattr(
        subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200
    )
    try:
        launcher(
            [str(exe_path), "--crash-restarted"],
            cwd=str(Path(exe_path).parent),
            env=_clean_child_env(),
            close_fds=True,
            creationflags=flags,
        )
        return True
    except Exception as exc:
        _append_startup_log(f"watchdog_relaunch_failed err={exc}")
        return False


def _spawn_watchdog(parent_pid: int, exe_path: Path) -> None:
    try:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200
        )
        subprocess.Popen(
            [str(exe_path), "--watchdog-pid", str(int(parent_pid))],
            cwd=str(Path(exe_path).parent),
            env=_clean_child_env(),
            close_fds=True,
            creationflags=creationflags,
        )
    except Exception as exc:
        _append_startup_log(f"watchdog_spawn_failed err={exc}")


def _startup_log_path() -> Path:
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        return Path(local_app) / "POE2GuideOverlay" / "startup.log"
    return Path.home() / ".poe2_guide_startup.log"


def _startup_fault_log_path() -> Path:
    return _startup_log_path().with_name("startup_fault.log")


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
            fh.flush()
    except Exception:
        pass


def _enable_startup_fault_handler() -> None:
    global _FAULT_LOG_HANDLE
    try:
        fault_path = _startup_fault_log_path()
        fault_path.parent.mkdir(parents=True, exist_ok=True)
        if fault_path.exists() and fault_path.stat().st_size > _STARTUP_LOG_MAX_BYTES:
            try:
                tail = fault_path.read_text(encoding="utf-8", errors="replace")[-32768:]
                fault_path.write_text(tail, encoding="utf-8")
            except OSError:
                pass
        _FAULT_LOG_HANDLE = fault_path.open("a", encoding="utf-8")
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _FAULT_LOG_HANDLE.write(f"\n=== [{stamp}][pid={os.getpid()}] session ===\n")
        _FAULT_LOG_HANDLE.flush()
        faulthandler.enable(file=_FAULT_LOG_HANDLE, all_threads=True)
    except Exception:
        pass


def _install_qt_message_logger() -> None:
    try:
        def _qt_handler(mode, _context, message) -> None:
            if mode in (
                QtCore.QtMsgType.QtCriticalMsg,
                QtCore.QtMsgType.QtFatalMsg,
            ):
                _append_startup_log(f"qt_msg mode={mode} msg={message}")

        QtCore.qInstallMessageHandler(_qt_handler)
    except Exception:
        pass


def _is_process_elevated() -> bool:
    if sys.platform != "win32":
        return False
    try:
        fn = ctypes.windll.shell32.IsUserAnAdmin
        fn.restype = wintypes.BOOL
        return bool(fn())
    except Exception:
        return False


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
        user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
        user32.GetWindowTextLengthW.restype = ctypes.c_int
        user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
        user32.GetWindowTextW.restype = ctypes.c_int
        user32.ShowWindow.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.ShowWindow.restype = wintypes.BOOL
        user32.SetForegroundWindow.argtypes = [wintypes.HWND]
        user32.SetForegroundWindow.restype = wintypes.BOOL
        found_hwnds = []

        @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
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
            fn = ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID
            fn.argtypes = [wintypes.LPCWSTR]
            fn.restype = ctypes.c_long
            fn(app_id)
        except Exception:
            pass


def main() -> int:
    argv = list(sys.argv[1:])
    if "--watchdog-pid" in argv:
        _enable_startup_fault_handler()
        idx = argv.index("--watchdog-pid")
        if idx + 1 < len(argv):
            try:
                target_pid = int(argv[idx + 1])
            except ValueError:
                return 2
            _run_watchdog(target_pid, Path(sys.executable).resolve())
            return 0
        return 2
    crash_restarted = "--crash-restarted" in argv
    _enable_startup_fault_handler()
    atexit.register(lambda: _append_startup_log("atexit_reached"))
    elevated = _is_process_elevated()
    _append_startup_log(
        f"start executable={sys.executable} cwd={os.getcwd()} elevated={elevated} crash_restarted={crash_restarted}"
    )
    mutex_handle, already_running = acquire_single_instance_mutex()
    _append_startup_log(f"step=mutex already_running={already_running}")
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
    _clear_lifecycle_markers()
    try:
        _set_windows_app_id("POE2Guide.OverlayController.102")
        _append_startup_log("step=app_id_ok")
        _install_qt_message_logger()
        app = QtWidgets.QApplication(sys.argv)
        _append_startup_log("step=qapp_ok")
        app.setQuitOnLastWindowClosed(False)
        app.setWindowIcon(load_app_icon())
        _append_startup_log("step=window_init_begin")
        window = Poe2OverlayWindow()
        _append_startup_log("step=window_init_ok")
        window.show()
        _append_startup_log("step=window_show_ok")
        window.apply_native_icon()
        _append_startup_log("step=apply_icon_ok")
        if elevated and getattr(sys, "frozen", False) and not os.environ.get("PYTEST_CURRENT_TEST"):
            exe_resolved = Path(sys.executable).resolve()
            threading.Thread(
                target=ensure_elevated_launcher_task,
                args=(exe_resolved,),
                daemon=True,
                name="task-scheduler-register",
            ).start()
            _spawn_watchdog(os.getpid(), exe_resolved)
        play_resumed = window.learning_page.resume_vision_play_after_crash(
            crash_restarted=crash_restarted,
        )
        rec_resumed = window.learning_page.resume_on_launch(play_resumed)
        if play_resumed or rec_resumed:
            window.switch_page(window.stack.indexOf(window.learning_page))
        _append_startup_log(
            f"window_ready visible={window.isVisible()} play_resumed={play_resumed}"
        )
        rc = app.exec()
        _write_lifecycle_marker(_clean_exit_marker_path())
        _append_startup_log(f"exit_clean rc={rc}")
        return rc
    except BaseException as exc:
        _append_startup_log(
            f"startup_exception type={type(exc).__name__}:\n" + traceback.format_exc()
        )
        if isinstance(exc, SystemExit):
            return int(exc.code) if isinstance(exc.code, int) else 1
        return 1
    finally:
        release_single_instance_mutex(mutex_handle)


if __name__ == "__main__":
    raise SystemExit(main())
