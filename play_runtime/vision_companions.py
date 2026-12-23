import ctypes as c
import hashlib
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import io
import json
import logging
import math
import os
from pathlib import Path, PureWindowsPath
import re
import secrets
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
from time import monotonic, time
from typing import Callable

_logger = logging.getLogger(__name__)

_MAX_CPU_THREADS = 4
_DEFAULT_WORKER_TIMEOUT = 180.0
_MIN_CUDA_FREE_BYTES = 2 * 1024 * 1024 * 1024
_MIN_CUDA_FREE_RATIO = 0.35
_MAX_GPU_UTIL_PERCENT = 25
_GPU_MUTEX_NAME = "Local\\Poe2GuideCompanionGpuJob"
_STATE_FILE = "companion_state.json"
_STATE_SCHEMA = 2
_RUN_LOCK = threading.Lock()
_UI_ECONOMY_FILE = "vision_ui_economy_weights.json"
_UI_ECONOMY_POINTS_PER_EXALTED = 1000
_UI_ECONOMY_MAX_ABS_POINTS = 100_000
_UI_ECONOMY_MAX_ABS_TOTAL = 1_000_000
_UI_ECONOMY_MAX_ENTRIES = 16384
_UI_ECONOMY_MAX_FILE_BYTES = 4 * 1024 * 1024
_SHA256_LOWER_RE = re.compile(r"[0-9a-f]{64}")

COMPANION_TASKS = (
    dict(
        key="ui",
        label="UI",
        script="vision_ui_exam.py",
        subdir="ui",
        reports=("summary.json", "report.json"),
        timeout=180.0,
    ),
    dict(
        key="navigation",
        label="이동",
        script="vision_nav_exam.py",
        subdir="navigation",
        reports=("evaluation.json", "report.json"),
        timeout=240.0,
    ),
    dict(
        key="quest",
        label="퀘스트",
        script="vision_quest_exam.py",
        subdir="quest",
        reports=("report.json", "summary.json"),
        timeout=120.0,
    ),
)

OPTIONAL_COMPANION_TASKS = (
    dict(
        key="town",
        label="마을",
        script="vision_town_exam.py",
        subdir="town",
        reports=("evaluation.json",),
        artifact="inference.json",
        timeout=180.0,
        optional=True,
    ),
    dict(
        key="activity",
        label="활동",
        script="vision_activity_exam.py",
        subdir="activity",
        reports=("evaluation.json",),
        artifact="model.pt",
        timeout=240.0,
        optional=True,
    ),
)

ALL_COMPANION_TASKS = COMPANION_TASKS + OPTIONAL_COMPANION_TASKS

_COMPANION_PACKAGE_NAME = "play_runtime"
_ALLOWED_COMPANION_SCRIPTS = frozenset(
    Path(task["script"]).stem for task in ALL_COMPANION_TASKS
)
_ALLOWED_PLAY_RUNTIME_MODULES = frozenset({
    *_ALLOWED_COMPANION_SCRIPTS,
    "vision_companions",
    "vision_exam",
    "vision_exam_v2",
    "vision_policy",
    "vision_bridge",
    "vision_reward_guard",
    "poe2_quest_goal_matcher",
    "panels",
})
_ALLOWED_ROOT_MODULES = frozenset({
    "quest_tracker_ocr",
})
_FOREIGN_PY_DLL_RE = re.compile(r"^python(\d)(\d+)\.dll$", re.IGNORECASE)

_ACTIVITY_SOURCE_GROUPS = (
    "sessions",
    "ui_recordings",
    "activity_recordings",
    "town_recordings",
)
_JPEG_SOF_MARKERS = frozenset((
    0xC0, 0xC1, 0xC2, 0xC3,
    0xC5, 0xC6, 0xC7,
    0xC9, 0xCA, 0xCB,
    0xCD, 0xCE, 0xCF,
))
_JPEG_STANDALONE_MARKERS = frozenset((0x01, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8))
_MAX_JPEG_CHECK_BYTES = 64 * 1024 * 1024
_MAX_MANIFEST_SCAN_LINES = 512
_MAX_MANIFEST_SCAN_BYTES = 16 * 1024 * 1024
_ACTIVITY_MAX_WORKER_TIMEOUT = 3600.0
_ACTIVITY_EST_BYTES_PER_FRAME = 150.0
_ACTIVITY_SECONDS_PER_FRAME = 0.015
_ACTIVITY_MIN_FRAMES_FOR_SCALING = 1000.0
_ACTIVITY_STAGE_LABELS = {
    "import_media": "활동 보조 시험 준비 중 (영상 모듈 불러오기)",
    "import_torch": "활동 보조 시험 준비 중 (학습 엔진 불러오기)",
    "module_start": "활동 보조 시험 실행 중 (자료 분석 및 학습 대기)",
}

_INSUFFICIENT_MARKERS = (
    "need at least",
    "insufficient",
    "no training recordings",
    "no valid",
    "missing sessions directory",
    "no non-overlapping",
)

_GAME_PROCESS_NAMES = (
    "pathofexile_kg.exe",
    "pathofexile.exe",
    "pathofexilesteam.exe",
    "pathofexile2.exe",
    "pathofexile2_x64.exe",
)

_CUDA_ERROR_MARKERS = (
    "cuda",
    "cudnn",
    "cublas",
    "curand",
    "cusolver",
    "cusparse",
    "nvrtc",
    "out of memory",
    "device-side assert",
    "illegal memory access",
    "no kernel image",
)


def _local_app_data() -> Path | None:
    raw = os.environ.get("LOCALAPPDATA")
    return Path(raw) if raw else None


def _base() -> Path:
    local = _local_app_data()
    if local is None:
        raise RuntimeError("LOCALAPPDATA unavailable")
    return local / "Poe2Guide"


def _experiments_base() -> Path:
    local = _local_app_data()
    if local is None:
        raise RuntimeError("LOCALAPPDATA unavailable")
    return local / "Poe2GuideExperiments" / "ui-navigation"


def _python() -> Path:
    return _base() / "detector-lab/.venv/Scripts/pythonw.exe"


def _packages_dir() -> Path:
    return _base() / "vision-policy/packages"


def _script_dir() -> Path:
    return (
        Path(sys._MEIPASS) / "play_runtime"
        if hasattr(sys, "_MEIPASS")
        else Path(__file__).resolve().parent
    )


def _cpu_thread_limit() -> int:
    count = os.cpu_count() or 2
    if count <= 2:
        return 1
    return max(1, min(_MAX_CPU_THREADS, count // 2))


def _cuda_env_disabled() -> bool:
    if os.environ.get("POE2_COMPANION_DEVICE", "").strip().lower() == "cpu":
        return True
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is not None and vis.strip().lower() in ("", "-1", "none"):
        return True
    return False


def _task_device(task_key: str, requested: str) -> str:
    req = str(requested or "auto").strip().lower()
    if req == "cpu" or _cuda_env_disabled():
        return "cpu"
    if req == "auto":
        return "auto" if task_key == "navigation" else "cpu"
    if req.startswith("cuda"):
        return req
    return "cpu"


def _is_reserved_name(name: str) -> bool:
    checker = getattr(os.path, "isreserved", None)
    if callable(checker):
        return bool(checker(name))
    return PureWindowsPath(name).is_reserved()


def _safe_child(parent: Path, name: str) -> Path:
    if (
        not isinstance(name, str)
        or not name
        or name in (".", "..")
        or name.endswith((" ", "."))
        or any(ch in name for ch in '/\\:<>"|?*\0')
        or _is_reserved_name(name)
    ):
        raise ValueError("Unsafe companion path")
    path = parent / name
    try:
        info = path.lstat()
    except FileNotFoundError:
        return path
    if (
        stat.S_ISLNK(info.st_mode)
        or getattr(info, "st_file_attributes", 0) & 1024
        or path.resolve(strict=True) != path.resolve(strict=False)
        or not (
            stat.S_ISDIR(info.st_mode)
            or (stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
        )
    ):
        raise ValueError("Redirected or shared companion path")
    return path


def _file_sha256(path: Path) -> str | None:
    try:
        info = path.lstat()
        if (
            stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & 1024
            or not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_size <= 0
        ):
            return None
        if path.resolve(strict=True) != path.resolve(strict=False):
            return None
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def is_default_training_root(root: Path) -> bool:
    local = _local_app_data()
    if local is None:
        return False
    try:
        expected = (local / "Poe2Guide" / "training").resolve(strict=False)
        actual = Path(root).resolve(strict=False)
        return actual == expected
    except OSError:
        return False


def output_root(root: Path, out_root: Path | None = None) -> Path:
    if out_root is not None:
        return Path(out_root)
    if is_default_training_root(root):
        return _experiments_base()
    return Path(root) / "vision_companions"


def available() -> bool:
    local = _local_app_data()
    if sys.platform != "win32" or local is None:
        return False
    base = local / "Poe2Guide"
    return (
        (base / "detector-lab/.venv/Scripts/pythonw.exe").is_file()
        and (_script_dir() / "vision_companions.py").is_file()
        and (base / "detector-lab/.venv/Lib/site-packages/torch/__init__.py").is_file()
        and (base / "vision-policy/packages/torchvision/__init__.py").is_file()
    )


def _environment(folder: Path) -> dict[str, str]:
    env = {
        k: os.environ[k]
        for k in (
            "SystemRoot",
            "TEMP",
            "TMP",
            "USERPROFILE",
            "USERNAME",
            "LOCALAPPDATA",
            "APPDATA",
            "ProgramData",
            "CUDA_VISIBLE_DEVICES",
            "POE2_COMPANION_DEVICE",
        )
        if k in os.environ
    }
    sys_root = env.get("SystemRoot")
    if sys_root:
        system32 = Path(sys_root) / "System32"
        ps_dir = system32 / "WindowsPowerShell" / "v1.0"
        env["PATH"] = f"{system32};{ps_dir}"
    threads = str(_cpu_thread_limit())
    env.update(
        TORCH_HOME=str(folder / "torch"),
        TORCHINDUCTOR_CACHE_DIR=str(folder / "torchinductor"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS=threads,
        MKL_NUM_THREADS=threads,
        OPENBLAS_NUM_THREADS=threads,
        NUMEXPR_NUM_THREADS=threads,
        PYTHONIOENCODING="utf-8",
    )
    return env


def _elevated() -> bool:
    from ctypes import wintypes as w

    api = c.WinDLL("advapi32", use_last_error=True)
    token = w.HANDLE()
    if not api.OpenProcessToken(w.HANDLE(-1), 8, c.byref(token)):
        raise c.WinError(c.get_last_error())
    try:
        value = w.DWORD()
        if not api.GetTokenInformation(
            token, 20, c.byref(value), c.sizeof(value), c.byref(w.DWORD())
        ):
            raise c.WinError(c.get_last_error())
        return bool(value.value or c.windll.shell32.IsUserAnAdmin())
    finally:
        c.windll.kernel32.CloseHandle(token)


def _desktop_application(com):
    from win32com.client import VARIANT, Dispatch
    from win32com.shell import shell

    windows = Dispatch("Shell.Application").Windows()
    hwnd = VARIANT(com.VT_BYREF | com.VT_I4, 0)
    dispatch = windows._oleobj_
    find = dispatch.GetIDsOfNames("FindWindowSW")
    desktop = dispatch.Invoke(
        find,
        0,
        com.DISPATCH_METHOD,
        True,
        VARIANT(com.VT_BYREF | com.VT_VARIANT, 0),
        VARIANT(com.VT_BYREF | com.VT_VARIANT, com.Empty),
        8,
        hwnd,
        1,
    )
    if isinstance(desktop, tuple):
        desktop = desktop[0]
    if not desktop:
        raise RuntimeError("Desktop unavailable")
    desktop = Dispatch(desktop)
    try:
        provider = desktop._oleobj_.QueryInterface(com.IID_IServiceProvider)
        top = com.MakeIID("{4C96BE40-915C-11CF-99D3-00AA004AE837}")
        browser = provider.QueryService(top, shell.IID_IShellBrowser)
        view = browser.QueryActiveShellView()
        background = view.GetItemObject(0, com.IID_IDispatch)
        return Dispatch(background).Application
    except (AttributeError, TypeError, com.com_error):
        return desktop.Document.Application


def _desktop_execute(exe: str, params: str, cwd: str) -> None:
    import pythoncom

    pythoncom.CoInitializeEx(pythoncom.COINIT_APARTMENTTHREADED)
    try:
        app = _desktop_application(pythoncom)
        try:
            app.ShellExecute(exe, params, cwd, "open", 0)
        finally:
            del app
    finally:
        pythoncom.CoUninitialize()


def _job():
    kernel = c.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = c.c_void_p
    job = c.c_void_p(kernel.CreateJobObjectW(None, None))
    if not job.value:
        raise c.WinError(c.get_last_error())
    info = c.create_string_buffer(144)
    struct.pack_into("I", info, 16, 0x2000)
    if not kernel.SetInformationJobObject(job, 9, info, len(info)):
        code = c.get_last_error()
        kernel.CloseHandle(job)
        raise c.WinError(code)
    return job


def _launch(args: list[str], env: dict[str, str]):
    elevated = _elevated()
    exe = _python()
    if not exe.is_absolute():
        raise ValueError("Absolute worker path required")
    full_args = ["-I", "-B", "-X", "utf8", *args]
    if elevated:
        _desktop_execute(str(exe), subprocess.list2cmdline(full_args), str(_base()))
        return None
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) | 0x4000
    return subprocess.Popen(
        [str(exe), *full_args],
        cwd=_base(),
        env=env,
        creationflags=flags,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def _watch_cancel(sock) -> None:
    try:
        while True:
            op = sock.recv(1)
            if not op or op == b"X":
                break
    except OSError:
        pass
    os._exit(1)


def _is_game_running() -> bool:
    if sys.platform != "win32":
        return True
    try:
        from ctypes import wintypes as w

        user32 = c.windll.user32
        user32.FindWindowW.restype = w.HWND
        if user32.FindWindowW("POEWindowClass", None) or user32.FindWindowW(None, "Path of Exile 2"):
            return True

        class _ProcessEntry32W(c.Structure):
            _fields_ = [
                ("dwSize", w.DWORD),
                ("cntUsage", w.DWORD),
                ("th32ProcessID", w.DWORD),
                ("th32DefaultHeapID", c.c_void_p),
                ("th32ModuleID", w.DWORD),
                ("cntThreads", w.DWORD),
                ("th32ParentProcessID", w.DWORD),
                ("pcPriClassBase", w.LONG),
                ("dwFlags", w.DWORD),
                ("szExeFile", c.c_wchar * 260),
            ]

        kernel = c.WinDLL("kernel32", use_last_error=True)
        kernel.CreateToolhelp32Snapshot.restype = w.HANDLE
        snap = kernel.CreateToolhelp32Snapshot(0x00000002, 0)
        if not snap or snap == w.HANDLE(-1).value:
            return True
        try:
            entry = _ProcessEntry32W()
            entry.dwSize = c.sizeof(_ProcessEntry32W)
            ok = kernel.Process32FirstW(snap, c.byref(entry))
            while ok:
                if entry.szExeFile.lower() in _GAME_PROCESS_NAMES:
                    return True
                ok = kernel.Process32NextW(snap, c.byref(entry))
        finally:
            kernel.CloseHandle(snap)
        return False
    except Exception:
        return True


def _query_nvml_idle(device_index: int = 0) -> bool | None:
    if sys.platform != "win32":
        return None
    sys_root = os.environ.get("SystemRoot")
    candidates = []
    if sys_root:
        candidates.append(str(Path(sys_root) / "System32" / "nvml.dll"))
    candidates.append("nvml.dll")
    nvml = None
    for path in candidates:
        try:
            nvml = c.WinDLL(path)
            break
        except OSError:
            continue
    if nvml is None:
        return None
    try:
        if nvml.nvmlInit_v2() != 0:
            return False
    except Exception:
        return False
    try:
        handle = c.c_void_p()
        if nvml.nvmlDeviceGetHandleByIndex_v2(int(device_index), c.byref(handle)) != 0:
            return False

        class _NvmlUtilization(c.Structure):
            _fields_ = [("gpu", c.c_uint), ("memory", c.c_uint)]

        util = _NvmlUtilization()
        if nvml.nvmlDeviceGetUtilizationRates(handle, c.byref(util)) != 0:
            return False
        if util.gpu > _MAX_GPU_UTIL_PERCENT:
            return False

        class _NvmlProcessInfoV2(c.Structure):
            _fields_ = [
                ("pid", c.c_uint),
                ("usedGpuMemory", c.c_ulonglong),
                ("gpuInstanceId", c.c_uint),
                ("computeInstanceId", c.c_uint),
            ]

        class _NvmlProcessInfoV1(c.Structure):
            _fields_ = [
                ("pid", c.c_uint),
                ("usedGpuMemory", c.c_ulonglong),
            ]

        query_specs = (
            ("nvmlDeviceGetComputeRunningProcesses_v3", _NvmlProcessInfoV2),
            ("nvmlDeviceGetComputeRunningProcesses_v2", _NvmlProcessInfoV2),
            ("nvmlDeviceGetComputeRunningProcesses", _NvmlProcessInfoV1),
        )
        my_pid = os.getpid()
        for fn_name, struct_cls in query_specs:
            fn = getattr(nvml, fn_name, None)
            if fn is None:
                continue
            count = c.c_uint(0)
            rc = fn(handle, c.byref(count), None)
            if rc == 0 and count.value == 0:
                return True
            if rc == 7 and count.value > 0:
                buf = (struct_cls * count.value)()
                rc2 = fn(handle, c.byref(count), buf)
                if rc2 != 0:
                    return False
                for i in range(count.value):
                    if buf[i].pid != my_pid:
                        return False
                return True
            return False
        return False
    except Exception:
        return False
    finally:
        try:
            nvml.nvmlShutdown()
        except Exception:
            pass


def _query_nvidia_smi_idle(device_index: int = 0) -> bool:
    if sys.platform != "win32":
        return False
    sys_root = os.environ.get("SystemRoot")
    if not sys_root:
        return False
    exe = Path(sys_root) / "System32" / "nvidia-smi.exe"
    if not exe.is_file():
        return False
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    try:
        res_util = subprocess.run(
            [str(exe), f"--id={int(device_index)}", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2.0,
            creationflags=flags,
            check=False,
        )
        if res_util.returncode != 0:
            return False
        lines = [ln.strip() for ln in res_util.stdout.splitlines() if ln.strip()]
        if not lines:
            return False
        util_val = int(lines[0].split(",")[0].strip())
        if util_val > _MAX_GPU_UTIL_PERCENT:
            return False

        res_apps = subprocess.run(
            [str(exe), f"--id={int(device_index)}", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=2.0,
            creationflags=flags,
            check=False,
        )
        if res_apps.returncode != 0:
            return False
        my_pid = str(os.getpid())
        for ln in res_apps.stdout.splitlines():
            tok = ln.strip()
            if tok and tok != my_pid:
                return False
        return True
    except Exception:
        return False


def _query_gpu_idle(device_index: int = 0) -> bool:
    nvml_result = _query_nvml_idle(device_index)
    if nvml_result is not None:
        return nvml_result
    return _query_nvidia_smi_idle(device_index)


def _acquire_gpu_mutex():
    if sys.platform != "win32":
        return None
    try:
        kernel = c.WinDLL("kernel32", use_last_error=True)
        kernel.CreateMutexW.restype = c.c_void_p
        handle = c.c_void_p(kernel.CreateMutexW(None, False, _GPU_MUTEX_NAME))
        if not handle.value:
            return None
        wait = kernel.WaitForSingleObject(handle, 0)
        if wait in (0, 0x80):
            return handle
        kernel.CloseHandle(handle)
        return None
    except Exception:
        return None


def _release_gpu_mutex(handle) -> None:
    if handle is None or sys.platform != "win32":
        return
    try:
        kernel = c.WinDLL("kernel32", use_last_error=True)
        kernel.ReleaseMutex(handle)
        kernel.CloseHandle(handle)
    except Exception:
        pass


def _select_worker_device(requested_device: str, script_stem: str, torch_mod) -> tuple[str, object | None]:
    req = str(requested_device or "cpu").strip().lower()
    if req == "cpu" or _cuda_env_disabled():
        return "cpu", None
    if req == "auto" and script_stem != "vision_nav_exam":
        return "cpu", None
    if req != "auto" and not req.startswith("cuda"):
        return "cpu", None
    dev_idx = 0
    if ":" in req:
        try:
            dev_idx = int(req.split(":", 1)[1])
        except ValueError:
            return "cpu", None
        if dev_idx < 0:
            return "cpu", None
    if torch_mod is None or _is_game_running():
        return "cpu", None
    try:
        idle = _query_gpu_idle(dev_idx) if dev_idx else _query_gpu_idle()
    except TypeError:
        idle = _query_gpu_idle()
    if not idle:
        return "cpu", None
    gpu_lock = _acquire_gpu_mutex()
    if gpu_lock is None:
        return "cpu", None
    try:
        if not torch_mod.cuda.is_available():
            _release_gpu_mutex(gpu_lock)
            return "cpu", None
        free_bytes, total_bytes = torch_mod.cuda.mem_get_info(dev_idx)
        if free_bytes < _MIN_CUDA_FREE_BYTES:
            _release_gpu_mutex(gpu_lock)
            return "cpu", None
        if total_bytes > 0 and (free_bytes / float(total_bytes)) < _MIN_CUDA_FREE_RATIO:
            _release_gpu_mutex(gpu_lock)
            return "cpu", None
        return ("cuda" if req == "auto" else req), gpu_lock
    except Exception:
        _release_gpu_mutex(gpu_lock)
        return "cpu", None


def _is_cuda_failure(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    if "outofmemory" in name or "cuda" in name or "cudnn" in name:
        return True
    msg = str(exc).lower()
    return any(marker in msg for marker in _CUDA_ERROR_MARKERS)


_WORKER_DIAG_FILE = "worker_diag.json"
_WORKER_DIAG_MAX_EVENTS = 8
_WORKER_DIAG_MAX_BYTES = 64 * 1024
_MAX_STAGE_FRAMES = 32
_CONSERVATIVE_CPU_MODE = "conservative_cpu"
_STAGE_ORDER = {
    "launch": 0,
    "handshake": 1,
    "env_setup": 2,
    "isolated": 3,
    "import_media": 4,
    "import_torch": 5,
    "device_select": 6,
    "module_start": 7,
    "module_done": 8,
}
_PRE_WORK_STAGES = frozenset((
    "launch",
    "handshake",
    "env_setup",
    "isolated",
    "import_media",
    "import_torch",
    "device_select",
))
_STAGE_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_DISCONNECT_WINERRORS = frozenset((10053, 10054))
_DISCONNECT_ERRNOS = frozenset((32, 104, 10053, 10054))


class _NullTextStream(io.TextIOBase):
    encoding = "utf-8"

    def writable(self) -> bool:
        return True

    def isatty(self) -> bool:
        return False

    def write(self, s: str) -> int:
        return len(str(s))

    def flush(self) -> None:
        return None


def _init_worker_stdio() -> None:
    out_stream = _NullTextStream()
    err_stream = _NullTextStream()
    sys.stdout = out_stream
    sys.stderr = err_stream
    if sys.stdin is None:
        sys.stdin = io.StringIO("")
    if getattr(sys, "__stdout__", None) is None:
        sys.__stdout__ = out_stream
    if getattr(sys, "__stderr__", None) is None:
        sys.__stderr__ = err_stream


def _worker_environment(
    folder: Path,
    *,
    device: str = "cpu",
    conservative_cpu: bool = False,
) -> dict[str, str]:
    env = _environment(folder)
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["OMP_WAIT_POLICY"] = "PASSIVE"
    req_device = str(device or "cpu").strip().lower()
    if conservative_cpu or req_device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["POE2_COMPANION_DEVICE"] = "cpu"
    if conservative_cpu:
        env.update(
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
            TORCH_DISABLE_ADDR2LINE="1",
        )
    return env


def _attempt_id_from_nonce(nonce_bytes: bytes) -> str:
    return hashlib.sha256(nonce_bytes).hexdigest()[:16]


def _sanitize_stage(stage: object) -> str:
    if isinstance(stage, str) and _STAGE_NAME_RE.fullmatch(stage):
        return stage
    return "unknown"


def _sanitize_device_label(device: object) -> str:
    raw = str(device or "cpu").strip().lower()
    if raw in ("cpu", "auto", "cuda"):
        return raw
    if raw.startswith("cuda:") and raw[5:].isdigit():
        return raw
    return "cpu"


def _format_exit_code(code: int | None) -> str | None:
    if code is None or isinstance(code, bool):
        return None
    val = int(code) & 0xFFFFFFFF
    if val >= 0x80000000:
        return f"0x{val:08x}"
    return str(val)


def _is_safe_dir_path(path: Path) -> bool:
    try:
        current = Path(path)
        while True:
            if os.path.lexists(current):
                info = current.lstat()
                if (
                    stat.S_ISLNK(info.st_mode)
                    or getattr(info, "st_file_attributes", 0) & 1024
                    or not stat.S_ISDIR(info.st_mode)
                    or current.resolve(strict=True) != current.resolve(strict=False)
                ):
                    return False
                break
            parent = current.parent
            if parent == current:
                return False
            current = parent
        return True
    except OSError:
        return False


def _read_worker_diag(task_out: Path) -> dict | None:
    if not _is_safe_dir_path(task_out) or not task_out.is_dir():
        return None
    try:
        path = _safe_child(task_out, _WORKER_DIAG_FILE)
    except ValueError:
        return None
    return _read_json_safe(path, max_bytes=_WORKER_DIAG_MAX_BYTES)


def _write_worker_stage_marker(
    task_out: Path,
    attempt_id: str,
    stage: str,
    *,
    mode: str,
    device: str,
) -> None:
    if not _is_safe_dir_path(task_out):
        return
    clean_stage = _sanitize_stage(stage)
    clean_mode = _CONSERVATIVE_CPU_MODE if mode == _CONSERVATIVE_CPU_MODE else "normal"
    clean_device = _sanitize_device_label(device)
    try:
        prev = _read_worker_diag(task_out)
        events = []
        if isinstance(prev, dict) and isinstance(prev.get("events"), list):
            events = [e for e in prev["events"] if isinstance(e, dict)][-_WORKER_DIAG_MAX_EVENTS:]
        payload = {
            "schema": 1,
            "last_attempt_id": str(attempt_id)[:32],
            "stage": clean_stage,
            "work_started": clean_stage not in _PRE_WORK_STAGES,
            "mode": clean_mode,
            "device": clean_device,
            "updated_at": time(),
            "events": events,
        }
        _write_json_atomic(_safe_child(task_out, _WORKER_DIAG_FILE), payload)
    except (OSError, ValueError, TypeError):
        return


def _append_worker_diag_event(task_out: Path, event: dict) -> None:
    if not _is_safe_dir_path(task_out):
        return
    try:
        prev = _read_worker_diag(task_out)
        events = []
        if isinstance(prev, dict) and isinstance(prev.get("events"), list):
            events = [e for e in prev["events"] if isinstance(e, dict)]
        events.append(dict(event))
        events = events[-_WORKER_DIAG_MAX_EVENTS:]
        stage = _sanitize_stage(event.get("stage"))
        payload = {
            "schema": 1,
            "last_attempt_id": str(event.get("attempt_id", ""))[:32],
            "stage": stage,
            "work_started": bool(event.get("work_started", stage not in _PRE_WORK_STAGES)),
            "mode": _CONSERVATIVE_CPU_MODE if event.get("mode") == _CONSERVATIVE_CPU_MODE else "normal",
            "device": _sanitize_device_label(event.get("device")),
            "updated_at": time(),
            "events": events,
        }
        _write_json_atomic(_safe_child(task_out, _WORKER_DIAG_FILE), payload)
    except (OSError, ValueError, TypeError):
        return


def _is_transport_disconnect(exc: BaseException) -> bool:
    if isinstance(exc, (InterruptedError, TimeoutError)):
        return False
    if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, EOFError)):
        return True
    if isinstance(exc, OSError):
        winerr = getattr(exc, "winerror", None)
        if winerr in _DISCONNECT_WINERRORS:
            return True
        if exc.errno in _DISCONNECT_ERRNOS:
            return True
    return False


class _WorkerCrashError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        stage: str,
        work_started: bool,
        error_kind: str,
        winerror: int | None = None,
        exit_code: int | None = None,
        retryable: bool = False,
        attempt_id: str | None = None,
    ):
        super().__init__(message)
        self.stage = _sanitize_stage(stage)
        self.work_started = bool(work_started)
        self.error_kind = str(error_kind or "RuntimeError")
        self.winerror = winerror
        self.exit_code = exit_code
        self.retryable = bool(retryable)
        self.attempt_id = attempt_id


def _format_failure_detail(error_kind: str, winerror: int | None, exit_code: int | None) -> str:
    parts = []
    if winerror is not None:
        parts.append(f"winerror={int(winerror)}")
    else:
        parts.append(str(error_kind or "disconnect"))
    formatted_code = _format_exit_code(exit_code)
    if formatted_code is not None:
        parts.append(f"exit={formatted_code}")
    return ", ".join(parts)


def _format_worker_failure(
    stage: str,
    error_kind: str,
    winerror: int | None,
    exit_code: int | None,
    *,
    initial: dict | None = None,
) -> str:
    detail = _format_failure_detail(error_kind, winerror, exit_code)
    if initial is None:
        return f"companion worker failed at stage={stage} ({detail})"
    init_detail = _format_failure_detail(
        str(initial.get("error_kind") or "disconnect"),
        initial.get("winerror"),
        initial.get("raw_exit_code"),
    )
    return (
        f"companion worker failed at stage={stage} ({detail}) "
        f"after conservative CPU retry (initial stage={initial['stage']}, {init_detail})"
    )


def _merge_sidecar_stage(
    task_out: Path,
    attempt_id: str | None,
    stage: str,
    work_started: bool,
) -> tuple[str, bool]:
    eff_stage = _sanitize_stage(stage)
    eff_started = bool(work_started) or (eff_stage not in _PRE_WORK_STAGES)
    if attempt_id:
        diag = _read_worker_diag(task_out)
        if isinstance(diag, dict) and diag.get("last_attempt_id") == attempt_id:
            sidecar_stage = _sanitize_stage(diag.get("stage"))
            if diag.get("work_started") is True or sidecar_stage not in _PRE_WORK_STAGES:
                eff_stage = sidecar_stage if sidecar_stage != "unknown" else "module_start"
                eff_started = True
            elif _STAGE_ORDER.get(sidecar_stage, -1) > _STAGE_ORDER.get(eff_stage, -1):
                eff_stage = sidecar_stage
    return eff_stage, eff_started


def _norm_path_key(path: Path) -> str:
    try:
        resolved = path.resolve(strict=False)
    except OSError:
        resolved = path
    return os.path.normcase(str(resolved))


def _is_mei_or_foreign_python_dir(path: Path) -> bool:
    try:
        resolved = path.resolve(strict=False)
    except OSError:
        return False
    if (
        resolved.name.casefold().startswith("_mei")
        or resolved.parent.name.casefold().startswith("_mei")
    ):
        return True
    if not resolved.is_dir():
        return False
    current_dll = f"python{sys.version_info.major}{sys.version_info.minor}.dll".casefold()
    try:
        with os.scandir(resolved) as entries:
            for entry in entries:
                name_low = entry.name.casefold()
                if _FOREIGN_PY_DLL_RE.fullmatch(name_low) and name_low != current_dll:
                    return True
    except OSError:
        return False
    return False


def _safe_pure_py_file(parent: Path, filename: str) -> Path | None:
    if not isinstance(filename, str) or not filename.lower().endswith(".py"):
        return None
    try:
        parent_resolved = parent.resolve(strict=True)
        if not _is_safe_dir_path(parent_resolved):
            return None
        candidate = _safe_child(parent_resolved, filename)
        if not os.path.lexists(candidate):
            return None
        info = candidate.lstat()
        if (
            stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & 1024
            or not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
        ):
            return None
        resolved = candidate.resolve(strict=True)
        if resolved != candidate.resolve(strict=False) or resolved.parent != parent_resolved:
            return None
        return resolved
    except (OSError, ValueError):
        return None


def _validate_companion_script_path(raw_path: Path) -> Path:
    try:
        resolved = Path(raw_path).resolve(strict=True)
    except OSError as exc:
        raise FileNotFoundError("Companion script missing") from exc
    if resolved.suffix.lower() != ".py" or resolved.stem not in _ALLOWED_COMPANION_SCRIPTS:
        raise PermissionError("Untrusted companion script")
    safe = _safe_pure_py_file(resolved.parent, resolved.name)
    if safe is None:
        raise PermissionError("Untrusted companion script")
    return safe


class _PureSourceFileLoader(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname: str):
        source_path = self.get_filename(fullname)
        source_bytes = self.get_data(source_path)
        return self.source_to_code(source_bytes, source_path)


class _AllowlistPackageLoader(importlib.abc.Loader):
    def create_module(self, spec):
        return None

    def exec_module(self, module):
        return None


class _CompanionAllowlistFinder(importlib.abc.MetaPathFinder):
    def __init__(
        self,
        package_dir: Path,
        bundle_root: Path,
        *,
        allowed_package_modules: frozenset[str] = _ALLOWED_PLAY_RUNTIME_MODULES,
        allowed_root_modules: frozenset[str] = _ALLOWED_ROOT_MODULES,
    ):
        self.package_dir = package_dir.resolve(strict=True)
        self.bundle_root = bundle_root.resolve(strict=True)
        self.allowed_package_modules = frozenset(allowed_package_modules)
        self.allowed_root_modules = frozenset(allowed_root_modules)

    def find_spec(self, fullname: str, path=None, target=None):
        if fullname == _COMPANION_PACKAGE_NAME:
            init_candidate = self.package_dir / "__init__.py"
            if os.path.lexists(init_candidate):
                init_py = _safe_pure_py_file(self.package_dir, "__init__.py")
                if init_py is None:
                    return None
                loader = _PureSourceFileLoader(fullname, str(init_py))
                spec = importlib.machinery.ModuleSpec(
                    fullname,
                    loader,
                    origin=str(init_py),
                    is_package=True,
                )
                spec.has_location = True
                spec.submodule_search_locations = []
                return spec
            spec = importlib.machinery.ModuleSpec(
                fullname,
                _AllowlistPackageLoader(),
                is_package=True,
            )
            spec.submodule_search_locations = []
            return spec

        prefix = f"{_COMPANION_PACKAGE_NAME}."
        if fullname.startswith(prefix):
            sub = fullname[len(prefix):]
            if not sub or "." in sub or sub not in self.allowed_package_modules:
                return None
            mod_file = _safe_pure_py_file(self.package_dir, f"{sub}.py")
            if mod_file is None:
                return None
            loader = _PureSourceFileLoader(fullname, str(mod_file))
            return importlib.util.spec_from_file_location(
                fullname,
                str(mod_file),
                loader=loader,
            )

        if "." not in fullname and fullname in self.allowed_root_modules:
            mod_file = _safe_pure_py_file(self.bundle_root, f"{fullname}.py")
            if mod_file is None:
                return None
            loader = _PureSourceFileLoader(fullname, str(mod_file))
            return importlib.util.spec_from_file_location(
                fullname,
                str(mod_file),
                loader=loader,
            )

        return None


def _sanitize_worker_sys_path(
    package_dir: Path,
    bundle_root: Path,
    packages_dir: Path,
) -> None:
    forbidden_keys = {
        _norm_path_key(package_dir),
        _norm_path_key(bundle_root),
    }
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        forbidden_keys.add(_norm_path_key(Path(meipass)))

    cleaned: list[str] = []
    seen_keys: set[str] = set()
    removed_entries: set[str] = {str(package_dir), str(bundle_root)}
    for entry in list(sys.path):
        if not isinstance(entry, str) or not entry.strip() or entry.strip() in (".", "./", ".\\"):
            removed_entries.add(str(entry))
            continue
        entry_path = Path(entry)
        key = _norm_path_key(entry_path)
        if key in forbidden_keys or _is_mei_or_foreign_python_dir(entry_path):
            removed_entries.add(entry)
            continue
        if key not in seen_keys:
            seen_keys.add(key)
            cleaned.append(entry)

    packages_key = _norm_path_key(packages_dir)
    if (
        packages_key not in forbidden_keys
        and not _is_mei_or_foreign_python_dir(packages_dir)
        and packages_key not in seen_keys
    ):
        cleaned.append(str(packages_dir))

    sys.path[:] = cleaned
    for cache_key in list(sys.path_importer_cache):
        if not isinstance(cache_key, str):
            continue
        if cache_key in removed_entries or not cache_key.strip():
            sys.path_importer_cache.pop(cache_key, None)
            continue
        cpath = Path(cache_key)
        if _norm_path_key(cpath) in forbidden_keys or _is_mei_or_foreign_python_dir(cpath):
            sys.path_importer_cache.pop(cache_key, None)


def _install_worker_import_runtime(
    script_path: Path,
    packages_dir: Path,
) -> _CompanionAllowlistFinder:
    safe_script = _validate_companion_script_path(script_path)
    package_dir = safe_script.parent.resolve(strict=True)
    bundle_root = package_dir.parent.resolve(strict=True)
    _sanitize_worker_sys_path(package_dir, bundle_root, packages_dir)
    finder = _CompanionAllowlistFinder(package_dir, bundle_root)
    sys.meta_path[:] = [
        item for item in sys.meta_path if not isinstance(item, _CompanionAllowlistFinder)
    ]
    sys.meta_path.insert(0, finder)
    importlib.invalidate_caches()
    return finder


def _uninstall_worker_import_runtime(finder: _CompanionAllowlistFinder | None) -> None:
    if finder is None:
        return
    sys.meta_path[:] = [item for item in sys.meta_path if item is not finder]
    importlib.invalidate_caches()


def _import_preload_module(name: str):
    try:
        return __import__(name)
    except ModuleNotFoundError:
        return None
    except AttributeError:
        if not hasattr(sys.flags, "ignore_environment"):
            return None
        raise


def _preload_worker_libraries(
    conservative_cpu: bool,
    emit_stage: Callable[[str], None],
):
    emit_stage("import_media")
    cv2_mod = _import_preload_module("cv2")
    if cv2_mod is not None and conservative_cpu:
        set_cv_threads = getattr(cv2_mod, "setNumThreads", None)
        if callable(set_cv_threads):
            try:
                set_cv_threads(1)
            except Exception:
                pass
    _import_preload_module("numpy")

    emit_stage("import_torch")
    torch_mod = _import_preload_module("torch")
    if torch_mod is not None:
        set_threads = getattr(torch_mod, "set_num_threads", None)
        if callable(set_threads):
            try:
                set_threads(1 if conservative_cpu else _cpu_thread_limit())
            except Exception:
                pass
    return torch_mod


class _Worker:
    def __init__(
        self,
        target_script: Path,
        training_root: Path,
        task_out: Path,
        device: str = "cpu",
        cancel: threading.Event | None = None,
        *,
        conservative_cpu: bool = False,
    ):
        self.proc = self.conn = self.job = None
        self.cancel = cancel
        self.exit_code = None
        self.stage = "launch"
        self.work_started = False
        self.task_out = Path(task_out)
        self.conservative_cpu = bool(conservative_cpu)
        self.attempt_id = ""
        runner = _script_dir() / "vision_companions.py"
        if not runner.is_file() or not target_script.is_file():
            raise FileNotFoundError("Companion script missing")
        effective_device = "cpu" if self.conservative_cpu else device
        env = _worker_environment(
            _base() / "vision-policy",
            device=effective_device,
            conservative_cpu=self.conservative_cpu,
        )
        try:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                listener.listen(1)
                nonce = secrets.token_bytes(32)
                self.attempt_id = _attempt_id_from_nonce(nonce)
                args = [
                    str(runner),
                    str(listener.getsockname()[1]),
                    nonce.hex(),
                    str(target_script),
                    str(training_root),
                    str(task_out),
                    effective_device,
                ]
                if self.conservative_cpu:
                    args.append(_CONSERVATIVE_CPU_MODE)
                self.proc = _launch(args, env)
                if self.proc is not None:
                    self.job = _job()
                    kernel = c.WinDLL("kernel32", use_last_error=True)
                    if not kernel.AssignProcessToJobObject(self.job, self.handle()):
                        raise c.WinError(c.get_last_error())
                self.stage = "handshake"
                deadline = monotonic() + 20
                while True:
                    self._poll(listener, deadline)
                    try:
                        self.conn, _ = listener.accept()
                        break
                    except socket.timeout:
                        continue
                try:
                    self.conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except (AttributeError, OSError):
                    pass
                if not secrets.compare_digest(nonce, self._read(32, deadline)):
                    raise PermissionError("Invalid companion handshake")
                self.conn.settimeout(1)
                self.conn.sendall(b"A")
        except (InterruptedError, TimeoutError, PermissionError, FileNotFoundError):
            self.close()
            raise
        except BaseException as exc:
            self.close()
            if self.cancel is not None and self.cancel.is_set():
                raise InterruptedError() from exc
            if _is_transport_disconnect(exc) or (
                isinstance(exc, RuntimeError) and str(exc) == "Companion process exited early"
            ):
                raise _WorkerCrashError(
                    str(exc) or type(exc).__name__,
                    stage=self.stage,
                    work_started=False,
                    error_kind=type(exc).__name__,
                    winerror=getattr(exc, "winerror", None),
                    exit_code=self.exit_code,
                    retryable=True,
                    attempt_id=self.attempt_id,
                ) from exc
            raise

    def handle(self):
        return c.c_void_p(int(self.proc._handle))

    def _record_stage(self, raw_stage: str) -> None:
        clean = _sanitize_stage(raw_stage)
        self.stage = clean
        if clean not in _PRE_WORK_STAGES:
            self.work_started = True

    def _poll(self, sock, deadline: float) -> None:
        if self.cancel is not None and self.cancel.is_set():
            raise InterruptedError()
        left = deadline - monotonic()
        if left <= 0:
            raise TimeoutError()
        if (
            self.proc is not None
            and sock is not self.conn
            and not c.windll.kernel32.WaitForSingleObject(self.handle(), 0)
        ):
            raise RuntimeError("Companion process exited early")
        sock.settimeout(min(0.15, left))

    def _read(self, size: int, deadline: float) -> bytes:
        data = bytearray()
        while len(data) < size:
            self._poll(self.conn, deadline)
            try:
                chunk = self.conn.recv(size - len(data))
            except socket.timeout:
                continue
            if not chunk:
                raise EOFError()
            data.extend(chunk)
        return bytes(data)

    def receive(self, timeout: float, *, on_stage: Callable[[str], None] | None = None):
        deadline = monotonic() + timeout
        stage_frames = 0
        while True:
            try:
                size, = struct.unpack("!I", self._read(4, deadline))
                if size > 1048576:
                    raise ValueError("Companion response too large")
                payload = json.loads(self._read(size, deadline))
            except (InterruptedError, TimeoutError):
                raise
            except BaseException as exc:
                if _is_transport_disconnect(exc):
                    if self.cancel is not None and self.cancel.is_set():
                        raise InterruptedError() from exc
                    raise _WorkerCrashError(
                        str(exc) or type(exc).__name__,
                        stage=self.stage,
                        work_started=self.work_started,
                        error_kind=type(exc).__name__,
                        winerror=getattr(exc, "winerror", None),
                        exit_code=self.exit_code,
                        retryable=not self.work_started,
                        attempt_id=self.attempt_id,
                    ) from exc
                raise
            if not isinstance(payload, dict):
                raise ValueError("Invalid companion payload")
            if "ok" not in payload and isinstance(payload.get("stage"), str):
                stage_frames += 1
                if stage_frames > _MAX_STAGE_FRAMES:
                    raise ValueError("Too many companion stage frames")
                self._record_stage(payload["stage"])
                if on_stage is not None:
                    on_stage(self.stage)
                continue
            return payload

    def close(self) -> None:
        if self.conn is not None:
            try:
                self.conn.settimeout(0.2)
                self.conn.sendall(b"X")
            except OSError:
                pass
            try:
                self.conn.close()
            except OSError:
                pass
            self.conn = None
        if self.proc is not None:
            kernel = c.windll.kernel32
            handle = self.handle()
            if kernel.WaitForSingleObject(handle, 400):
                kernel.TerminateProcess(handle, 1)
            else:
                code = c.c_uint32()
                if kernel.GetExitCodeProcess(handle, c.byref(code)):
                    self.exit_code = code.value
            self.proc = None
        if self.job is not None:
            c.windll.kernel32.CloseHandle(self.job)
            self.job = None


def _run_worker(
    script: Path,
    root: Path,
    task_out: Path,
    cancel: threading.Event,
    *,
    device: str = "cpu",
    timeout: float = _DEFAULT_WORKER_TIMEOUT,
    on_stage: Callable[[str], None] | None = None,
) -> dict:
    if cancel.is_set():
        raise InterruptedError()
    initial_failure: dict | None = None
    for attempt in (0, 1):
        if cancel.is_set():
            raise InterruptedError()
        conservative_cpu = attempt == 1
        attempt_device = "cpu" if conservative_cpu else device
        mode_name = _CONSERVATIVE_CPU_MODE if conservative_cpu else "normal"
        worker = None
        try:
            worker = _Worker(
                script,
                root,
                task_out,
                device=attempt_device,
                cancel=cancel,
                conservative_cpu=conservative_cpu,
            )
            try:
                if on_stage is not None:
                    result = worker.receive(timeout, on_stage=on_stage)
                else:
                    result = worker.receive(timeout)
            finally:
                worker.close()
            if not isinstance(result, dict):
                raise ValueError("Invalid companion payload")
            if (
                attempt == 0
                and result.get("ok") is False
                and result.get("pre_work_import_failure") is True
                and not cancel.is_set()
            ):
                eff_stage, eff_started = _merge_sidecar_stage(
                    task_out,
                    getattr(worker, "attempt_id", None),
                    str(result.get("stage") or getattr(worker, "stage", "import_torch")),
                    bool(getattr(worker, "work_started", False)),
                )
                if not eff_started and eff_stage in _PRE_WORK_STAGES:
                    err_kind = str(result.get("exception") or "ImportError")
                    event = {
                        "attempt_id": getattr(worker, "attempt_id", ""),
                        "attempt": attempt,
                        "mode": mode_name,
                        "device": _sanitize_device_label(attempt_device),
                        "stage": eff_stage,
                        "work_started": False,
                        "outcome": "retry_scheduled",
                        "error_kind": err_kind,
                        "winerror": None,
                        "exit_code": _format_exit_code(getattr(worker, "exit_code", None)),
                        "timestamp": time(),
                    }
                    _append_worker_diag_event(task_out, event)
                    _logger.warning(
                        "Companion worker pre-work import failure at stage=%s (%s); retrying once with conservative CPU",
                        eff_stage,
                        err_kind,
                    )
                    initial_failure = {
                        "stage": eff_stage,
                        "error_kind": err_kind,
                        "winerror": None,
                        "raw_exit_code": getattr(worker, "exit_code", None),
                    }
                    continue
            if attempt == 1:
                retry_stage = _sanitize_stage(
                    result.get("stage") or getattr(worker, "stage", "module_done")
                )
                retry_err = None if result.get("ok") is True else str(result.get("exception") or "error")
                _append_worker_diag_event(
                    task_out,
                    {
                        "attempt_id": getattr(worker, "attempt_id", ""),
                        "attempt": attempt,
                        "mode": mode_name,
                        "device": "cpu",
                        "stage": retry_stage,
                        "work_started": bool(getattr(worker, "work_started", True)),
                        "outcome": (
                            "recovered_conservative_cpu"
                            if result.get("ok") is True
                            else "retry_error_result"
                        ),
                        "error_kind": retry_err,
                        "winerror": None,
                        "exit_code": _format_exit_code(getattr(worker, "exit_code", None)),
                        "timestamp": time(),
                    },
                )
                if (
                    result.get("ok") is False
                    and result.get("insufficient") is not True
                    and result.get("stage")
                ):
                    enriched = dict(result)
                    enriched["exception"] = _format_worker_failure(
                        retry_stage,
                        retry_err or "error",
                        None,
                        getattr(worker, "exit_code", None),
                        initial=initial_failure,
                    )
                    return enriched
            return result
        except InterruptedError:
            raise
        except _WorkerCrashError as err:
            if cancel.is_set():
                raise InterruptedError() from err
            exit_code = err.exit_code
            if exit_code is None and worker is not None:
                exit_code = getattr(worker, "exit_code", None)
            attempt_id = (
                err.attempt_id
                if err.attempt_id
                else (getattr(worker, "attempt_id", None) if worker is not None else None)
            )
            eff_stage, eff_started = _merge_sidecar_stage(
                task_out,
                attempt_id,
                err.stage,
                err.work_started,
            )
            can_retry = (
                attempt == 0
                and err.retryable
                and not eff_started
                and eff_stage in _PRE_WORK_STAGES
                and not cancel.is_set()
            )
            event = {
                "attempt_id": attempt_id or "",
                "attempt": attempt,
                "mode": mode_name,
                "device": _sanitize_device_label(attempt_device),
                "stage": eff_stage,
                "work_started": eff_started,
                "outcome": "retry_scheduled" if can_retry else "failed",
                "error_kind": err.error_kind,
                "winerror": err.winerror,
                "exit_code": _format_exit_code(exit_code),
                "timestamp": time(),
            }
            _append_worker_diag_event(task_out, event)
            if can_retry:
                _logger.warning(
                    "Companion worker disconnected at stage=%s (%s); retrying once with conservative CPU",
                    eff_stage,
                    _format_failure_detail(err.error_kind, err.winerror, exit_code),
                )
                initial_failure = {
                    "stage": eff_stage,
                    "error_kind": err.error_kind,
                    "winerror": err.winerror,
                    "raw_exit_code": exit_code,
                }
                continue
            raise RuntimeError(
                _format_worker_failure(
                    eff_stage,
                    err.error_kind,
                    err.winerror,
                    exit_code,
                    initial=initial_failure,
                )
            ) from err


_DEFAULT_RUN_WORKER = _run_worker


def _child_main() -> None:
    import runpy

    if _elevated() or not sys.flags.isolated:
        sys.exit(2)
    port, nonce, script_str, root_str, out_str, device = sys.argv[1:7]
    mode = sys.argv[7] if len(sys.argv) > 7 else "normal"
    conservative_cpu = mode == _CONSERVATIVE_CPU_MODE
    effective_device = "cpu" if conservative_cpu else device
    nonce_bytes = bytes.fromhex(nonce)
    attempt_id = _attempt_id_from_nonce(nonce_bytes)
    task_out_path = Path(out_str)

    sock = socket.create_connection(("127.0.0.1", int(port)), 5)
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except (AttributeError, OSError):
        pass
    sock.sendall(nonce_bytes)
    if sock.recv(1) != b"A":
        sys.exit(2)
    sock.settimeout(None)

    def send(obj):
        data = json.dumps(obj, allow_nan=False).encode("utf-8")
        sock.sendall(struct.pack("!I", len(data)) + data)

    current_stage = "handshake"

    def emit_stage(stage_name: str, *, active_device: str | None = None) -> None:
        nonlocal current_stage
        clean = _sanitize_stage(stage_name)
        current_stage = clean
        _write_worker_stage_marker(
            task_out_path,
            attempt_id,
            clean,
            mode=mode,
            device=active_device or effective_device,
        )
        send({"stage": clean})

    threading.Thread(target=_watch_cancel, args=(sock,), daemon=True).start()
    _init_worker_stdio()

    gpu_lock = None
    import_finder = None
    try:
        if Path.cwd().resolve(strict=False) != _base().resolve(strict=False):
            raise PermissionError("Unexpected desktop profile")
        emit_stage("env_setup")
        folder = _base() / "vision-policy"
        env = _worker_environment(
            folder,
            device=effective_device,
            conservative_cpu=conservative_cpu,
        )
        os.environ.clear()
        os.environ.update(env)

        script_path = _validate_companion_script_path(Path(script_str))
        import_finder = _install_worker_import_runtime(script_path, folder / "packages")

        if not c.windll.kernel32.SetDllDirectoryW(None):
            raise c.WinError()

        def offline(*a, **kw):
            raise RuntimeError("Offline only")

        socket.socket.connect = socket.socket.connect_ex = socket.create_connection = offline
        import urllib.request

        urllib.request.urlopen = offline
        emit_stage("isolated")

        try:
            torch_mod = _preload_worker_libraries(conservative_cpu, emit_stage)
        except Exception as exc:
            send(
                {
                    "ok": False,
                    "exception": type(exc).__name__,
                    "insufficient": False,
                    "stage": current_stage,
                    "pre_work_import_failure": not conservative_cpu,
                }
            )
            return

        emit_stage("device_select")
        if conservative_cpu:
            selected_device, gpu_lock = "cpu", None
        else:
            selected_device, gpu_lock = _select_worker_device(device, script_path.stem, torch_mod)
        used_fallback = False

        def _invoke(target_device: str) -> None:
            sys.argv = [
                str(script_path),
                "--root",
                str(root_str),
                "--out",
                str(out_str),
                "--device",
                str(target_device),
            ]
            runpy.run_module(
                f"play_runtime.{script_path.stem}",
                run_name="__main__",
                alter_sys=True,
            )

        emit_stage("module_start", active_device=selected_device)
        try:
            try:
                _invoke(selected_device)
            except Exception as exc:
                if selected_device != "cpu" and _is_cuda_failure(exc):
                    if torch_mod is not None:
                        try:
                            torch_mod.cuda.empty_cache()
                        except Exception:
                            pass
                    _release_gpu_mutex(gpu_lock)
                    gpu_lock = None
                    selected_device = "cpu"
                    used_fallback = True
                    _invoke("cpu")
                else:
                    raise
        except SystemExit as exc:
            code = exc.code
            if code not in (None, 0):
                send({"ok": False, "exception": "SystemExit", "code": str(code)})
                return

        _write_worker_stage_marker(
            task_out_path,
            attempt_id,
            "module_done",
            mode=mode,
            device=selected_device,
        )
        if used_fallback:
            send({"ok": True, "device": "cpu", "fallback": True})
        elif selected_device != "cpu":
            send({"ok": True, "device": selected_device})
        else:
            send({"ok": True})
    except Exception as exc:
        msg = str(exc).strip()
        lower = msg.lower()
        insufficient = any(marker in lower for marker in _INSUFFICIENT_MARKERS)
        send(
            {
                "ok": False,
                "exception": type(exc).__name__,
                "insufficient": insufficient,
            }
        )
    finally:
        if import_finder is not None:
            _uninstall_worker_import_runtime(import_finder)
        if gpu_lock is not None:
            _release_gpu_mutex(gpu_lock)


def _stat_entry(base: Path, path: Path):
    try:
        info = path.lstat()
        if (
            stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & 1024
            or not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
        ):
            return None
        resolved = path.resolve(strict=True)
        if resolved != path.resolve(strict=False):
            return None
        rel = path.relative_to(base).as_posix()
        return [rel, info.st_size, info.st_mtime_ns]
    except (OSError, ValueError):
        return None


def _task_input_root(root: Path, task_key: str) -> Path:
    if task_key == "ui":
        if root.name.casefold() == "ui_recordings":
            return root
        return _safe_child(root, "ui_recordings")
    return root


def _unique_json_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("Duplicate JSON key")
        result[k] = v
    return result


def _reject_json_constant(token: str) -> None:
    raise ValueError(f"Invalid JSON constant: {token}")


def _ui_economy_sidecar_path(root: Path) -> Path | None:
    try:
        base = root.parent if root.name.casefold() == "ui_recordings" else root
        return _safe_child(base, _UI_ECONOMY_FILE)
    except ValueError:
        return None


def _read_ui_economy_sidecar(root: Path) -> tuple[str, dict[str, int]]:
    path = _ui_economy_sidecar_path(root)
    if path is None:
        return "", {}
    try:
        if not os.path.lexists(path):
            return "", {}
        info = path.lstat()
        if (
            stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & 1024
            or not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_size <= 0
            or info.st_size > _UI_ECONOMY_MAX_FILE_BYTES
            or path.resolve(strict=True) != path.resolve(strict=False)
        ):
            return "", {}
        text = path.read_bytes().decode("utf-8")
        if not text.strip():
            return "", {}
        saved = json.loads(
            text,
            object_pairs_hook=_unique_json_pairs,
            parse_constant=_reject_json_constant,
        )
        if (
            not isinstance(saved, dict)
            or set(saved) != {"version", "points_per_exalted", "points_by_digest", "total_points"}
        ):
            return "", {}
        if (
            type(saved["version"]) is not int
            or saved["version"] != 1
            or type(saved["points_per_exalted"]) is not int
            or saved["points_per_exalted"] != _UI_ECONOMY_POINTS_PER_EXALTED
        ):
            return "", {}
        raw_points = saved["points_by_digest"]
        total_points = saved["total_points"]
        if (
            not isinstance(raw_points, dict)
            or len(raw_points) > _UI_ECONOMY_MAX_ENTRIES
            or type(total_points) is not int
            or abs(total_points) > _UI_ECONOMY_MAX_ABS_TOTAL
            or total_points % _UI_ECONOMY_POINTS_PER_EXALTED != 0
        ):
            return "", {}
        parsed: dict[str, int] = {}
        running = 0
        for digest, value in raw_points.items():
            if (
                not isinstance(digest, str)
                or not _SHA256_LOWER_RE.fullmatch(digest)
                or type(value) is not int
                or value == 0
                or value % _UI_ECONOMY_POINTS_PER_EXALTED != 0
                or abs(value) > _UI_ECONOMY_MAX_ABS_POINTS
            ):
                return "", {}
            parsed[digest] = value
            running += value
        if running != total_points or not parsed:
            return "", {}
        canonical = json.dumps(
            {
                "version": 1,
                "points_per_exalted": _UI_ECONOMY_POINTS_PER_EXALTED,
                "points_by_digest": dict(sorted(parsed.items())),
                "total_points": running,
            },
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest(), parsed
    except (OSError, ValueError, TypeError, RuntimeError, UnicodeDecodeError):
        return "", {}


def _list_safe_manifests(parent: Path) -> list[tuple[str, Path, os.stat_result]]:
    if not parent.is_dir():
        return []
    found: list[tuple[str, Path, os.stat_result]] = []
    try:
        entries = sorted(parent.iterdir(), key=lambda p: p.name.casefold())
    except OSError:
        return []
    for entry in entries:
        try:
            folder = _safe_child(parent, entry.name)
            if not folder.is_dir():
                continue
            manifest = _safe_child(folder, "manifest.jsonl")
            info = manifest.lstat()
            if (
                stat.S_ISLNK(info.st_mode)
                or getattr(info, "st_file_attributes", 0) & 1024
                or not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or info.st_size <= 0
            ):
                continue
            if manifest.resolve(strict=True) != manifest.resolve(strict=False):
                continue
            found.append((folder.name, manifest, info))
        except (OSError, ValueError):
            continue
    return found


def _task_artifact_name(task: dict) -> str:
    return str(task.get("artifact") or "model.pt")


def _is_valid_jpeg_file(path: Path) -> bool:
    try:
        info = path.lstat()
        if (
            stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & 1024
            or not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_size < 32
            or info.st_size > _MAX_JPEG_CHECK_BYTES
        ):
            return False
        if path.resolve(strict=True) != path.resolve(strict=False):
            return False
        data = path.read_bytes()
    except OSError:
        return False
    size = len(data)
    if size < 32 or data[0] != 0xFF or data[1] != 0xD8:
        return False
    pos = 2
    saw_sof = False
    while pos < size:
        if data[pos] != 0xFF:
            return False
        while pos < size and data[pos] == 0xFF:
            pos += 1
        if pos >= size:
            return False
        marker = data[pos]
        pos += 1
        if marker == 0xD9:
            return False
        if marker in _JPEG_STANDALONE_MARKERS:
            continue
        if pos + 2 > size:
            return False
        seg_len = (data[pos] << 8) | data[pos + 1]
        if seg_len < 2 or pos + seg_len > size:
            return False
        if marker in _JPEG_SOF_MARKERS:
            if seg_len < 7:
                return False
            height, width = struct.unpack_from(">HH", data, pos + 3)
            if height <= 0 or width <= 0:
                return False
            saw_sof = True
        if marker == 0xDA:
            if not saw_sof:
                return False
            return data.find(b"\xff\xd9", pos + seg_len) != -1
        pos += seg_len
    return False


def _safe_relative_frame_path(folder: Path, raw_frame: object) -> Path | None:
    if not isinstance(raw_frame, str) or not raw_frame.strip():
        return None
    normalized = raw_frame.replace("\\", "/")
    if normalized.startswith("/"):
        return None
    parts = [p for p in normalized.split("/") if p != ""]
    if not parts or len(parts) > 3:
        return None
    if not parts[-1].lower().endswith((".jpg", ".jpeg")):
        return None
    try:
        folder_resolved = folder.resolve(strict=True)
        cur = folder
        for part in parts:
            cur = _safe_child(cur, part)
        if not cur.is_file():
            return None
        resolved = cur.resolve(strict=True)
        if resolved != cur.resolve(strict=False) or not resolved.is_relative_to(folder_resolved):
            return None
        return cur
    except (OSError, ValueError):
        return None


def _manifest_has_valid_jpeg(folder: Path, manifest_path: Path) -> bool:
    try:
        info = manifest_path.lstat()
        if info.st_size <= 0 or info.st_size > _MAX_MANIFEST_SCAN_BYTES:
            return False
        with manifest_path.open("rb") as stream:
            scanned = 0
            while scanned < _MAX_MANIFEST_SCAN_LINES:
                raw_line = stream.readline(65536)
                if not raw_line:
                    break
                line = raw_line.strip()
                if not line:
                    continue
                scanned += 1
                try:
                    row = json.loads(line.decode("utf-8"))
                except (ValueError, UnicodeError):
                    continue
                if not isinstance(row, dict):
                    continue
                img_path = _safe_relative_frame_path(folder, row.get("frame"))
                if img_path is not None and _is_valid_jpeg_file(img_path):
                    return True
    except OSError:
        return False
    return False


def _group_has_valid_jpeg_recording(parent: Path) -> bool:
    for _, manifest_path, _ in _list_safe_manifests(parent):
        if _manifest_has_valid_jpeg(manifest_path.parent, manifest_path):
            return True
    return False


def _estimate_activity_workload(root: Path) -> tuple[int, int]:
    total_bytes = 0
    manifest_count = 0
    for group in _ACTIVITY_SOURCE_GROUPS:
        try:
            group_dir = _safe_child(root, group)
        except ValueError:
            continue
        for _, _, info in _list_safe_manifests(group_dir):
            manifest_count += 1
            total_bytes += min(int(info.st_size), _MAX_MANIFEST_SCAN_BYTES)
    return manifest_count, total_bytes


def _task_worker_timeout(root: Path, task: dict) -> float:
    base = float(task.get("timeout", _DEFAULT_WORKER_TIMEOUT))
    if task.get("key") != "activity":
        return base
    _, total_bytes = _estimate_activity_workload(root)
    est_frames = total_bytes / _ACTIVITY_EST_BYTES_PER_FRAME
    if est_frames <= _ACTIVITY_MIN_FRAMES_FOR_SCALING:
        return base
    scaled = base + (est_frames - _ACTIVITY_MIN_FRAMES_FOR_SCALING) * _ACTIVITY_SECONDS_PER_FRAME
    return min(_ACTIVITY_MAX_WORKER_TIMEOUT, max(base, round(scaled, 1)))


def _task_running_status(key: str, label: str) -> str:
    if key == "activity":
        return _ACTIVITY_STAGE_LABELS["module_start"]
    return f"보조 시험 실행 중 ({label})"


def _has_task_data(root: Path, input_root: Path, task_key: str) -> bool:
    if task_key == "ui":
        return bool(_list_safe_manifests(input_root))
    if task_key == "navigation":
        try:
            sess_dir = _safe_child(root, "sessions")
        except ValueError:
            return False
        return bool(_list_safe_manifests(sess_dir))
    if task_key == "town":
        try:
            town_dir = _safe_child(root, "town_recordings")
        except ValueError:
            return False
        return _group_has_valid_jpeg_recording(town_dir)
    if task_key == "activity":
        for group in _ACTIVITY_SOURCE_GROUPS:
            try:
                group_dir = _safe_child(root, group)
            except ValueError:
                continue
            if _group_has_valid_jpeg_recording(group_dir):
                return True
        return False
    return True


def _quest_guide_files(script_path: Path) -> list[tuple[str, Path]]:
    candidates = (
        ("poe2_quest_goal_matcher.py", script_path.parent / "poe2_quest_goal_matcher.py"),
        ("acts_zones.json", script_path.parent.parent / "data" / "acts_zones.json"),
    )
    existing = []
    for label, path in candidates:
        if path.is_file():
            existing.append((label, path))
    return existing


def _safe_dir_mtime_ns(path: Path) -> int | None:
    try:
        info = path.lstat()
        if (
            stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & 1024
            or not stat.S_ISDIR(info.st_mode)
        ):
            return None
        if path.resolve(strict=True) != path.resolve(strict=False):
            return None
        return info.st_mtime_ns
    except OSError:
        return None


def _recording_fingerprint(root: Path, task_key: str, script_path: Path) -> str:
    items = [["__script__", script_path.name, _file_sha256(script_path) or ""]]

    if task_key == "ui":
        try:
            ui_root = _task_input_root(root, "ui")
        except ValueError:
            ui_root = None
        if ui_root is not None:
            for name, _, info in _list_safe_manifests(ui_root):
                items.append([f"{name}/manifest.jsonl", info.st_size, info.st_mtime_ns])
        sidecar_fp, _ = _read_ui_economy_sidecar(root)
        items.append(["__ui_economy__", _UI_ECONOMY_FILE, sidecar_fp])
    elif task_key == "navigation":
        patterns = (
            "sessions/*/manifest.jsonl",
            "vision_exam/index.json",
            "vision_exam_v2/selection.json",
        )
        for pattern in patterns:
            for path in sorted(root.glob(pattern)):
                entry = _stat_entry(root, path)
                if entry is not None:
                    items.append(entry)
    elif task_key == "quest":
        for label, path in _quest_guide_files(script_path):
            items.append(["__guide__", label, _file_sha256(path) or ""])
    elif task_key == "town":
        try:
            town_dir = _safe_child(root, "town_recordings")
        except ValueError:
            town_dir = None
        if town_dir is not None:
            for name, mf_path, info in _list_safe_manifests(town_dir):
                items.append([
                    f"town_recordings/{name}/manifest.jsonl",
                    info.st_size,
                    info.st_mtime_ns,
                    _safe_dir_mtime_ns(mf_path.parent / "frames"),
                ])
        for rel in (("vision_exam", "index.json"), ("vision_exam_v2", "selection.json")):
            try:
                sub = _safe_child(root, rel[0])
                if sub.is_dir():
                    entry = _stat_entry(root, _safe_child(sub, rel[1]))
                    if entry is not None:
                        items.append(entry)
            except ValueError:
                continue
    elif task_key == "activity":
        for group in _ACTIVITY_SOURCE_GROUPS:
            try:
                group_dir = _safe_child(root, group)
            except ValueError:
                continue
            for name, mf_path, info in _list_safe_manifests(group_dir):
                items.append([
                    f"{group}/{name}/manifest.jsonl",
                    info.st_size,
                    info.st_mtime_ns,
                    _safe_dir_mtime_ns(mf_path.parent / "frames"),
                ])
        for rel in (("vision_exam", "index.json"), ("vision_exam_v2", "selection.json")):
            try:
                sub = _safe_child(root, rel[0])
                if sub.is_dir():
                    entry = _stat_entry(root, _safe_child(sub, rel[1]))
                    if entry is not None:
                        items.append(entry)
            except ValueError:
                continue

    payload = json.dumps(items, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _read_json_safe(path: Path, *, max_bytes: int = 2 * 1024 * 1024) -> dict | None:
    try:
        info = path.lstat()
        if (
            stat.S_ISLNK(info.st_mode)
            or getattr(info, "st_file_attributes", 0) & 1024
            or not stat.S_ISREG(info.st_mode)
            or info.st_size <= 0
            or info.st_size > max_bytes
        ):
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError, UnicodeError):
        return None


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _read_task_report_with_path(task_out: Path, report_names: tuple[str, ...]) -> tuple[Path | None, dict | None]:
    if not task_out.is_dir():
        return None, None
    for name in report_names:
        try:
            candidate = _safe_child(task_out, name)
        except ValueError:
            continue
        data = _read_json_safe(candidate)
        if data is not None:
            return candidate, data
    return None, None


def _read_task_report(task_out: Path, report_names: tuple[str, ...]) -> dict | None:
    _, data = _read_task_report_with_path(task_out, report_names)
    return data


def _read_task_state(task_out: Path) -> dict | None:
    if not task_out.is_dir():
        return None
    try:
        path = _safe_child(task_out, _STATE_FILE)
    except ValueError:
        return None
    return _read_json_safe(path)


def _is_valid_sha256(value) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdefABCDEF" for ch in value)
    )


def _path_mtime_le(path: Path, limit_ns: int) -> bool:
    try:
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 1024:
            return False
        return info.st_mtime_ns <= limit_ns
    except FileNotFoundError:
        return True
    except OSError:
        return False


def _string_list(value) -> list[str] | None:
    if not isinstance(value, list) or not all(isinstance(x, str) and x.strip() for x in value):
        return None
    return value


def _can_adopt_existing_report(
    root: Path,
    input_root: Path,
    task: dict,
    task_out: Path,
    script_path: Path,
) -> str | None:
    report_path, report = _read_task_report_with_path(task_out, task["reports"])
    if report_path is None or report is None:
        return None
    if report.get("status") in ("insufficient", "insufficient_data", "waiting"):
        return None
    key = task["key"]
    formatted = _FORMATTERS[key](report, None)
    if not formatted or "표본 부족" in formatted or "대기" in formatted:
        return None
    try:
        model_path = _safe_child(task_out, _task_artifact_name(task))
        model_sha = _file_sha256(model_path)
        if not model_sha:
            return None
        artifact_mtime_ns = min(report_path.lstat().st_mtime_ns, model_path.lstat().st_mtime_ns)
    except (OSError, ValueError):
        return None

    exam_id = report.get("exam_id")
    if not isinstance(exam_id, str) or not exam_id.strip():
        return None

    reported_sha = report.get("model_sha256")
    if key in ("ui", "navigation", "town", "activity"):
        if not _is_valid_sha256(reported_sha) or reported_sha.lower() != model_sha.lower():
            return None
    elif reported_sha is not None:
        if not _is_valid_sha256(reported_sha) or reported_sha.lower() != model_sha.lower():
            return None

    if key == "ui":
        source_root = report.get("source_root")
        if source_root is not None:
            if not isinstance(source_root, str) or not source_root.strip():
                return None
            try:
                if Path(source_root).resolve(strict=False) != input_root.resolve(strict=False):
                    return None
            except OSError:
                return None
        try:
            frozen_dir = _safe_child(task_out, "frozen_exam")
            frozen_idx = _read_json_safe(_safe_child(frozen_dir, "index.json"), max_bytes=8 * 1024 * 1024)
        except ValueError:
            return None
        if not isinstance(frozen_idx, dict) or frozen_idx.get("exam_id") != exam_id:
            return None
        splits = report.get("splits")
        if not isinstance(splits, dict):
            return None
        train_recs = _string_list(splits.get("train_recordings"))
        exam_recs = _string_list(splits.get("exam_recordings"))
        if not train_recs or not exam_recs:
            return None
        expected_names = {n.casefold() for n in train_recs} | {n.casefold() for n in exam_recs}
        manifests = _list_safe_manifests(input_root)
        current_names = {name.casefold() for name, _, _ in manifests}
        if current_names != expected_names:
            return None
        for _, mf_path, info in manifests:
            if info.st_mtime_ns > artifact_mtime_ns:
                return None
            if not _path_mtime_le(mf_path.parent / "frames", artifact_mtime_ns):
                return None
        sidecar_fp, sidecar_points = _read_ui_economy_sidecar(root)
        if sidecar_points:
            economy = report.get("economy")
            if not isinstance(economy, dict) or economy.get("sidecar_sha256") != sidecar_fp:
                return None
        return model_sha

    if key == "navigation":
        if report.get("status") != "evaluated":
            return None
        try:
            nav_exam_dir = _safe_child(task_out, "nav_exam")
            nav_idx = _read_json_safe(_safe_child(nav_exam_dir, "index.json"), max_bytes=8 * 1024 * 1024)
        except ValueError:
            return None
        if not isinstance(nav_idx, dict) or nav_idx.get("exam_id") != exam_id:
            return None
        splits = report.get("splits")
        if not isinstance(splits, dict):
            return None
        train_sess = _string_list(splits.get("train_sessions"))
        exam_sess = _string_list(splits.get("exam_sessions"))
        tuning_raw = splits.get("tuning_sessions", [])
        tuning_sess = _string_list(tuning_raw) if tuning_raw is not None else []
        if not train_sess or not exam_sess or tuning_sess is None:
            return None
        try:
            sess_root = _safe_child(root, "sessions")
        except ValueError:
            return None
        manifests = _list_safe_manifests(sess_root)
        if not manifests:
            return None
        current_names = {name.casefold() for name, _, _ in manifests}
        required_names = {n.casefold() for n in train_sess} | {n.casefold() for n in tuning_sess}
        if not required_names.issubset(current_names):
            return None
        exclusions = report.get("exclusions")
        if isinstance(exclusions, dict):
            excl_keys = ("excluded_v1_v2_sessions", "non_wasd_sessions_skipped", "removed_duplicate_sessions")
            if all(isinstance(exclusions.get(k), int) and not isinstance(exclusions.get(k), bool) for k in excl_keys):
                base_total = (
                    len(train_sess)
                    + len(tuning_sess)
                    + exclusions["excluded_v1_v2_sessions"]
                    + exclusions["non_wasd_sessions_skipped"]
                    + exclusions["removed_duplicate_sessions"]
                )
                if len(manifests) not in (base_total, base_total + len(exam_sess)):
                    return None
        for _, mf_path, info in manifests:
            if info.st_mtime_ns > artifact_mtime_ns:
                return None
            if not _path_mtime_le(mf_path.parent / "frames", artifact_mtime_ns):
                return None
        for rel in (("vision_exam", "index.json"), ("vision_exam_v2", "selection.json")):
            try:
                sub = _safe_child(root, rel[0])
                if sub.is_dir():
                    target = _safe_child(sub, rel[1])
                    if target.exists() and not _path_mtime_le(target, artifact_mtime_ns):
                        return None
            except ValueError:
                return None
        return model_sha

    if key == "quest":
        if report.get("status") != "ok":
            return None
        try:
            manifest = _read_json_safe(_safe_child(task_out, "exam_manifest.json"), max_bytes=8 * 1024 * 1024)
        except ValueError:
            return None
        if not isinstance(manifest, dict) or manifest.get("exam_id") != exam_id:
            return None
        knowledge = report.get("knowledge")
        if isinstance(knowledge, dict):
            zc = knowledge.get("zone_count")
            if not isinstance(zc, int) or isinstance(zc, bool) or zc <= 0:
                return None
        if not hasattr(sys, "_MEIPASS"):
            guide_path = script_path.parent.parent / "data" / "acts_zones.json"
            if guide_path.is_file() and not _path_mtime_le(guide_path, artifact_mtime_ns):
                return None
        return model_sha

    if key == "town":
        if report.get("status") != "ready" or report.get("allow_actions") is not True:
            return None
        try:
            town_exam_dir = _safe_child(task_out, "town_exam")
            town_idx = _read_json_safe(_safe_child(town_exam_dir, "index.json"), max_bytes=8 * 1024 * 1024)
        except ValueError:
            return None
        if not isinstance(town_idx, dict) or town_idx.get("exam_id") != exam_id:
            return None
        splits = report.get("splits")
        if not isinstance(splits, dict):
            return None
        train_sess = _string_list(splits.get("train_sessions"))
        exam_sess = _string_list(splits.get("exam_sessions"))
        if not train_sess or not exam_sess:
            return None
        try:
            town_root = _safe_child(root, "town_recordings")
        except ValueError:
            return None
        manifests = _list_safe_manifests(town_root)
        if not manifests:
            return None
        current_names = {name.casefold() for name, _, _ in manifests}
        if not {n.casefold() for n in train_sess}.issubset(current_names):
            return None
        for _, mf_path, info in manifests:
            if info.st_mtime_ns > artifact_mtime_ns:
                return None
            if not _path_mtime_le(mf_path.parent / "frames", artifact_mtime_ns):
                return None
        for rel in (("vision_exam", "index.json"), ("vision_exam_v2", "selection.json")):
            try:
                sub = _safe_child(root, rel[0])
                if sub.is_dir():
                    target = _safe_child(sub, rel[1])
                    if target.exists() and not _path_mtime_le(target, artifact_mtime_ns):
                        return None
            except ValueError:
                return None
        return model_sha

    if key == "activity":
        if report.get("status") not in ("evaluated", "skipped_unchanged", "kept_previous_model"):
            return None
        if report.get("ready") is not True:
            return None
        try:
            act_exam_dir = _safe_child(task_out, "activity_exam")
            act_idx = _read_json_safe(_safe_child(act_exam_dir, "index.json"), max_bytes=8 * 1024 * 1024)
        except ValueError:
            return None
        if not isinstance(act_idx, dict) or act_idx.get("exam_id") != exam_id:
            return None
        splits = report.get("splits")
        if not isinstance(splits, dict):
            return None
        train_sess = _string_list(splits.get("train_sessions"))
        exam_sess = _string_list(splits.get("exam_sessions"))
        tuning_raw = splits.get("tuning_sessions", [])
        tuning_sess = _string_list(tuning_raw) if tuning_raw is not None else []
        if not train_sess or not exam_sess or tuning_sess is None:
            return None
        current_keys: set[str] = set()
        found_any = False
        for group in _ACTIVITY_SOURCE_GROUPS:
            try:
                group_dir = _safe_child(root, group)
            except ValueError:
                continue
            manifests = _list_safe_manifests(group_dir)
            if manifests:
                found_any = True
            for name, mf_path, info in manifests:
                current_keys.add(f"{group}/{name}".casefold())
                if info.st_mtime_ns > artifact_mtime_ns:
                    return None
                if not _path_mtime_le(mf_path.parent / "frames", artifact_mtime_ns):
                    return None
        if not found_any:
            return None
        required_keys = {n.casefold() for n in train_sess} | {n.casefold() for n in tuning_sess}
        if not required_keys.issubset(current_keys):
            return None
        for rel in (("vision_exam", "index.json"), ("vision_exam_v2", "selection.json")):
            try:
                sub = _safe_child(root, rel[0])
                if sub.is_dir():
                    target = _safe_child(sub, rel[1])
                    if target.exists() and not _path_mtime_le(target, artifact_mtime_ns):
                        return None
            except ValueError:
                return None
        return model_sha

    return None


def _state_reusable(
    prev_state: dict | None,
    fingerprint: str,
    task_out: Path,
    existing_report: dict | None,
    *,
    artifact_name: str = "model.pt",
) -> bool:
    if (
        prev_state is None
        or prev_state.get("schema") != _STATE_SCHEMA
        or prev_state.get("fingerprint") != fingerprint
        or prev_state.get("ok") is not True
    ):
        return False
    if prev_state.get("insufficient") is True:
        return True
    if existing_report is None:
        return False
    recorded_sha = prev_state.get("model_sha256")
    if recorded_sha is not None:
        if not _is_valid_sha256(recorded_sha):
            return False
        try:
            actual_sha = _file_sha256(_safe_child(task_out, artifact_name))
        except ValueError:
            return False
        if actual_sha is None or actual_sha.lower() != recorded_sha.lower():
            return False
    return True


def run_companions(
    root: Path,
    cancel: threading.Event,
    status: Callable[[str], None] | None = None,
    *,
    log: Callable[[str], None] | None = None,
    out_root: Path | None = None,
    device: str = "auto",
) -> dict[str, dict]:
    def _emit(message: str) -> None:
        if status is not None and not cancel.is_set():
            status(message)

    if cancel.is_set():
        return {}
    if out_root is None and not is_default_training_root(root):
        return {}
    if not available():
        if log is not None:
            log("보조 시험 건너뜀 (로컬 실행 환경 없음)")
        _emit("보조 시험 건너뜀")
        return {}

    with _RUN_LOCK:
        if cancel.is_set():
            return {}
        base_out = output_root(root, out_root=out_root)
        results: dict[str, dict] = {}
        scripts_dir = _script_dir()

        for task in ALL_COMPANION_TASKS:
            if cancel.is_set():
                break
            key = task["key"]
            label = task["label"]
            artifact_name = _task_artifact_name(task)
            try:
                script_path = _safe_child(scripts_dir, task["script"])
                if not script_path.is_file():
                    if task.get("optional"):
                        continue
                    msg = f"보조 시험 건너뜀 ({label}: 스크립트 없음)"
                    _logger.warning("%s", msg)
                    if log is not None:
                        log(msg)
                    _emit(f"{label} 보조 시험 건너뜀")
                    results[key] = {"status": "skipped"}
                    continue
                _emit(f"{label} 보조 시험 시작")
                task_out = _safe_child(base_out, task["subdir"])
                input_root = _task_input_root(root, key)
                fingerprint = _recording_fingerprint(root, key, script_path)
                if cancel.is_set():
                    results[key] = {"status": "cancelled"}
                    break
                prev_state = _read_task_state(task_out)
                existing_report = _read_task_report(task_out, task["reports"])
                if _state_reusable(
                    prev_state,
                    fingerprint,
                    task_out,
                    existing_report,
                    artifact_name=artifact_name,
                ):
                    results[key] = {"status": "reused", "out": str(task_out)}
                    _emit(f"{label} 보조 시험 건너뜀")
                    continue

                if prev_state is None or prev_state.get("schema") != _STATE_SCHEMA:
                    adopted_sha = _can_adopt_existing_report(root, input_root, task, task_out, script_path)
                    if cancel.is_set():
                        results[key] = {"status": "cancelled"}
                        break
                    if adopted_sha is not None:
                        _write_json_atomic(
                            _safe_child(task_out, _STATE_FILE),
                            {
                                "schema": _STATE_SCHEMA,
                                "fingerprint": fingerprint,
                                "ok": True,
                                "insufficient": False,
                                "model_sha256": adopted_sha,
                                "adopted": True,
                                "timestamp": time(),
                            },
                        )
                        results[key] = {"status": "reused", "out": str(task_out)}
                        _emit(f"{label} 보조 시험 건너뜀")
                        continue

                if not _has_task_data(root, input_root, key):
                    if cancel.is_set():
                        results[key] = {"status": "cancelled"}
                        break
                    _write_json_atomic(
                        _safe_child(task_out, _STATE_FILE),
                        {
                            "schema": _STATE_SCHEMA,
                            "fingerprint": fingerprint,
                            "ok": True,
                            "insufficient": True,
                            "timestamp": time(),
                        },
                    )
                    results[key] = {"status": "insufficient", "out": str(task_out)}
                    _emit(f"{label} 보조 시험 건너뜀")
                    continue

                running_msg = _task_running_status(key, label)
                _emit(running_msg)
                task_device = _task_device(key, device)
                timeout = _task_worker_timeout(root, task)
                if key == "activity" and _run_worker is _DEFAULT_RUN_WORKER:
                    last_stage_msg = [running_msg]

                    def _on_activity_stage(stage_name: str) -> None:
                        mapped = _ACTIVITY_STAGE_LABELS.get(stage_name)
                        if mapped and mapped != last_stage_msg[0]:
                            last_stage_msg[0] = mapped
                            _emit(mapped)

                    outcome = _run_worker(
                        script_path,
                        input_root,
                        task_out,
                        cancel,
                        device=task_device,
                        timeout=timeout,
                        on_stage=_on_activity_stage,
                    )
                else:
                    outcome = _run_worker(
                        script_path,
                        input_root,
                        task_out,
                        cancel,
                        device=task_device,
                        timeout=timeout,
                    )
                if cancel.is_set():
                    results[key] = {"status": "cancelled"}
                    break

                if outcome.get("ok") is True:
                    report = _read_task_report(task_out, task["reports"])
                    if report is None:
                        raise RuntimeError("report missing")
                    model_sha = _file_sha256(_safe_child(task_out, artifact_name))
                    is_insufficient = report.get("status") in ("insufficient", "insufficient_data")
                    state_payload = {
                        "schema": _STATE_SCHEMA,
                        "fingerprint": fingerprint,
                        "ok": True,
                        "insufficient": is_insufficient,
                        "timestamp": time(),
                    }
                    if model_sha is not None:
                        state_payload["model_sha256"] = model_sha
                    _write_json_atomic(_safe_child(task_out, _STATE_FILE), state_payload)
                    results[key] = {"status": "ran", "out": str(task_out)}
                    _emit(f"{label} 보조 시험 건너뜀" if is_insufficient else f"{label} 보조 시험 완료")
                elif outcome.get("insufficient") is True:
                    _write_json_atomic(
                        _safe_child(task_out, _STATE_FILE),
                        {
                            "schema": _STATE_SCHEMA,
                            "fingerprint": fingerprint,
                            "ok": True,
                            "insufficient": True,
                            "timestamp": time(),
                        },
                    )
                    results[key] = {"status": "insufficient", "out": str(task_out)}
                    _emit(f"{label} 보조 시험 건너뜀")
                else:
                    reason = str(outcome.get("exception") or "worker_error")
                    raise RuntimeError(reason)
            except InterruptedError:
                results[key] = {"status": "cancelled"}
                break
            except Exception as exc:
                if cancel.is_set():
                    results[key] = {"status": "cancelled"}
                    break
                reason = str(exc).strip() or type(exc).__name__
                msg = f"보조 시험 실패 ({label}: {reason}), 건너뛰고 계속 진행"
                _logger.warning("%s", msg)
                if log is not None:
                    log(msg)
                results[key] = {"status": "error", "error": reason}
                _emit(f"{label} 보조 시험 오류")

        return results


def _is_finite_number(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _format_ui(report: dict | None, state: dict | None) -> str | None:
    if report is None:
        if state is not None and state.get("insufficient") is True:
            return "UI 시험: 표본 부족"
        return None
    if report.get("status") == "insufficient":
        return "UI 시험: 표본 부족"
    tasks = report.get("tasks")
    if not isinstance(tasks, dict):
        return None
    parts = []
    panel = tasks.get("panel_recognition")
    if isinstance(panel, dict) and panel.get("supported") and _is_finite_number(panel.get("accuracy")):
        parts.append(f"패널 {panel['accuracy'] * 100:.1f}%")
    click = tasks.get("click_prediction")
    if isinstance(click, dict) and click.get("supported"):
        val = click.get("any_click_f1")
        if not _is_finite_number(val):
            val = click.get("button_macro_f1")
        if _is_finite_number(val):
            parts.append(f"클릭 F1 {val * 100:.1f}%")
    loot = tasks.get("loot_target_prediction")
    if isinstance(loot, dict) and loot.get("supported") and _is_finite_number(loot.get("label_box_hit_rate")):
        parts.append(f"루팅 {loot['label_box_hit_rate'] * 100:.1f}%")
    if not parts:
        return "UI 시험: 표본 부족"
    return f"UI 시험: {', '.join(parts)} (오프라인)"


def _format_navigation(report: dict | None, state: dict | None) -> str | None:
    if report is None:
        if state is not None and state.get("insufficient") is True:
            return "이동 시험: 표본 부족"
        return None
    status = report.get("status")
    if status == "insufficient":
        count = report.get("independent_recordings")
        req = report.get("required")
        req_recs = req.get("independent_recordings") if isinstance(req, dict) else None
        if isinstance(count, int) and not isinstance(count, bool) and isinstance(req_recs, int) and not isinstance(req_recs, bool):
            return f"이동 시험: 표본 부족 (녹화 {count}/{req_recs}개)"
        return "이동 시험: 표본 부족"
    if status != "evaluated":
        return None
    heldout = report.get("heldout")
    if isinstance(heldout, dict):
        moving = heldout.get("all_moving")
        if isinstance(moving, dict) and _is_finite_number(moving.get("exact_accuracy")):
            parts = [f"방향 {moving['exact_accuracy'] * 100:.1f}%"]
            within = moving.get("within45_accuracy")
            if not _is_finite_number(within):
                within = moving.get("within_45_accuracy")
            if not _is_finite_number(within):
                within = moving.get("within45")
            if _is_finite_number(within):
                parts.append(f"45도 {within * 100:.1f}%")
            return f"이동 시험: {', '.join(parts)} (오프라인 모방)"
    metrics = report.get("metrics")
    if isinstance(metrics, dict) and isinstance(metrics.get("cnn"), dict):
        cnn = metrics["cnn"]
        if _is_finite_number(cnn.get("exact")):
            return f"이동 시험: 방향 {cnn['exact'] * 100:.1f}% (오프라인 모방)"
    return "이동 시험: 표본 부족"


def _format_quest(report: dict | None, state: dict | None) -> str | None:
    if report is None:
        if state is not None and state.get("insufficient") is True:
            return "퀘스트 시험: 표본 부족"
        return None
    status = report.get("status")
    if status == "insufficient":
        return "퀘스트 시험: 표본 부족"
    if status != "ok":
        return None
    text_exam = report.get("heldout_text_exam")
    neural = text_exam.get("neural") if isinstance(text_exam, dict) else None
    if not isinstance(neural, dict):
        return "퀘스트 시험: 표본 부족"
    dest = neural.get("destination_top1_acc")
    hop = neural.get("next_hop_acc")
    parts = []
    if _is_finite_number(dest):
        parts.append(f"목적지 {dest * 100:.1f}%")
    if _is_finite_number(hop):
        parts.append(f"다음 구역 {hop * 100:.1f}%")
    if not parts:
        return "퀘스트 시험: 표본 부족"
    real = report.get("real_recordings")
    real_labeled = isinstance(real, dict) and real.get("labeled_eval_available") is True
    if real_labeled:
        return f"퀘스트 시험: {', '.join(parts)}"
    return f"퀘스트 시험: 합성 {', '.join(parts)} (실제 라벨 없음)"


def _format_town(report: dict | None, state: dict | None) -> str | None:
    if report is None:
        if state is not None and state.get("insufficient") is True:
            return "마을 시험: 대기 (독립 증명된 전환 없음)"
        return None
    status = report.get("status")
    allow_actions = report.get("allow_actions") is True
    train_tr = report.get("train_transitions")
    exam_tr = report.get("exam_transitions")
    has_proven = (
        isinstance(train_tr, int)
        and not isinstance(train_tr, bool)
        and train_tr > 0
        and isinstance(exam_tr, int)
        and not isinstance(exam_tr, bool)
        and exam_tr > 0
    )
    if status in ("waiting", "insufficient", "insufficient_data") or not allow_actions or not has_proven:
        if report.get("reason") == "no_approved_route_or_kind":
            return "마을 시험: 대기 (승인된 경로 없음)"
        return "마을 시험: 대기 (독립 증명된 전환 없음)"
    if status != "ready":
        return None
    metrics = report.get("metrics_by_kind")
    if not isinstance(metrics, dict):
        return "마을 시험: 대기 (승인된 경로 없음)"
    parts = []
    move_m = metrics.get("town_move")
    if isinstance(move_m, dict) and move_m.get("approved") is True and _is_finite_number(move_m.get("action_accuracy")):
        parts.append(f"이동 {move_m['action_accuracy'] * 100:.1f}%")
    open_m = metrics.get("waypoint_open")
    if isinstance(open_m, dict) and open_m.get("approved") is True:
        val = open_m.get("click_coord_accuracy")
        if not _is_finite_number(val):
            val = open_m.get("action_accuracy")
        if _is_finite_number(val):
            parts.append(f"열기 {val * 100:.1f}%")
    select_m = metrics.get("waypoint_select")
    if isinstance(select_m, dict) and select_m.get("approved") is True:
        val = select_m.get("click_coord_accuracy")
        if not _is_finite_number(val):
            val = select_m.get("action_accuracy")
        if _is_finite_number(val):
            parts.append(f"선택 {val * 100:.1f}%")
    if not parts:
        return "마을 시험: 대기 (승인된 경로 없음)"
    return f"마을 시험: {', '.join(parts)} (오프라인)"


def _format_activity(report: dict | None, state: dict | None) -> str | None:
    if report is None:
        if state is not None and state.get("insufficient") is True:
            return "활동 시험: 표본 부족"
        return None
    status = report.get("status")
    if status in ("insufficient", "insufficient_data") or report.get("ready") is False:
        return "활동 시험: 표본 부족"
    if status not in ("evaluated", "skipped_unchanged", "kept_previous_model"):
        return None
    heldout = report.get("heldout")
    if not isinstance(heldout, dict):
        return "활동 시험: 표본 부족"
    parts = []
    ctx = heldout.get("context_accuracy")
    if _is_finite_number(ctx):
        parts.append(f"상황 {ctx * 100:.1f}%")
    act = heldout.get("action_micro_f1")
    if _is_finite_number(act):
        parts.append(f"행동 F1 {act * 100:.1f}%")
    if not parts:
        comp = heldout.get("composite_score")
        if _is_finite_number(comp):
            parts.append(f"종합 {comp * 100:.1f}%")
    if not parts:
        return "활동 시험: 표본 부족"
    suffix = "(오프라인 모방, 기존 모델 유지)" if status == "kept_previous_model" else "(오프라인 모방)"
    return f"활동 시험: {', '.join(parts)} {suffix}"


_FORMATTERS = {
    "ui": _format_ui,
    "navigation": _format_navigation,
    "quest": _format_quest,
    "town": _format_town,
    "activity": _format_activity,
}


def format_companion_lines(root: Path, out_root: Path | None = None) -> list[str]:
    try:
        base_out = output_root(root, out_root=out_root)
    except RuntimeError:
        return []
    if not base_out.is_dir():
        return []
    lines = []
    for task in ALL_COMPANION_TASKS:
        try:
            task_out = _safe_child(base_out, task["subdir"])
        except ValueError:
            continue
        report = _read_task_report(task_out, task["reports"])
        state = _read_task_state(task_out)
        line = _FORMATTERS[task["key"]](report, state)
        if line:
            lines.append(line)
    return lines


if __name__ == "__main__":
    _child_main()
