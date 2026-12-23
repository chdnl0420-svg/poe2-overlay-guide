import ctypes as c
import hashlib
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


class _Worker:
    def __init__(
        self,
        target_script: Path,
        training_root: Path,
        task_out: Path,
        device: str = "cpu",
        cancel: threading.Event | None = None,
    ):
        self.proc = self.conn = self.job = None
        self.cancel = cancel
        self.exit_code = None
        runner = _script_dir() / "vision_companions.py"
        if not runner.is_file() or not target_script.is_file():
            raise FileNotFoundError("Companion script missing")
        env = _environment(_base() / "vision-policy")
        try:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                listener.listen(1)
                nonce = secrets.token_bytes(32)
                args = [
                    str(runner),
                    str(listener.getsockname()[1]),
                    nonce.hex(),
                    str(target_script),
                    str(training_root),
                    str(task_out),
                    device,
                ]
                self.proc = _launch(args, env)
                if self.proc is not None:
                    self.job = _job()
                    kernel = c.WinDLL("kernel32", use_last_error=True)
                    if not kernel.AssignProcessToJobObject(self.job, self.handle()):
                        raise c.WinError(c.get_last_error())
                deadline = monotonic() + 20
                while True:
                    self._poll(listener, deadline)
                    try:
                        self.conn, _ = listener.accept()
                        break
                    except socket.timeout:
                        continue
                if not secrets.compare_digest(nonce, self._read(32, deadline)):
                    raise PermissionError("Invalid companion handshake")
                self.conn.settimeout(1)
                self.conn.sendall(b"A")
        except BaseException:
            self.close()
            raise

    def handle(self):
        return c.c_void_p(int(self.proc._handle))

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

    def receive(self, timeout: float):
        deadline = monotonic() + timeout
        size, = struct.unpack("!I", self._read(4, deadline))
        if size > 1048576:
            raise ValueError("Companion response too large")
        return json.loads(self._read(size, deadline))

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
) -> dict:
    worker = _Worker(script, root, task_out, device=device, cancel=cancel)
    try:
        result = worker.receive(timeout)
        if not isinstance(result, dict):
            raise ValueError("Invalid companion payload")
        return result
    finally:
        worker.close()


def _child_main() -> None:
    import runpy

    if _elevated() or not sys.flags.isolated:
        sys.exit(2)
    port, nonce, script_str, root_str, out_str, device = sys.argv[1:7]
    sock = socket.create_connection(("127.0.0.1", int(port)), 5)
    sock.sendall(bytes.fromhex(nonce))
    if sock.recv(1) != b"A":
        sys.exit(2)
    sock.settimeout(None)

    def send(obj):
        data = json.dumps(obj, allow_nan=False).encode("utf-8")
        sock.sendall(struct.pack("!I", len(data)) + data)

    threading.Thread(target=_watch_cancel, args=(sock,), daemon=True).start()

    gpu_lock = None
    try:
        if Path.cwd().resolve(strict=False) != _base().resolve(strict=False):
            raise PermissionError("Unexpected desktop profile")
        folder = _base() / "vision-policy"
        env = _environment(folder)
        os.environ.clear()
        os.environ.update(env)

        script_path = Path(script_str).resolve(strict=True)
        for extra in (str(folder / "packages"), str(script_path.parent.parent)):
            if extra not in sys.path:
                sys.path.insert(0, extra)

        if not c.windll.kernel32.SetDllDirectoryW(None):
            raise c.WinError()

        def offline(*a, **kw):
            raise RuntimeError("Offline only")

        socket.socket.connect = socket.socket.connect_ex = socket.create_connection = offline
        import urllib.request

        urllib.request.urlopen = offline

        torch_mod = None
        try:
            import torch as _torch

            torch_mod = _torch
            torch_mod.set_num_threads(_cpu_thread_limit())
            try:
                torch_mod.set_num_interop_threads(1)
            except Exception:
                pass
        except Exception:
            pass

        selected_device, gpu_lock = _select_worker_device(device, script_path.stem, torch_mod)
        used_fallback = False

        sys.stdout = io.StringIO()
        sys.stderr = io.StringIO()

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


def _has_task_data(root: Path, input_root: Path, task_key: str) -> bool:
    if task_key == "ui":
        return bool(_list_safe_manifests(input_root))
    if task_key == "navigation":
        try:
            sess_dir = _safe_child(root, "sessions")
        except ValueError:
            return False
        return bool(_list_safe_manifests(sess_dir))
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
    if report.get("status") == "insufficient":
        return None
    key = task["key"]
    formatted = _FORMATTERS[key](report, None)
    if not formatted or "표본 부족" in formatted:
        return None
    try:
        model_path = _safe_child(task_out, "model.pt")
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
    if key in ("ui", "navigation"):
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

    return None


def _state_reusable(
    prev_state: dict | None,
    fingerprint: str,
    task_out: Path,
    existing_report: dict | None,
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
            actual_sha = _file_sha256(_safe_child(task_out, "model.pt"))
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
    if cancel.is_set():
        return {}
    if out_root is None and not is_default_training_root(root):
        return {}
    if not available():
        if log is not None:
            log("보조 시험 건너뜀 (로컬 실행 환경 없음)")
        return {}

    with _RUN_LOCK:
        if cancel.is_set():
            return {}
        base_out = output_root(root, out_root=out_root)
        results: dict[str, dict] = {}
        scripts_dir = _script_dir()

        for task in COMPANION_TASKS:
            if cancel.is_set():
                break
            key = task["key"]
            label = task["label"]
            try:
                script_path = _safe_child(scripts_dir, task["script"])
                if not script_path.is_file():
                    msg = f"보조 시험 건너뜀 ({label}: 스크립트 없음)"
                    _logger.warning("%s", msg)
                    if log is not None:
                        log(msg)
                    results[key] = {"status": "skipped"}
                    continue
                task_out = _safe_child(base_out, task["subdir"])
                input_root = _task_input_root(root, key)
                fingerprint = _recording_fingerprint(root, key, script_path)
                prev_state = _read_task_state(task_out)
                existing_report = _read_task_report(task_out, task["reports"])
                if _state_reusable(prev_state, fingerprint, task_out, existing_report):
                    results[key] = {"status": "reused", "out": str(task_out)}
                    continue

                if prev_state is None or prev_state.get("schema") != _STATE_SCHEMA:
                    adopted_sha = _can_adopt_existing_report(root, input_root, task, task_out, script_path)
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
                        continue

                if not _has_task_data(root, input_root, key):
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
                    continue

                if status is not None and not cancel.is_set():
                    status(f"보조 시험 실행 중 ({label})")
                task_device = _task_device(key, device)
                timeout = float(task.get("timeout", _DEFAULT_WORKER_TIMEOUT))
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
                    model_sha = _file_sha256(_safe_child(task_out, "model.pt"))
                    state_payload = {
                        "schema": _STATE_SCHEMA,
                        "fingerprint": fingerprint,
                        "ok": True,
                        "insufficient": report.get("status") == "insufficient",
                        "timestamp": time(),
                    }
                    if model_sha is not None:
                        state_payload["model_sha256"] = model_sha
                    _write_json_atomic(_safe_child(task_out, _STATE_FILE), state_payload)
                    results[key] = {"status": "ran", "out": str(task_out)}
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


_FORMATTERS = {
    "ui": _format_ui,
    "navigation": _format_navigation,
    "quest": _format_quest,
}


def format_companion_lines(root: Path, out_root: Path | None = None) -> list[str]:
    try:
        base_out = output_root(root, out_root=out_root)
    except RuntimeError:
        return []
    if not base_out.is_dir():
        return []
    lines = []
    for task in COMPANION_TASKS:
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
