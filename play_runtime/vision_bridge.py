"""Local screen policy worker. The UI never imports the ML runtime."""
import ctypes as c
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import socket
import struct
import subprocess
import sys
import tempfile
import threading
from time import monotonic, time
from typing import Callable


def _base():
    return Path(os.environ["LOCALAPPDATA"]) / "Poe2Guide"


def _python():
    return _base() / "detector-lab/.venv/Scripts/pythonw.exe"


def _source():
    return (Path(sys._MEIPASS) / "play_runtime/vision_policy.py"
            if hasattr(sys, "_MEIPASS") else Path(__file__).with_name("vision_policy.py"))


def _scripts_ready():
    script = _source()
    return script.is_file() and script.with_name("vision_bridge.py").is_file()


_TRAIN_MODES = ("train", "train_teacher", "train_auto", "train_teacher_auto")
_QUARANTINE_FILE = "vision_quarantine.json"
_REGRESSION_POLICY_VERSION = "v2_composite"
_MIN_BISECT_SESSIONS = 16


def _limits(mode):
    if mode not in _TRAIN_MODES:
        return {}, 0
    return dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                NUMEXPR_NUM_THREADS="1"), 0x4000  # BELOW_NORMAL_PRIORITY_CLASS


def available() -> bool:
    return (sys.platform == "win32" and bool(os.environ.get("LOCALAPPDATA"))
            and _python().is_file() and _scripts_ready()
            and (_base() / "detector-lab/.venv/Lib/site-packages/torch/__init__.py").is_file()
            and (_base() / "vision-policy/packages/torchvision/__init__.py").is_file())


def _digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def _valid_metrics(m):
    if not isinstance(m, dict):
        return False
    if "regressed" in m and type(m["regressed"]) is not bool:
        return False
    if m.get("regressed") is True or type(m["promoted"]) is not bool:
        return False
    train, val = m["train_sessions"], m["validation_sessions"]
    if not all(isinstance(s, list) and s and all(isinstance(x, str) and x.strip() for x in s)
               for s in (train, val)):
        return False
    if {x.casefold() for x in train}.intersection(x.casefold() for x in val):
        return False
    total = m["validation_frames"]
    if type(total) is not int or total <= 0:
        return False
    for key in ("active_frames", "mouse_frames", "attacks", "dodges"):
        if type(m[key]) is not int or not 0 <= m[key] <= total:
            return False
    for key in ("active_accuracy", "baseline", "attack_precision", "attack_recall", "dodge_recall"):
        if type(m[key]) not in (int, float) or not 0 <= m[key] <= 1:
            return False
    err, center = m["cursor_error"], m["center_error"]
    if m["mouse_frames"] == 0:
        return err is None and center is None
    return (type(err) in (int, float) and 0 <= err <= 1.415
            and type(center) in (int, float) and 0 <= center <= 1.415)


def _qualified(m):
    if not _valid_metrics(m):
        return False
    for key, minimum in (("active_frames", 100), ("mouse_frames", 30),
                         ("attacks", 30), ("dodges", 10)):
        if m[key] < minimum:
            return False
    return (m["promoted"] is True and m["active_accuracy"] >= .85
            and m["active_accuracy"] > m["baseline"]
            and min(m["attack_precision"], m["attack_recall"]) >= .85
            and m["dodge_recall"] >= .7 and m["cursor_error"] <= .12
            and m["cursor_error"] < .8 * m["center_error"])


def _load_verified_metrics(model_dir: Path):
    try:
        report = model_dir / "metrics.json"
        path = model_dir / "candidate.pt"
        if not (report.is_file() and path.is_file()
                and 0 < report.stat().st_size <= 1048576
                and path.stat().st_size > 0):
            return None
        m = json.loads(report.read_text(encoding="utf8"))
        if not isinstance(m, dict):
            return None
        sha = m.get("sha256")
        if not isinstance(sha, str) or not sha.strip() or sha != _digest(path):
            return None
        return m if _valid_metrics(m) else None
    except (OSError, KeyError, TypeError, ValueError, RecursionError):
        return None


def model_ready(model_dir: Path) -> bool:
    m = _load_verified_metrics(model_dir)
    return m is not None and _qualified(m)


def practice_ready(model_dir: Path) -> bool:
    m = _load_verified_metrics(model_dir)
    return m is not None and m["promoted"] is False and not _qualified(m)


def _train_policy(policy, root, stage, torch, progress=None, *, teacher=False, manual=None):
    train = policy["train"]
    namespace = train.__globals__
    features = namespace["_features"]
    cap = 2 if (root / "vision_background.flag").is_file() else 8

    def bounded(net, frames, device):
        if len(frames) <= cap:
            return features(net, frames, device)
        return torch.cat([features(net, frames[i:i+cap], device)
                          for i in range(0, len(frames), cap)])

    namespace["_features"] = bounded
    try:
        options = {} if progress is None else dict(progress=progress)
        if teacher is True:
            options["teacher"] = True
        if manual is not None:
            options["manual"] = manual
        return train(root, stage, "cuda", **options)
    finally:
        namespace["_features"] = features


def _elevated():
    # Read-only TokenElevation. Fail closed if the query fails.
    from ctypes import wintypes as w
    api = c.WinDLL("advapi32", use_last_error=True)
    token = w.HANDLE()
    if not api.OpenProcessToken(w.HANDLE(-1), 8, c.byref(token)):
        raise c.WinError(c.get_last_error())
    try:
        value = w.DWORD()
        if not api.GetTokenInformation(token, 20, c.byref(value), c.sizeof(value),
                                       c.byref(w.DWORD())):
            raise c.WinError(c.get_last_error())
        return bool(value.value or c.windll.shell32.IsUserAnAdmin())
    finally:
        c.windll.kernel32.CloseHandle(token)


def _desktop_application(com):
    from win32com.client import VARIANT, Dispatch
    from win32com.shell import shell
    windows = Dispatch("Shell.Application").Windows()
    hwnd = VARIANT(com.VT_BYREF | com.VT_I4, 0)
    # CSIDL_DESKTOP, SWC_DESKTOP, SWFO_NEEDDISPATCH
    # Invoke directly so generated wrappers cannot omit the out HWND.
    dispatch = windows._oleobj_
    find = dispatch.GetIDsOfNames("FindWindowSW")
    desktop = dispatch.Invoke(find, 0, com.DISPATCH_METHOD, True,
                              VARIANT(com.VT_BYREF | com.VT_VARIANT, 0),
                              VARIANT(com.VT_BYREF | com.VT_VARIANT, com.Empty),
                              8, hwnd, 1)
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
        background = view.GetItemObject(0, com.IID_IDispatch)  # SVGIO_BACKGROUND
        return Dispatch(background).Application
    except (AttributeError, TypeError, com.com_error):
        # Some pywin32 builds lack the native shell view wrappers.
        return desktop.Document.Application


def _desktop_execute(exe, params, cwd):
    import pythoncom
    pythoncom.CoInitializeEx(pythoncom.COINIT_APARTMENTTHREADED)
    try:
        app = _desktop_application(pythoncom)
        try:
            app.ShellExecute(exe, params, cwd, "open", 0)
        except Exception as error:
            error.stage = "shell_execute"
            raise
        finally:
            del app
    finally:
        pythoncom.CoUninitialize()


def _launch(args, env):
    stage = "elevation"
    try:
        elevated = _elevated()
        exe = _python()
        if not exe.is_absolute():
            raise ValueError("Absolute worker path required")
        args = ["-I", "-B", "-X", "utf8", *args]
        if elevated:
            stage = "desktop"
            _desktop_execute(str(exe), subprocess.list2cmdline(args), str(_base()))
            return None  # Explorer supplies no trusted process handle.
        stage = "launch"
        return subprocess.Popen([str(exe), *args], cwd=_base(), env=env,
                                creationflags=subprocess.CREATE_NO_WINDOW | _limits(args[-2])[1],
                                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
    except Exception as error:
        error.stage = getattr(error, "stage", stage)
        raise


def _environment(mode, folder):
    env = {k: os.environ[k] for k in ("SystemRoot", "TEMP", "TMP", "USERPROFILE",
                                     "USERNAME", "LOCALAPPDATA", "APPDATA", "ProgramData")
           if k in os.environ}
    env.update(PATH=str(Path(env["SystemRoot"]) / "System32"),
               TORCH_HOME=str(folder / "torch"),
               TORCHINDUCTOR_CACHE_DIR=str(folder / "torchinductor"))
    env.update(_limits(mode)[0])
    return env


def _watch_training(sock, commit, keepalive=None):
    try:
        while True:
            op = sock.recv(1)
            if op == b"C":
                commit.set()
                return
            if op == b"K":
                if keepalive is not None:
                    keepalive.set()
                continue
            break
    except OSError:
        pass
    os._exit(1)


def _wait_commit(commit, keepalive, timeout=15):
    while True:
        keepalive.clear()
        if commit.wait(timeout):
            return True
        if commit.is_set():
            return True
        if not keepalive.is_set():
            return False


def _ppo_payload(request):
    if not isinstance(request, dict):
        raise ValueError()
    if request.get("op") == "act" and request.keys() == {"op", "obs", "mask"}:
        obs, mask = request["obs"], request["mask"]
        if not (isinstance(obs, list) and len(obs) == 12
                and all(type(x) in (int, float) for x in obs)
                and isinstance(mask, list) and len(mask) == 3 and any(mask)
                and all(type(x) is bool for x in mask)):
            raise ValueError()
    elif request.get("op") == "route_act" and request.keys() == {"op", "obs", "mask"}:
        obs, mask = request["obs"], request["mask"]
        if not (isinstance(obs, list) and len(obs) == 12
                and all(type(x) in (int, float) for x in obs)
                and isinstance(mask, list) and len(mask) == 8 and any(mask)
                and all(type(x) is bool for x in mask)):
            raise ValueError()
    elif request.get("op") in ("learn", "route_learn") and request.keys() == {"op", "decisions", "rewards"}:
        for key in ("decisions", "rewards"):
            rows = request[key]
            if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
                raise ValueError()
        if not request["decisions"]:
            raise ValueError()
    else:
        raise ValueError()
    data = json.dumps(request, allow_nan=False, separators=(",", ":")).encode()
    if len(data) > 1048576:
        raise ValueError()
    return data


def _ppo_result(request, result):
    if not isinstance(result, dict) or result.get("ok") is not True:
        return {"ok": False}
    if not isinstance(result.get("policy_id"), str) or not result["policy_id"].strip():
        raise ValueError()
    def number(x):
        return type(x) in (int, float) and math.isfinite(x)
    if request["op"] == "act":
        a, p = result["action"], result["probabilities"]
        if not (type(a) is int and 0 <= a < 3 and request["mask"][a]
                and isinstance(p, list) and len(p) == 3
                and all(number(x) and 0 <= x <= 1 for x in p)
                and number(result["old_logprob"])):
            raise ValueError()
        fields = ("action", "probabilities", "old_logprob")
    elif request["op"] == "route_act":
        a, p = result["action"], result["probabilities"]
        if not (type(a) is int and 0 <= a < 8 and request["mask"][a]
                and isinstance(p, list) and len(p) == 8
                and all(number(x) and 0 <= x <= 1 for x in p)
                and number(result["old_logprob"])
                and type(result.get("learnable")) is bool
                and type(result.get("legal_count")) is int):
            raise ValueError()
        fields = ("action", "probabilities", "old_logprob", "learnable", "legal_count")
    else:
        fields = ("before", "after", "policy_loss", "value_loss")
        if not (all(number(result[k]) for k in fields)
                and 0 <= result["before"] <= 1 and 0 <= result["after"] <= 1):
            raise ValueError()
    return {k: result[k] for k in ("ok", "policy_id", *fields)}


def _load_ppo(script, digest):
    import importlib.util
    import types
    root = Path(script).resolve().parent.parent
    for package, names in (("tools", ("poe2_rollout", "poe2_ppo")),
                           ("play_runtime", ("vision_route_policy", "vision_ppo_worker"))):
        parent = types.ModuleType(package)
        parent.__path__ = []
        sys.modules[package] = parent
        for name in names:
            path = root / package / (name + ".py")
            if name == "vision_route_policy" and not path.exists():
                continue
            if path.resolve() != path or not path.is_file():
                raise ValueError()
            spec = importlib.util.spec_from_file_location(package + "." + name, path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            setattr(parent, name, module)
            exec(compile(path.read_bytes(), str(path), "exec"), module.__dict__)
    return module.Worker(Path.cwd() / "training", digest)


class _PpoRpc:
    def __init__(self, script, digest):
        self.script = script
        self.digest = digest
        self.worker = None

    def read(self, stream):
        size, = struct.unpack("!I", stream.read(4))
        if size > 1048576:
            raise ValueError()
        data = stream.read(size)
        if len(data) != size:
            raise EOFError()
        try:
            request = json.loads(data)
            _ppo_payload(request)
            if self.worker is None:
                self.worker = _load_ppo(self.script, self.digest)
            result = _ppo_result(request, self.worker.request(request))
            if len(json.dumps(result, allow_nan=False)) <= 1048576:
                return result
        except Exception:
            pass
        return {"ok": False}


def _child_main():
    import ctypes, os, sys, socket, json, struct, tempfile, hashlib, shutil
    from pathlib import Path
    if _elevated() or not sys.flags.isolated:
        sys.exit(2)
    port, nonce, mode, script = sys.argv[1:]
    teacher = mode in ("train_teacher", "train_teacher_auto")
    automatic = mode in ("train_auto", "train_teacher_auto")
    if mode in _TRAIN_MODES:
        mode = "train"
    s = socket.create_connection(('127.0.0.1', int(port)), 5)
    s.sendall(bytes.fromhex(nonce))
    if s.recv(1) != b"A":
        sys.exit(2)
    s.settimeout(None)
    def send(obj):
        data = json.dumps(obj, allow_nan=False).encode()
        s.sendall(struct.pack('!I', len(data)) + data)
    phase = "environment"
    if mode == "train":
        def failed(kind, error, tb):
            send({"worker_error": _details(phase, error)})
        sys.excepthook = failed
        commit = threading.Event()
        keepalive = threading.Event()
        threading.Thread(target=_watch_training, args=(s, commit, keepalive), daemon=True).start()
    if Path.cwd() != _base():
        raise PermissionError("Unexpected desktop profile")
    folder = _base() / "vision-policy"
    env = _environment(mode, folder)
    os.environ.clear()
    os.environ.update(env)
    sys.path.insert(0, str(folder / "packages"))
    phase = "imports"
    # Clear the frozen parent's DLL directory in this interpreter only.
    if not ctypes.windll.kernel32.SetDllDirectoryW(None):
        raise ctypes.WinError()
    def offline(*a, **kw):
        raise RuntimeError('Offline only')
    socket.socket.connect = socket.socket.connect_ex = socket.create_connection = offline
    import urllib.request
    urllib.request.urlopen = offline
    import runpy
    import torch
    torch.set_num_threads(1 if mode == 'train' else 4)
    phase = "policy"
    policy = runpy.run_path(script)
    target = folder / 'candidate.pt'
    if mode == 'train':
        folder.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            stage = Path(tmp)
            phase = "train"
            def progress(percent, detail):
                send(dict(progress=percent, detail=detail))
            _train_policy(policy, Path.cwd() / 'training', stage, torch, progress,
                          teacher=teacher, manual=False if automatic else None)
            phase = "report"
            model, report = stage / target.name, stage / 'metrics.json'
            m = json.loads(report.read_text(encoding='utf8'))
            if m.get('skipped') is True:
                send(m)
                sys.exit(0)
            if m.get('regressed') is True:
                send(m)
                sys.exit(0)
            if not model.stat().st_size or type(m['promoted']) is not bool:
                sys.exit(3)
            m['sha256'] = hashlib.sha256(model.read_bytes()).hexdigest()
            report.write_text(json.dumps(m, allow_nan=False, indent=2), encoding='utf8')
            send(m)
            if _wait_commit(commit, keepalive, 15):
                phase = "publish"
                backup = stage / 'previous'
                if target.exists():
                    shutil.copyfile(target, backup)
                model.replace(target)
                try:
                    report.replace(folder / report.name)
                except Exception:
                    if backup.exists():
                        backup.replace(target)
                    else:
                        target.unlink()
                    raise
                send(True)
    else:
        import numpy as np
        import io
        raw = target.read_bytes()
        model = policy['VisionPolicy'](io.BytesIO(raw), 'cuda')
        model.predict(np.zeros((576, 960, 3), dtype=np.uint8))
        model.reset()
        digest = hashlib.sha256(raw).hexdigest()
        send(digest)
        rpc = _PpoRpc(script, digest)
        del raw
        with s.makefile('rb') as stream:
            while True:
                op = stream.read(1)
                if op == b'R':
                    model.reset()
                    send(True)
                elif op == b'L':
                    send(rpc.read(stream))
                elif op == b'E':
                    frame = np.frombuffer(stream.read(576*960*3), np.uint8).reshape(576,960,3)
                    send(model.encode(frame))
                elif op == b'P':
                    frame = np.frombuffer(stream.read(576*960*3), np.uint8).reshape(576,960,3)
                    send(model.predict(frame))
                else:
                    break


def _job():
    # JOBOBJECT_EXTENDED_LIMIT_INFORMATION, Windows x64
    kernel = c.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.restype = c.c_void_p
    job = c.c_void_p(kernel.CreateJobObjectW(None, None))
    if not job.value:
        raise c.WinError(c.get_last_error())
    info = c.create_string_buffer(144)
    struct.pack_into("I", info, 16, 0x2000)  # KILL_ON_JOB_CLOSE
    if not kernel.SetInformationJobObject(job, 9, info, len(info)):
        code = c.get_last_error()
        kernel.CloseHandle(job)
        raise c.WinError(code)
    return job


class _Worker:
    def __init__(self, mode, cancel=None):
        self.proc = self.conn = self.job = None
        self.cancel = cancel
        self.exit_code = None
        if not available():
            raise RuntimeError("로컬 화면 학습 환경이 없습니다")
        env = _environment(mode, _base() / "vision-policy")
        stage = "listener"
        try:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                listener.listen(1)
                nonce = secrets.token_bytes(32)
                script = _source()
                args = [str(script.with_name("vision_bridge.py")),
                        str(listener.getsockname()[1]), nonce.hex(), mode, str(script)]
                stage = "launch"
                self.proc = _launch(args, env)
                if self.proc is not None:
                    stage = "job"
                    self.job = _job()
                    stage = "assign_job"
                    kernel = c.WinDLL("kernel32", use_last_error=True)
                    if not kernel.AssignProcessToJobObject(self.job, self.handle()):
                        raise c.WinError(c.get_last_error())
                stage = "connect"
                deadline = monotonic() + 15
                while True:
                    self._poll(listener, deadline)
                    try:
                        self.conn, _ = listener.accept()
                        break
                    except socket.timeout:
                        continue
                stage = "handshake"
                if not secrets.compare_digest(nonce, self._read(32, deadline)):
                    raise PermissionError("잘못된 학습 연결")
                self.send(b"A")
        except BaseException as error:
            self.close()
            error.stage = getattr(error, "stage", stage)
            error.exit_code = self.exit_code
            raise

    def handle(self):
        return c.c_void_p(int(self.proc._handle))

    def _poll(self, sock, deadline):
        if self.cancel is not None and self.cancel.is_set():
            raise InterruptedError()
        left = deadline - monotonic()
        if left <= 0:
            raise TimeoutError()
        if (self.proc is not None and sock is not self.conn
                and not c.windll.kernel32.WaitForSingleObject(self.handle(), 0)):
            raise RuntimeError("화면 학습 프로세스 시작 실패")
        sock.settimeout(min(.15, left))

    def _read(self, size, deadline):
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

    def receive(self, timeout):
        deadline = monotonic() + timeout
        size, = struct.unpack("!I", self._read(4, deadline))
        if size > 1048576:
            raise ValueError("응답 크기 초과")
        return json.loads(self._read(size, deadline))

    def send(self, data):
        self.conn.settimeout(1)
        self.conn.sendall(data)

    def close(self):
        if self.conn is not None:
            self.conn.close()
            self.conn = None
        kernel = c.windll.kernel32
        if self.proc is not None:
            handle = self.handle()
            if kernel.WaitForSingleObject(handle, 400):
                kernel.TerminateProcess(handle, 1)
            else:
                code = c.c_uint32()
                if kernel.GetExitCodeProcess(handle, c.byref(code)):
                    self.exit_code = code.value
            self.proc = None
        if self.job is not None:
            kernel.CloseHandle(self.job)
            self.job = None


_train_lock = threading.Lock()

_CAUSE = {
    "desktop": "Explorer 데스크톱 연결", "shell_execute": "Explorer 일반 권한 실행",
    "packages": "실행 파일 또는 패키지 누락", "scripts": "설치본 학습 스크립트 누락",
    "listener": "로컬 연결 준비", "job": "작업 객체 생성", "assign_job": "작업 객체 연결",
    "launch": "파이썬 실행", "elevation": "관리자 권한 확인",
    "environment": "실행 환경 구성",
    "connect": "학습 프로세스 연결", "handshake": "연결 인증", "imports": "학습 패키지 로드",
    "policy": "학습 코드 로드", "train": "모델 학습", "report": "검증 결과 확인",
    "publish": "모델 저장", "receive": "학습 결과 수신",
}


def _details(stage, error):
    return dict(stage=stage, exception=type(error).__name__,
                winerror=getattr(error, "winerror", getattr(error, "hresult", None)), errno=getattr(error, "errno", None),
                initial_winerror=getattr(error, "initial_winerror", None))


def _failure(folder, stage, error, exit_code=None):
    data = getattr(error, "child_details", None) or _details(getattr(error, "stage", stage), error)
    name = data.get("exception")
    if not isinstance(name, str) or name not in {"PermissionError", "FileNotFoundError", "ImportError", "ModuleNotFoundError",
                    "OSError", "RuntimeError", "TimeoutError", "ValueError", "TypeError", "KeyError",
                    "EOFError", "MemoryError", "OutOfMemoryError", "AttributeError", "ConnectionResetError",
                    "ArgumentError", "OverflowError", "AssertionError", "IndexError", "SyntaxError"}:
        name = "Exception"
    if isinstance(data.get("stage"), str) and data["stage"] in _CAUSE:
        stage = data["stage"]
    info = dict(stage=stage, exception=name)
    for key in ("winerror", "errno", "initial_winerror", "exit_code"):
        value = exit_code if key == "exit_code" else data.get(key)
        info[key] = value if type(value) is int else None
    reason = "시간 초과" if name == "TimeoutError" else name
    if info["winerror"] is not None:
        reason = f'WinError {info["winerror"]}'
    elif info["errno"] is not None:
        reason += f' {info["errno"]}'
    if info["exit_code"] is not None:
        reason += f' · 종료 {info["exit_code"]}'
    try:
        folder.mkdir(exist_ok=True)
        (folder / "worker_status.json").write_text(json.dumps(info), encoding="utf8")
    except OSError:
        reason += " · 진단 저장 실패"
    return f"화면 학습 실패 · {_CAUSE[stage]} ({reason})"


def _response(worker, timeout, status=None):
    deadline = monotonic() + timeout
    last = 0
    while True:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError()
        value = worker.receive(remaining)
        if isinstance(value, dict) and isinstance(value.get("worker_error"), dict):
            error = RuntimeError()
            error.child_details = value["worker_error"]
            raise error
        if not isinstance(value, dict) or "progress" not in value:
            return value
        percent, detail = value["progress"], value.get("detail")
        if (status is None or set(value) != {"progress", "detail"}
                or type(percent) is not int or not last <= percent < 99
                or not isinstance(detail, str) or not detail.strip()
                or len(detail) > 100 or not detail.isprintable() or "·" in detail):
            raise ValueError()
        if percent > last:
            status(f"학습 진행 {percent}% {detail}")
            last = percent


def _unique_names(items):
    seen, result = set(), []
    if not isinstance(items, list):
        return result
    for item in items:
        if isinstance(item, str):
            name = item.strip()
            if name and name.casefold() not in seen:
                seen.add(name.casefold())
                result.append(name)
    return result


def _batch_id(sessions, feedback_sessions):
    payload = json.dumps(
        [sorted({n.casefold() for n in sessions}), sorted({n.casefold() for n in feedback_sessions})],
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf8")
    return hashlib.sha256(payload).hexdigest()[:32]


def _read_quarantine(folder: Path):
    path = folder / _QUARANTINE_FILE
    if not path.exists():
        return dict(version=1, batches=[])
    if path.resolve(strict=True) != path or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError("Invalid quarantine store")
    raw = json.loads(path.read_text(encoding="utf8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("batches"), list):
        raise ValueError("Invalid quarantine store")
    batches = []
    for entry in raw["batches"]:
        if not isinstance(entry, dict):
            continue
        batch_id = entry.get("id")
        if not isinstance(batch_id, str) or not batch_id.strip():
            continue
        sessions = _unique_names(entry.get("sessions", []))
        feedback_sessions = _unique_names(entry.get("feedback_sessions", []))
        if not sessions and not feedback_sessions:
            continue
        rejected = []
        for sha in entry.get("rejected_baselines", []):
            if isinstance(sha, str) and sha.strip() and sha not in rejected:
                rejected.append(sha)
        item = dict(
            id=batch_id,
            sessions=sessions,
            feedback_sessions=feedback_sessions,
            rejected_baselines=rejected,
        )
        if isinstance(entry.get("reason"), str):
            item["reason"] = entry["reason"]
        if type(entry.get("rejected_at")) in (int, float) and math.isfinite(entry["rejected_at"]):
            item["rejected_at"] = entry["rejected_at"]
        if type(entry.get("last_rejected_at")) in (int, float) and math.isfinite(entry["last_rejected_at"]):
            item["last_rejected_at"] = entry["last_rejected_at"]
        batches.append(item)
    return dict(version=1, batches=batches)


def _write_quarantine(folder: Path, state: dict):
    folder.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=folder, delete=False, mode="w", encoding="utf8")
    temp = Path(stream.name)
    try:
        with stream:
            json.dump(state, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(folder / _QUARANTINE_FILE)
    finally:
        temp.unlink(missing_ok=True)


def _current_baseline_sha(folder: Path):
    report = folder / "metrics.json"
    if not report.is_file():
        return None
    try:
        data = json.loads(report.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return None
    sha = data.get("sha256") if isinstance(data, dict) else None
    return sha if isinstance(sha, str) and sha.strip() else None


def _record_rejection(folder: Path, report: dict, reason: str):
    inc = report.get("incremental")
    if not isinstance(inc, dict):
        return
    baseline_sha = inc.get("baseline_sha256")
    if not isinstance(baseline_sha, str) or not baseline_sha.strip():
        return
    current_sha = _current_baseline_sha(folder)
    if current_sha is not None and current_sha != baseline_sha:
        return
    sessions = _unique_names(inc.get("attempt_sessions", []))
    feedback_sessions = _unique_names(inc.get("attempt_feedback_sessions", []))
    if not sessions and not feedback_sessions:
        return
    state = _read_quarantine(folder)
    batches = state["batches"]
    now = time()
    retry_id = inc.get("retry_batch_id") if inc.get("mode") == "deferred_retry" else None
    target = None
    if isinstance(retry_id, str) and retry_id.strip():
        for entry in batches:
            if entry["id"] == retry_id:
                target = entry
                break
    bid = _batch_id(sessions, feedback_sessions)
    if target is None:
        for entry in batches:
            if entry["id"] == bid:
                target = entry
                break
    gate_tag = f"{baseline_sha}:{_REGRESSION_POLICY_VERSION}"
    if reason == "regressed" and len(sessions) > _MIN_BISECT_SESSIONS:
        if target is not None and target in batches:
            batches.remove(target)
        mid = len(sessions) // 2
        fb_mid = len(feedback_sessions) // 2
        halves = (
            (sessions[:mid], feedback_sessions[:fb_mid]),
            (sessions[mid:], feedback_sessions[fb_mid:]),
        )
        existing_ids = {entry["id"] for entry in batches}
        for sub_sessions, sub_fb in halves:
            if not sub_sessions and not sub_fb:
                continue
            sub_id = _batch_id(sub_sessions, sub_fb)
            if sub_id in existing_ids:
                continue
            existing_ids.add(sub_id)
            batches.append(dict(
                id=sub_id,
                sessions=sub_sessions,
                feedback_sessions=sub_fb,
                rejected_baselines=[],
                reason="bisected_from_regressed",
                rejected_at=now,
            ))
        _write_quarantine(folder, state)
        return
    if target is not None:
        if gate_tag not in target["rejected_baselines"]:
            target["rejected_baselines"].append(gate_tag)
        target["reason"] = reason
        target["last_rejected_at"] = now
    else:
        batches.append(dict(
            id=bid,
            sessions=sessions,
            feedback_sessions=feedback_sessions,
            rejected_baselines=[gate_tag],
            reason=reason,
            rejected_at=now,
        ))
    _write_quarantine(folder, state)


def _prune_quarantine_after_publish(folder: Path, report: dict):
    path = folder / _QUARANTINE_FILE
    if not path.exists():
        return
    state = _read_quarantine(folder)
    accepted_human = {n.casefold() for n in _unique_names(report.get("train_sessions", []))}
    accepted_fb = {
        n.casefold() for n in (
            _unique_names(report.get("feedback_train_sessions", []))
            + _unique_names(report.get("feedback_eval_sessions", []))
        )
    }
    inc = report.get("incremental") if isinstance(report.get("incremental"), dict) else {}
    retry_id = inc.get("retry_batch_id") if inc.get("mode") == "deferred_retry" else None
    updated = []
    changed = False
    for entry in state["batches"]:
        if retry_id and entry["id"] == retry_id:
            changed = True
            continue
        rem_sessions = [n for n in entry["sessions"] if n.casefold() not in accepted_human]
        rem_fb = [n for n in entry["feedback_sessions"] if n.casefold() not in accepted_fb]
        if len(rem_sessions) != len(entry["sessions"]) or len(rem_fb) != len(entry["feedback_sessions"]):
            changed = True
        if not rem_sessions and not rem_fb:
            changed = True
            continue
        if len(rem_sessions) != len(entry["sessions"]) or len(rem_fb) != len(entry["feedback_sessions"]):
            updated.append(dict(
                entry,
                id=_batch_id(rem_sessions, rem_fb),
                sessions=rem_sessions,
                feedback_sessions=rem_fb,
            ))
        else:
            updated.append(entry)
    if changed:
        _write_quarantine(folder, dict(version=1, batches=updated))


_ATTEMPT_REPORT_FILE = "vision_attempt_report.json"


def _save_attempt_report(folder: Path, report: dict | None, *, status: str,
                         accepted: bool, regressed: bool, teacher: bool,
                         qualified: bool = False, practice_ready_flag: bool = False,
                         error_detail: str | None = None) -> Path:
    src = report if isinstance(report, dict) else {}
    inc = src.get("incremental") if isinstance(src.get("incremental"), dict) else {}
    exam = src.get("exam") if isinstance(src.get("exam"), dict) else {}
    prior_sha = inc.get("baseline_sha256")
    if not isinstance(prior_sha, str) or not prior_sha.strip():
        prior_sha = _current_baseline_sha(folder)
    cand_sha = src.get("sha256")
    if not isinstance(cand_sha, str) or not cand_sha.strip():
        cand_sha = None

    def _safe_num(val):
        if type(val) is int:
            return val
        if type(val) is float and math.isfinite(val):
            return val
        return None

    cand_metrics = {}
    for key in (
        "active_accuracy", "baseline", "attack_precision", "attack_recall",
        "dodge_recall", "cursor_error", "center_error", "active_frames",
        "mouse_frames", "attacks", "dodges", "validation_frames",
    ):
        num = _safe_num(src.get(key))
        if num is not None:
            cand_metrics[key] = num
    if isinstance(src.get("dodge_events"), dict):
        cand_metrics["dodge_events"] = src["dodge_events"]
    if exam:
        cand_metrics["exam"] = {
            k: exam[k] for k in (
                "score", "previous_score", "action", "attack", "dodge", "aim",
                "frames", "regressed", "extra_key_only", "missing_key_only",
                "extra_key_breakdown", "per_key",
            ) if k in exam
        }

    keys_info = src.get("keys_summary")
    if not isinstance(keys_info, dict):
        prior_keys = src.get("prior_keys") if isinstance(src.get("prior_keys"), list) else None
        cand_keys = src.get("keys") if isinstance(src.get("keys"), list) else None
        added_keys = src.get("added_keys") if isinstance(src.get("added_keys"), list) else None
        if added_keys is None and prior_keys is not None and cand_keys is not None:
            added_keys = sorted(set(cand_keys) - set(prior_keys))
        keys_info = dict(prior=prior_keys, candidate=cand_keys, added=added_keys)

    payload = dict(
        attempt_id=f"attempt_{int(time())}_{secrets.token_hex(4)}",
        saved_at=time(),
        accepted=bool(accepted),
        regressed=bool(regressed),
        status=status,
        teacher=bool(teacher),
        prior_model_sha256=prior_sha,
        candidate_model_sha256=cand_sha,
        exam_id=exam.get("exam_id") if isinstance(exam.get("exam_id"), str) else None,
        validation_mode=src.get("validation_mode") if isinstance(src.get("validation_mode"), str) else None,
        best_epoch=src.get("best_epoch") if type(src.get("best_epoch")) is int else None,
        epoch_scores=src.get("epoch_scores") if isinstance(src.get("epoch_scores"), list) else [],
        regression_reasons=src.get("regression_reasons") if isinstance(src.get("regression_reasons"), list) else [],
        diagnostic_regression_reasons=(
            src.get("diagnostic_regression_reasons")
            if isinstance(src.get("diagnostic_regression_reasons"), list) else []
        ),
        prior_baseline=src.get("prior_baseline") if isinstance(src.get("prior_baseline"), dict) else None,
        candidate_metrics=cand_metrics,
        exam_diff=exam.get("exam_diff") if isinstance(exam.get("exam_diff"), dict) else None,
        keys=keys_info,
        train_frames=_safe_num(src.get("train_frames")),
        tuning_frames=_safe_num(src.get("tuning_frames")),
        qualified=bool(qualified),
        practice_ready=bool(practice_ready_flag),
    )
    if isinstance(error_detail, str) and error_detail.strip():
        payload["error"] = error_detail.strip()

    folder.mkdir(parents=True, exist_ok=True)
    target = folder / _ATTEMPT_REPORT_FILE
    stream = tempfile.NamedTemporaryFile(dir=folder, delete=False, mode="w", encoding="utf8")
    temp = Path(stream.name)
    try:
        with stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)
    return target


def _save_latest(root, report, teacher, *, report_path=None):
    def numbers(source, fields):
        return {key: source[key] for key in fields
                if type(source.get(key)) is int or
                (type(source.get(key)) is float and math.isfinite(source[key]))}

    summary = numbers(report, ("train_dodge_frames", "train_dodge_events", "train_frames", "exam"))
    if type(report.get("exam")) is bool:
        summary["exam"] = report["exam"]
    events = report.get("dodge_events")
    if isinstance(events, dict):
        selected = numbers(events, ("expected", "predicted", "matched", "precision", "recall", "f1"))
        if type(events.get("insufficient")) is bool:
            selected["insufficient"] = events["insufficient"]
        summary["dodge_events"] = selected
    if report.get("skipped") is True:
        summary["skipped"] = True
        if isinstance(report.get("skip_reason"), str):
            summary["skip_reason"] = report["skip_reason"]
    inc = report.get("incremental")
    if isinstance(inc, dict) and isinstance(inc.get("mode"), str):
        summary["incremental_mode"] = inc["mode"]
    if type(report.get("best_epoch")) is int:
        summary["best_epoch"] = report["best_epoch"]
    if isinstance(report.get("regression_reasons"), list):
        summary["regression_reasons"] = report["regression_reasons"]
    if isinstance(report.get("validation_mode"), str):
        summary["validation_mode"] = report["validation_mode"]
    if report_path is not None and (
        report.get("regressed") is True
        or any(k in summary for k in ("best_epoch", "regression_reasons", "validation_mode"))
    ):
        summary["report_path"] = str(report_path)
    summary.update(timestamp=time(), teacher=teacher, regressed=report.get("regressed") is True)
    root.mkdir(exist_ok=True)
    stream = tempfile.NamedTemporaryFile(dir=root, delete=False, mode="w", encoding="utf8")
    temp = Path(stream.name)
    try:
        with stream:
            json.dump(summary, stream, separators=(",", ":"), allow_nan=False)
        temp.replace(root / "vision_latest.json")
    finally:
        temp.unlink(missing_ok=True)


def _pair_state(folder):
    state = []
    for name in ("candidate.pt", "metrics.json"):
        path = folder / name
        try:
            st = path.stat()
            state.append((st.st_ino, st.st_mtime_ns, st.st_size))
        except FileNotFoundError:
            state.append(None)
    return tuple(state)


def _wait_publish(worker, cancel, publish_event, interval, on_wait=None):
    if on_wait is not None:
        on_wait()
    interval = max(.05, float(interval))
    next_ping = monotonic() + interval
    while not publish_event.is_set():
        if cancel.is_set():
            raise InterruptedError()
        remaining = next_ping - monotonic()
        if remaining <= 0:
            worker.send(b"K")
            next_ping = monotonic() + interval
            continue
        if publish_event.wait(min(remaining, .1)):
            break


def _skip_message(reason):
    messages = {
        "deferred_auto_skipped": "새 학습 자료가 없어 보류 자료를 자동 재시도하지 않고 기존 모델을 유지했습니다.",
        "deferred_already_retried": "새 학습 자료가 없고 보류 자료는 현재 기준 모델에서 이미 재평가해 기존 모델을 유지했습니다.",
        "no_usable_frames": "학습 가능한 새 프레임이 없어 기존 모델을 유지했습니다.",
    }
    return messages.get(reason, "새 학습 자료가 없어 기존 모델을 유지했습니다.")


def _stage_extra_recordings_safe(root: Path) -> None:
    try:
        from .recording_sources import stage_extra_recordings
        stage_extra_recordings(root, root / "sessions")
    except Exception:
        pass


def train_vision(root: Path, cancel: threading.Event, status: Callable[[str], None],
                 *, teacher: bool = False,
                 publish_event: threading.Event | None = None,
                 on_publish_wait: Callable[[], None] | None = None,
                 keepalive_interval: float = 5.0,
                 manual: bool | None = None) -> str:
    if cancel.is_set():
        return "화면 학습 중지"
    if root != _base() / "training":
        return "화면 학습 경로 또는 로컬 실행 환경을 확인하세요."
    if not available():
        return _failure(root.parent / "vision-policy", "packages" if _scripts_ready() else "scripts",
                        FileNotFoundError())
    if not _train_lock.acquire(False):
        return "이미 화면 학습 중입니다."
    worker = None
    report = None
    teacher = teacher is True
    stage = "environment"
    folder = root.parent / "vision-policy"

    def finish(result, detail, *, attempt_status, accepted,
               qualified_flag=False, practice_flag=False):
        nonlocal worker
        worker.close()
        worker = None
        saved_report_path = None
        try:
            saved_report_path = _save_attempt_report(
                folder,
                report,
                status=attempt_status,
                accepted=accepted,
                regressed=report.get("regressed") is True,
                teacher=teacher,
                qualified=qualified_flag,
                practice_ready_flag=practice_flag,
            )
        except OSError:
            pass
        try:
            _save_latest(root, report, teacher, report_path=saved_report_path)
        except OSError:
            result += " · 학습 요약 저장 실패"
        if not cancel.is_set():
            status(f"학습 진행 100% {detail}")
        return result

    try:
        baseline_pair = _pair_state(folder) if publish_event is not None else None
        status("학습 진행 0% 학습 준비")
        _stage_extra_recordings_safe(root)
        auto_mode = (manual is False) or (manual is None and publish_event is not None)
        worker_mode = (
            ("train_teacher_auto" if teacher else "train_auto")
            if auto_mode else ("train_teacher" if teacher else "train")
        )
        worker = _Worker(worker_mode, cancel)
        stage = "receive"
        report = _response(worker, 6 * 3600, status)
        if cancel.is_set():
            raise InterruptedError()
        stage = "report"
        if report.get("skipped") is True:
            return finish(
                _skip_message(report.get("skip_reason")),
                "새 자료 없음",
                attempt_status="skipped",
                accepted=False,
            )
        status("학습 진행 99% 모델 채택 검토")
        if report.get("regressed") is True:
            _record_rejection(folder, report, "regressed")
            return finish(
                "검증 성능 하락으로 기존 모델과 지표를 유지했습니다.",
                "기존 모델 유지",
                attempt_status="rejected_regression",
                accepted=False,
            )
        if type(report["promoted"]) is not bool:
            raise ValueError()
        passed = _qualified(report)
        if report["promoted"] and not passed:
            raise ValueError()
        if not passed and model_ready(folder):
            _record_rejection(folder, report, "unqualified")
            return finish(
                "검증 기준 미달로 기존 합격 모델을 유지했습니다.",
                "기존 모델 유지",
                attempt_status="rejected_unqualified",
                accepted=False,
            )
        if cancel.is_set():
            raise InterruptedError()
        if publish_event is not None:
            if _pair_state(folder) != baseline_pair:
                raise ValueError()
            _wait_publish(worker, cancel, publish_event, keepalive_interval, on_publish_wait)
            if cancel.is_set():
                raise InterruptedError()
            if _pair_state(folder) != baseline_pair:
                raise ValueError()
        worker.cancel = None
        stage = "publish"
        worker.send(b"C")
        if _response(worker, 15) is not True or _digest(folder / "candidate.pt") != report["sha256"]:
            raise ValueError()
        _prune_quarantine_after_publish(folder, report)
        if passed and model_ready(folder):
            return finish(
                "화면 학습 완료 · 별도 세션 검증 통과",
                "모델 채택 완료",
                attempt_status="accepted",
                accepted=True,
                qualified_flag=True,
                practice_flag=False,
            )
        return finish(
            "화면 학습 완료 · 검증 기준 미달로 미리보기만 가능합니다.",
            "미리보기 저장 완료",
            attempt_status="accepted",
            accepted=True,
            qualified_flag=False,
            practice_flag=practice_ready(folder),
        )
    except InterruptedError:
        try:
            _save_attempt_report(
                folder,
                report,
                status="cancelled",
                accepted=False,
                regressed=False,
                teacher=teacher,
            )
        except OSError:
            pass
        return "화면 학습 중지"
    except Exception as error:
        code = getattr(error, "exit_code", None)
        if worker is not None:
            worker.close()
            code = getattr(worker, "exit_code", None)
            worker = None
        try:
            _save_attempt_report(
                folder,
                report,
                status="failed_error",
                accepted=False,
                regressed=False,
                teacher=teacher,
                error_detail=f"{stage}:{type(error).__name__}",
            )
        except OSError:
            pass
        return _failure(folder, stage, error, code)
    finally:
        if worker:
            worker.close()
        _train_lock.release()


class Predictor:
    def __init__(self, model_dir):
        if model_dir != _base() / "vision-policy":
            raise ValueError("잘못된 화면 모델 경로")
        self.path = model_dir / "candidate.pt"
        self.digest = _digest(self.path)
        self.worker = _Worker("predict")
        try:
            if self.worker.receive(60) != self.digest:
                raise ValueError("화면 모델 변경됨")
            self.version = self._version()
            if _digest(self.path) != self.digest:
                raise ValueError("화면 모델 변경됨")
        except BaseException:
            self.close()
            raise

    def _version(self):
        st = self.path.stat()
        return st.st_ino, st.st_size, st.st_mtime_ns

    def _request(self, data):
        try:
            if self.worker.conn is None or self._version() != self.version:
                raise RuntimeError("화면 모델을 다시 열어야 합니다.")
            self.worker.send(data)
            return self.worker.receive(5)
        except BaseException:
            self.close()
            raise

    def ppo(self, request: dict) -> dict:
        try:
            data = _ppo_payload(request)
            return _ppo_result(request, self._request(b"L" + struct.pack("!I", len(data)) + data))
        except Exception:
            return {"ok": False}

    def encode(self, frame_bgr_960x576):
        frame = frame_bgr_960x576
        if frame.shape != (576, 960, 3) or frame.dtype != "uint8":
            raise ValueError("960×576 BGR 화면이 필요합니다.")
        frame = frame.copy()
        frame[245:, :435] = 0
        result = self._request(b"E" + frame.tobytes())
        if (not isinstance(result, list) or len(result) != 96
                or not all(type(x) is float and -1 <= x <= 1 for x in result)):
            raise ValueError("잘못된 화면 특징")
        return result

    def predict(self, frame_bgr_960x576):
        frame = frame_bgr_960x576
        if frame.shape != (576, 960, 3) or frame.dtype != "uint8":
            raise ValueError("960×576 BGR 화면이 필요합니다.")
        frame = frame.copy()
        frame[245:, :435] = 0
        result = self._request(b"P" + frame.tobytes())
        if isinstance(result, dict):
            keys, cursor = result.get("keys"), result.get("cursor")
            if (isinstance(keys, list) and len(keys) <= 110
                    and all(isinstance(k, str) and re.fullmatch(
                        r"move_(up|down|left|right)|mouse_(left|right|middle|x1|x2)|dodge|skill_[0-9]{1,2}", k)
                            for k in keys)
                    and isinstance(cursor, list) and len(cursor) == 2
                    and all(type(v) in (int, float) and 0 <= v <= 1
                            for v in [*cursor, result.get("confidence")])):
                return dict(keys=keys, cursor=cursor, confidence=float(result["confidence"]))
        self.close()
        raise ValueError("잘못된 화면 예측 응답")

    def reset(self):
        if self._request(b"R") is not True:
            self.close()
            raise RuntimeError("화면 모델 초기화 실패")

    def close(self):
        self.worker.close()


if __name__ == "__main__":
    _child_main()
