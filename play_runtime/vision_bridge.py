"""Local screen policy worker. The UI never imports the ML runtime."""
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import socket
import struct
import subprocess
import sys
import threading
from time import monotonic
from typing import Callable


def _base():
    return Path(os.environ["LOCALAPPDATA"]) / "Poe2Guide"


def _python():
    return _base() / "detector-lab/.venv/Scripts/python.exe"


def _source():
    return (Path(sys._MEIPASS) / "play_runtime/vision_policy.py"
            if hasattr(sys, "_MEIPASS") else Path(__file__).with_name("vision_policy.py"))


def _scripts_ready():
    script = _source()
    return script.is_file() and script.with_name("vision_bridge.py").is_file()


def _limits(mode):
    if mode != "train":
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


def _qualified(m):
    train, val = m["train_sessions"], m["validation_sessions"]
    if not all(isinstance(s, list) and s and all(isinstance(x, str) and x for x in s)
               for s in (train, val)) or set(train).intersection(val):
        return False
    for key in ("active_accuracy", "baseline", "attack_precision", "attack_recall",
                "dodge_recall", "cursor_error", "center_error"):
        if type(m[key]) not in (int, float) or not 0 <= m[key] <= 1.415:
            return False
        if key != "center_error" and m[key] > 1:
            return False
    for key, minimum in (("active_frames", 100), ("mouse_frames", 30),
                         ("attacks", 30), ("dodges", 10)):
        if not (type(m["validation_frames"]) is int and type(m[key]) is int
                and minimum <= m[key] <= m["validation_frames"]):
            return False
    return (m["promoted"] is True and m["active_accuracy"] >= .85
            and m["active_accuracy"] > m["baseline"]
            and min(m["attack_precision"], m["attack_recall"]) >= .85
            and m["dodge_recall"] >= .7 and m["cursor_error"] <= .12
            and m["cursor_error"] < .8 * m["center_error"])


def model_ready(model_dir: Path) -> bool:
    try:
        report = model_dir / "metrics.json"
        path = model_dir / "candidate.pt"
        if not (report.is_file() and path.is_file() and report.stat().st_size <= 1048576
                and path.stat().st_size > 0):
            return False
        m = json.loads(report.read_text(encoding="utf8"))
        return _qualified(m) and m["sha256"] == _digest(path)
    except (OSError, KeyError, TypeError, ValueError, RecursionError):
        return False


def _train_policy(policy, root, stage, torch):
    train = policy["train"]
    namespace = train.__globals__
    features = namespace["_features"]
    cap = 2 if (root / "vision_background.flag").is_file() else 8

    def bounded(net, frames, device):
        if len(frames) <= cap:
            return features(net, frames, device)
        return torch.cat([features(net, frames[i:i+cap], device)
                          for i in range(0, len(frames), cap)])

    # runpy returns a copy. Scope the adapter to this training invocation.
    namespace["_features"] = bounded
    try:
        return train(root, stage, "cuda")
    finally:
        namespace["_features"] = features


# Never retry with the admin token.
def _launch(args, env):
    from ctypes import wintypes as w

    class Startup(c.Structure):
        _fields_ = ([("cb", w.DWORD)] +
                    [(k, w.LPWSTR) for k in ("reserved", "desktop", "title")] +
                    [(k, w.DWORD) for k in ("x", "y", "cx", "cy", "cols", "rows", "fill", "flags")] +
                    [("show", w.WORD), ("reserved2", w.WORD),
                     ("extra", c.POINTER(c.c_ubyte))] +
                    [(k, w.HANDLE) for k in ("stdin", "stdout", "stderr")])

    class Info(c.Structure):
        _fields_ = [("process", w.HANDLE), ("thread", w.HANDLE),
                    ("pid", w.DWORD), ("tid", w.DWORD)]

    api = c.WinDLL("advapi32", use_last_error=True)
    kernel = c.WinDLL("kernel32", use_last_error=True)
    H, D, P = w.HANDLE, w.DWORD, c.c_void_p
    api.OpenProcessToken.argtypes = [H, D, c.POINTER(H)]
    api.GetTokenInformation.argtypes = [H, D, P, D, c.POINTER(D)]
    api.DuplicateTokenEx.argtypes = [H, D, P, D, D, c.POINTER(H)]
    tail = [D, P, w.LPCWSTR, c.POINTER(Startup), c.POINTER(Info)]
    api.CreateProcessWithTokenW.argtypes = [H, D, w.LPCWSTR, w.LPWSTR, *tail]
    api.CreateProcessAsUserW.argtypes = [H, w.LPCWSTR, w.LPWSTR, P, P, w.BOOL, *tail]
    kernel.CloseHandle.argtypes = [H]
    token, linked, primary, shell, process = H(), H(), H(), H(), H()

    def check(ok):
        if not ok:
            raise c.WinError(c.get_last_error())

    def query(handle, kind, value):
        check(api.GetTokenInformation(handle, kind, c.byref(value), c.sizeof(value),
                                      c.byref(w.DWORD())))
        return value.value

    def user_info(handle):
        size = D()
        api.GetTokenInformation(handle, 1, None, 0, c.byref(size))
        if c.get_last_error() != 122 or not size.value:
            raise c.WinError(c.get_last_error())
        data = c.create_string_buffer(size.value)
        check(api.GetTokenInformation(handle, 1, data, len(data), c.byref(size)))
        return data

    exe = str(_python())
    flags = subprocess.CREATE_NO_WINDOW | _limits(args[-2])[1]
    stage = "open_token"
    try:
        check(api.OpenProcessToken(w.HANDLE(-1), 8, c.byref(token)))
        stage = "elevation"
        if not query(token, 20, w.DWORD()):
            stage = "launch"
            return subprocess.Popen([exe, *args], cwd=_base(), env=env,
                                    creationflags=flags, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        stage = "linked_token"
        query(token, 19, linked)
        stage = "duplicate_token"
        # TOKEN_ASSIGN_PRIMARY | TOKEN_DUPLICATE | TOKEN_QUERY, SecurityImpersonation, TokenPrimary
        if not api.DuplicateTokenEx(linked, 0xB, None, 2, 1, c.byref(primary)):
            code = c.get_last_error()
            if code not in (5, 1314, 1346):
                raise c.WinError(code)
            # Identification-only linked handles cannot become primary tokens.
            # Require the desktop token to match the linked logon and our SID.
            stage = "shell_token"
            user = c.WinDLL("user32", use_last_error=True)
            user.GetShellWindow.restype = H
            user.GetWindowThreadProcessId.argtypes = [H, c.POINTER(D)]
            kernel.OpenProcess.argtypes = [D, w.BOOL, D]
            kernel.OpenProcess.restype = H
            api.EqualSid.argtypes = [P, P]
            pid = D()
            window = user.GetShellWindow()
            check(window)
            check(user.GetWindowThreadProcessId(window, c.byref(pid)))
            process = H(kernel.OpenProcess(0x1000, False, pid))
            check(process.value)
            check(api.OpenProcessToken(process, 0xA, c.byref(shell)))
            own, desktop = user_info(token), user_info(shell)
            # TOKEN_STATISTICS starts with TokenId and AuthenticationId (LUIDs).
            def logon(handle):
                stats = c.create_string_buffer(56)
                query(handle, 10, stats)
                return stats.raw[8:16]
            if (not api.EqualSid(P.from_buffer(own), P.from_buffer(desktop))
                    or query(shell, 12, D()) != query(token, 12, D())
                    or logon(shell) != logon(linked)):
                raise PermissionError()
            check(api.DuplicateTokenEx(shell, 0xB, None, 2, 1, c.byref(primary)))
        stage = "verify_token"
        if query(primary, 18, D()) != 3 or query(primary, 20, D()):
            raise PermissionError("일반 권한 토큰 확인 실패")
        si, pi = Startup(), Info()
        si.cb, si.flags = c.sizeof(si), 1
        stage = "environment"
        line = subprocess.list2cmdline([exe, *args])
        block = c.create_unicode_buffer("".join(f"{k}={env[k]}\0" for k in sorted(env, key=str.upper)))
        common = (flags | 0x400, block, str(_base()), c.byref(si), c.byref(pi))
        stage = "create_token"
        if not api.CreateProcessWithTokenW(primary, 0, exe, c.create_unicode_buffer(line), *common):
            code = c.get_last_error()
            if code not in (5, 1314):
                raise c.WinError(code)
            # Same verified restricted primary token, no privilege adjustment or UAC.
            stage = "create_as_user"
            try:
                check(api.CreateProcessAsUserW(primary, exe, c.create_unicode_buffer(line),
                                               None, None, False, *common))
            except OSError as error:
                error.initial_winerror = code
                raise
        kernel.CloseHandle(w.HANDLE(pi.thread))
        return w.HANDLE(pi.process)
    except Exception as error:
        error.stage = stage
        raise
    finally:
        for handle in (primary, shell, process, linked, token):
            if handle.value:
                kernel.CloseHandle(handle)


def _child_main():
    import ctypes, os, sys, socket, json, struct, tempfile, hashlib, shutil
    from pathlib import Path
    if ctypes.windll.shell32.IsUserAnAdmin():
        sys.exit(2)
    port, nonce, mode, script = sys.argv[1:]
    s = socket.create_connection(('127.0.0.1', int(port)), 5)
    s.settimeout(None)
    s.sendall(bytes.fromhex(nonce))
    def send(obj):
        data = json.dumps(obj, allow_nan=False).encode()
        s.sendall(struct.pack('!I', len(data)) + data)
    phase = "imports"
    if mode == "train":
        def failed(kind, error, tb):
            send({"worker_error": _details(phase, error)})
        sys.excepthook = failed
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
    folder = Path.cwd() / 'vision-policy'
    target = folder / 'candidate.pt'
    if mode == 'train':
        folder.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            stage = Path(tmp)
            phase = "train"
            _train_policy(policy, Path.cwd() / 'training', stage, torch)
            phase = "report"
            model, report = stage / target.name, stage / 'metrics.json'
            m = json.loads(report.read_text(encoding='utf8'))
            if m.get('regressed') is True:
                send(m)
                sys.exit(0)
            if not model.stat().st_size or type(m['promoted']) is not bool:
                sys.exit(3)
            m['sha256'] = hashlib.sha256(model.read_bytes()).hexdigest()
            report.write_text(json.dumps(m, allow_nan=False, indent=2), encoding='utf8')
            send(m)
            s.settimeout(15)
            if s.recv(1) == b'C':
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
        send(hashlib.sha256(raw).hexdigest())
        del raw
        with s.makefile('rb') as stream:
            while True:
                op = stream.read(1)
                if op == b'R':
                    model.reset()
                    send(True)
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
        base = _base()
        folder = base / "vision-policy"
        env = {k: os.environ[k] for k in ("SystemRoot", "TEMP", "TMP", "USERPROFILE",
                                         "USERNAME", "LOCALAPPDATA", "APPDATA", "ProgramData")
               if k in os.environ}
        env.update(PATH=str(Path(env["SystemRoot"]) / "System32"),
                   PYTHONPATH=str(folder / "packages"), TORCH_HOME=str(folder / "torch"),
                   TORCHINDUCTOR_CACHE_DIR=str(folder / "torchinductor"),
                   PYTHONNOUSERSITE="1", PYTHONSAFEPATH="1", PYTHONUTF8="1")
        env.update(_limits(mode)[0])
        stage = "listener"
        try:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                listener.listen(1)
                nonce = secrets.token_bytes(32)
                script = _source()
                args = ["-B", "-s", str(script.with_name("vision_bridge.py")),
                        str(listener.getsockname()[1]), nonce.hex(), mode, str(script)]
                stage = "job"
                self.job = _job()
                stage = "launch"
                self.proc = _launch(args, env)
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
        except BaseException as error:
            self.close()
            error.stage = getattr(error, "stage", stage)
            error.exit_code = self.exit_code
            raise

    def handle(self):
        return (c.c_void_p(int(self.proc._handle))
                if isinstance(self.proc, subprocess.Popen) else self.proc)

    def _poll(self, sock, deadline):
        if self.cancel is not None and self.cancel.is_set():
            raise InterruptedError()
        left = deadline - monotonic()
        if left <= 0:
            raise TimeoutError()
        if sock is not self.conn and not c.windll.kernel32.WaitForSingleObject(self.handle(), 0):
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
            if not isinstance(self.proc, subprocess.Popen):
                kernel.CloseHandle(handle)
            self.proc = None
        if self.job is not None:
            kernel.CloseHandle(self.job)
            self.job = None


_train_lock = threading.Lock()

_CAUSE = {
    "shell_token": "데스크톱 사용자 권한 확인",
    "packages": "실행 파일 또는 패키지 누락", "scripts": "설치본 학습 스크립트 누락",
    "listener": "로컬 연결 준비", "job": "작업 객체 생성", "assign_job": "작업 객체 연결",
    "launch": "파이썬 실행", "open_token": "실행 권한 조회", "elevation": "관리자 권한 확인",
    "linked_token": "일반 권한 조회", "duplicate_token": "일반 권한 토큰 복제",
    "verify_token": "일반 권한 검증", "environment": "실행 환경 구성",
    "create_token": "일반 권한 실행", "create_as_user": "일반 사용자 실행",
    "connect": "학습 프로세스 연결", "handshake": "연결 인증", "imports": "학습 패키지 로드",
    "policy": "학습 코드 로드", "train": "모델 학습", "report": "검증 결과 확인",
    "publish": "모델 저장", "receive": "학습 결과 수신",
}


def _details(stage, error):
    return dict(stage=stage, exception=type(error).__name__,
                winerror=getattr(error, "winerror", None), errno=getattr(error, "errno", None),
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


def _response(worker, timeout):
    value = worker.receive(timeout)
    if isinstance(value, dict) and isinstance(value.get("worker_error"), dict):
        error = RuntimeError()
        error.child_details = value["worker_error"]
        raise error
    return value


def train_vision(root: Path, cancel: threading.Event, status: Callable[[str], None]) -> str:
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
    stage = "environment"
    try:
        folder = root.parent / "vision-policy"
        status("로컬 화면 학습 및 별도 세션 검증 중")
        worker = _Worker("train", cancel)
        stage = "receive"
        report = _response(worker, 6 * 3600)
        stage = "report"
        if report.get("regressed") is True:
            return "검증 성능 하락으로 기존 모델과 지표를 유지했습니다."
        if type(report["promoted"]) is not bool:
            raise ValueError()
        passed = _qualified(report)
        if report["promoted"] and not passed:
            raise ValueError()
        if not passed and model_ready(folder):
            return "검증 기준 미달로 기존 합격 모델을 유지했습니다."
        if cancel.is_set():
            raise InterruptedError()
        worker.cancel = None  # finish the short publication transaction
        stage = "publish"
        worker.send(b"C")
        if _response(worker, 15) is not True or _digest(folder / "candidate.pt") != report["sha256"]:
            raise ValueError()
        if passed and model_ready(folder):
            return "화면 학습 완료 · 별도 세션 검증 통과"
        return "화면 학습 완료 · 검증 기준 미달로 미리보기만 가능합니다."
    except InterruptedError:
        return "화면 학습 중지"
    except Exception as error:
        code = getattr(error, "exit_code", None)
        if worker is not None:
            worker.close()
            code = getattr(worker, "exit_code", None)
            worker = None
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
