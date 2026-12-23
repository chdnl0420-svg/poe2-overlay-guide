import hashlib
import json
import os
import socket
import struct
import sys
import threading
from pathlib import Path
from unittest.mock import Mock

import pytest

from play_runtime import vision_companions as companions


def _setup_isolated_env(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    base = tmp_path / "Poe2Guide"
    py = base / "detector-lab/.venv/Scripts/pythonw.exe"
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_bytes(b"")
    torch_init = base / "detector-lab/.venv/Lib/site-packages/torch/__init__.py"
    torch_init.parent.mkdir(parents=True, exist_ok=True)
    torch_init.write_text("", encoding="utf-8")
    tv_init = base / "vision-policy/packages/torchvision/__init__.py"
    tv_init.parent.mkdir(parents=True, exist_ok=True)
    tv_init.write_text("", encoding="utf-8")
    training = base / "training"
    training.mkdir(parents=True, exist_ok=True)
    pkg_dir = tmp_path / "play_runtime"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "vision_companions.py",
        "vision_ui_exam.py",
        "vision_nav_exam.py",
        "vision_quest_exam.py",
    ):
        (pkg_dir / name).write_text("print('{}')\n", encoding="utf-8")
    monkeypatch.setattr(companions, "_script_dir", lambda: pkg_dir)
    monkeypatch.setattr(companions.sys, "platform", "win32")
    return base, training, pkg_dir


def _decode_frames(chunks: list[bytes]) -> list[dict]:
    raw = b"".join(chunks[1:])
    frames = []
    pos = 0
    while pos < len(raw):
        size, = struct.unpack("!I", raw[pos:pos + 4])
        pos += 4
        frames.append(json.loads(raw[pos:pos + size].decode("utf-8")))
        pos += size
    return frames


def _make_winerror_10054() -> ConnectionResetError:
    err = ConnectionResetError(10054, "An existing connection was forcibly closed by the remote host")
    err.winerror = 10054
    return err


def test_child_main_initializes_null_stdio_and_imports_cv2_numpy_before_torch_without_interop_setup(
    tmp_path, monkeypatch
):
    import builtins
    import runpy
    import socket as sock_mod
    import urllib.request

    base, training, pkg_dir = _setup_isolated_env(tmp_path, monkeypatch)
    script = pkg_dir / "vision_ui_exam.py"
    out_dir = tmp_path / "Poe2GuideExperiments" / "ui-navigation" / "ui"

    sent: list[bytes] = []

    class FakeSock:
        def sendall(self, data):
            sent.append(data)

        def recv(self, n):
            return b"A" if len(sent) == 1 else b""

        def settimeout(self, t):
            pass

    monkeypatch.chdir(base)
    monkeypatch.setattr(companions, "_elevated", lambda: False)
    monkeypatch.setattr(companions.sys, "flags", type("F", (), {"isolated": True})(), raising=False)
    monkeypatch.setattr(companions.socket, "create_connection", lambda addr, timeout: FakeSock())
    monkeypatch.setattr(companions.threading, "Thread", lambda *a, **kw: Mock(start=Mock()))
    monkeypatch.setattr(companions.c.windll.kernel32, "SetDllDirectoryW", lambda arg: 1)
    monkeypatch.setattr(companions.os, "cpu_count", lambda: 8)

    import_events: list[tuple[str, bool, bool, bool]] = []
    interop_calls = []
    thread_calls = []

    fake_cv2 = type("FakeCv2", (), {"setNumThreads": staticmethod(lambda n: None)})()
    fake_np = type("FakeNumpy", (), {})()
    fake_torch = type(
        "FakeTorch",
        (),
        {
            "cuda": type("FakeCuda", (), {"is_available": staticmethod(lambda: False)})(),
            "set_num_threads": staticmethod(lambda n: thread_calls.append(n)),
            "set_num_interop_threads": staticmethod(lambda n: (interop_calls.append(n), (_ for _ in ()).throw(RuntimeError("interop abort")))),
        },
    )()

    orig_import = builtins.__import__

    def tracked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name in ("cv2", "numpy", "torch"):
            offline_active = False
            try:
                sock_mod.create_connection(("127.0.0.1", 1))
            except RuntimeError as exc:
                offline_active = "Offline only" in str(exc)
            import_events.append((name, sys.stdout is not None, sys.stderr is not None, offline_active))
            if name == "cv2":
                return fake_cv2
            if name == "numpy":
                return fake_np
            return fake_torch
        return orig_import(name, globals, locals, fromlist, level)

    orig_connect = sock_mod.socket.connect
    orig_connect_ex = sock_mod.socket.connect_ex
    orig_create = sock_mod.create_connection
    orig_urlopen = urllib.request.urlopen
    orig_argv = list(sys.argv)
    orig_path = list(sys.path)
    orig_env = dict(companions.os.environ)
    orig_stdin, orig_stdout, orig_stderr = sys.stdin, sys.stdout, sys.stderr

    def fake_run_module(mod_name, run_name=None, alter_sys=False):
        print("safe stdout")
        print("safe stderr", file=sys.stderr)

    try:
        sys.stdin = None
        sys.stdout = None
        sys.stderr = None
        sys.argv = [
            "vision_companions.py",
            "5555",
            "ab" * 32,
            str(script),
            str(training),
            str(out_dir),
            "cpu",
        ]
        monkeypatch.setattr(builtins, "__import__", tracked_import)
        monkeypatch.setattr(runpy, "run_module", fake_run_module)
        companions._child_main()
    finally:
        sock_mod.socket.connect = orig_connect
        sock_mod.socket.connect_ex = orig_connect_ex
        sock_mod.create_connection = orig_create
        urllib.request.urlopen = orig_urlopen
        sys.argv = orig_argv
        sys.path[:] = orig_path
        companions.os.environ.clear()
        companions.os.environ.update(orig_env)
        sys.stdin, sys.stdout, sys.stderr = orig_stdin, orig_stdout, orig_stderr

    assert [name for name, _, _, _ in import_events] == ["cv2", "numpy", "torch"]
    assert all(out_ok and err_ok and off_ok for _, out_ok, err_ok, off_ok in import_events)
    assert interop_calls == []
    assert thread_calls == [4]

    frames = _decode_frames(sent)
    stages = [f["stage"] for f in frames if "stage" in f and "ok" not in f]
    assert "isolated" in stages
    assert "import_media" in stages
    assert "import_torch" in stages
    assert "module_start" in stages
    assert stages.index("isolated") < stages.index("import_media") < stages.index("import_torch") < stages.index("module_start")
    assert frames[-1] == {"ok": True}

    diag_path = out_dir / companions._WORKER_DIAG_FILE
    assert diag_path.is_file()
    diag_text = diag_path.read_text(encoding="utf-8")
    assert str(tmp_path) not in diag_text
    assert "ab" * 32 not in diag_text
    diag = json.loads(diag_text)
    assert diag["stage"] == "module_done"
    assert diag["work_started"] is True


def test_child_main_conservative_cpu_mode_forces_single_thread_and_skips_cuda_probe(
    tmp_path, monkeypatch
):
    import builtins
    import runpy
    import socket as sock_mod
    import urllib.request

    base, training, pkg_dir = _setup_isolated_env(tmp_path, monkeypatch)
    script = pkg_dir / "vision_nav_exam.py"
    out_dir = tmp_path / "Poe2GuideExperiments" / "ui-navigation" / "navigation"

    sent: list[bytes] = []

    class FakeSock:
        def sendall(self, data):
            sent.append(data)

        def recv(self, n):
            return b"A" if len(sent) == 1 else b""

        def settimeout(self, t):
            pass

    monkeypatch.chdir(base)
    monkeypatch.setattr(companions, "_elevated", lambda: False)
    monkeypatch.setattr(companions.sys, "flags", type("F", (), {"isolated": True})(), raising=False)
    monkeypatch.setattr(companions.socket, "create_connection", lambda addr, timeout: FakeSock())
    monkeypatch.setattr(companions.threading, "Thread", lambda *a, **kw: Mock(start=Mock()))
    monkeypatch.setattr(companions.c.windll.kernel32, "SetDllDirectoryW", lambda arg: 1)
    monkeypatch.setattr(companions.os, "cpu_count", lambda: 16)

    select_spy = Mock(side_effect=AssertionError("CUDA probe must not run in conservative_cpu"))
    monkeypatch.setattr(companions, "_select_worker_device", select_spy)

    cv2_threads = []
    torch_threads = []
    env_at_torch = {}

    fake_cv2 = type("FakeCv2", (), {"setNumThreads": staticmethod(lambda n: cv2_threads.append(n))})()
    fake_np = type("FakeNumpy", (), {})()
    fake_torch = type(
        "FakeTorch",
        (),
        {"set_num_threads": staticmethod(lambda n: torch_threads.append(n))},
    )()

    orig_import = builtins.__import__

    def tracked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "cv2":
            return fake_cv2
        if name == "numpy":
            return fake_np
        if name == "torch":
            env_at_torch.update(os.environ)
            return fake_torch
        return orig_import(name, globals, locals, fromlist, level)

    orig_connect = sock_mod.socket.connect
    orig_connect_ex = sock_mod.socket.connect_ex
    orig_create = sock_mod.create_connection
    orig_urlopen = urllib.request.urlopen
    orig_argv = list(sys.argv)
    orig_path = list(sys.path)
    orig_env = dict(companions.os.environ)
    orig_stdin, orig_stdout, orig_stderr = sys.stdin, sys.stdout, sys.stderr
    seen_device = []

    def fake_run_module(mod_name, run_name=None, alter_sys=False):
        seen_device.append(sys.argv[sys.argv.index("--device") + 1])

    try:
        sys.argv = [
            "vision_companions.py",
            "5555",
            "cd" * 32,
            str(script),
            str(training),
            str(out_dir),
            "auto",
            "conservative_cpu",
        ]
        monkeypatch.setattr(builtins, "__import__", tracked_import)
        monkeypatch.setattr(runpy, "run_module", fake_run_module)
        companions._child_main()
    finally:
        sock_mod.socket.connect = orig_connect
        sock_mod.socket.connect_ex = orig_connect_ex
        sock_mod.create_connection = orig_create
        urllib.request.urlopen = orig_urlopen
        sys.argv = orig_argv
        sys.path[:] = orig_path
        companions.os.environ.clear()
        companions.os.environ.update(orig_env)
        sys.stdin, sys.stdout, sys.stderr = orig_stdin, orig_stdout, orig_stderr

    select_spy.assert_not_called()
    assert seen_device == ["cpu"]
    assert cv2_threads == [1]
    assert torch_threads == [1]
    assert env_at_torch["OMP_NUM_THREADS"] == "1"
    assert env_at_torch["MKL_NUM_THREADS"] == "1"
    assert env_at_torch["OPENBLAS_NUM_THREADS"] == "1"
    assert env_at_torch["NUMEXPR_NUM_THREADS"] == "1"
    assert env_at_torch["CUDA_VISIBLE_DEVICES"] == ""
    assert env_at_torch["POE2_COMPANION_DEVICE"] == "cpu"
    assert env_at_torch["KMP_DUPLICATE_LIB_OK"] == "TRUE"
    assert _decode_frames(sent)[-1] == {"ok": True}


def test_run_worker_retries_once_on_pre_work_10054_reset_with_conservative_cpu(tmp_path, monkeypatch):
    _, training, pkg_dir = _setup_isolated_env(tmp_path, monkeypatch)
    script = pkg_dir / "vision_nav_exam.py"
    task_out = tmp_path / "Poe2GuideExperiments" / "ui-navigation" / "navigation"
    attempts = []

    class FakeWorker:
        def __init__(self, target_script, root, out_dir, device="cpu", cancel=None, *, conservative_cpu=False):
            attempts.append((device, conservative_cpu))
            self.stage = "import_torch" if len(attempts) == 1 else "module_done"
            self.work_started = len(attempts) > 1
            self.exit_code = 0xC0000409 if len(attempts) == 1 else 0
            self.attempt_id = f"attempt{len(attempts)}"
            self.task_out = out_dir

        def receive(self, timeout):
            if len(attempts) == 1:
                raise companions._WorkerCrashError(
                    "disconnected",
                    stage="import_torch",
                    work_started=False,
                    error_kind="ConnectionResetError",
                    winerror=10054,
                    retryable=True,
                )
            return {"ok": True}

        def close(self):
            pass

    monkeypatch.setattr(companions, "_Worker", FakeWorker)
    res = companions._run_worker(script, training, task_out, threading.Event(), device="auto", timeout=30.0)
    assert res["ok"] is True
    assert attempts == [("auto", False), ("cpu", True)]

    diag = json.loads((task_out / companions._WORKER_DIAG_FILE).read_text(encoding="utf-8"))
    assert len(diag["events"]) == 2
    assert diag["events"][0]["stage"] == "import_torch"
    assert diag["events"][0]["winerror"] == 10054
    assert diag["events"][0]["exit_code"] == "0xc0000409"
    assert diag["events"][0]["outcome"] == "retry_scheduled"
    assert diag["events"][1]["outcome"] == "recovered_conservative_cpu"


def test_run_worker_retries_once_only_and_surfaces_unmasked_error_on_double_failure(tmp_path, monkeypatch):
    _, training, pkg_dir = _setup_isolated_env(tmp_path, monkeypatch)
    script = pkg_dir / "vision_ui_exam.py"
    task_out = tmp_path / "Poe2GuideExperiments" / "ui-navigation" / "ui"
    attempts = []

    class AlwaysFailWorker:
        def __init__(self, target_script, root, out_dir, device="cpu", cancel=None, *, conservative_cpu=False):
            attempts.append((device, conservative_cpu))
            self.stage = "handshake" if len(attempts) == 1 else "import_torch"
            self.work_started = False
            self.exit_code = 0xC0000409
            self.attempt_id = f"fail{len(attempts)}"
            self.task_out = out_dir
            if len(attempts) == 1:
                raise companions._WorkerCrashError(
                    "handshake reset",
                    stage="handshake",
                    exit_code=0xC0000409,
                    work_started=False,
                    error_kind="EOFError",
                    retryable=True,
                )

        def receive(self, timeout):
            raise companions._WorkerCrashError(
                "import reset",
                stage="import_torch",
                work_started=False,
                error_kind="ConnectionResetError",
                winerror=10054,
                retryable=True,
            )

        def close(self):
            pass

    monkeypatch.setattr(companions, "_Worker", AlwaysFailWorker)
    with pytest.raises(RuntimeError) as exc_info:
        companions._run_worker(script, training, task_out, threading.Event(), device="cpu", timeout=30.0)

    assert attempts == [("cpu", False), ("cpu", True)]
    msg = str(exc_info.value)
    assert "import_torch" in msg
    assert "10054" in msg
    assert "0xc0000409" in msg
    assert str(tmp_path) not in msg


def test_run_worker_never_retries_after_module_start_via_ipc_or_sidecar(tmp_path, monkeypatch):
    _, training, pkg_dir = _setup_isolated_env(tmp_path, monkeypatch)
    script = pkg_dir / "vision_nav_exam.py"
    task_out = tmp_path / "Poe2GuideExperiments" / "ui-navigation" / "navigation"
    ipc_attempts = []

    class PostStartIpcWorker:
        def __init__(self, target_script, root, out_dir, device="cpu", cancel=None, *, conservative_cpu=False):
            ipc_attempts.append((device, conservative_cpu))
            self.stage = "module_start"
            self.work_started = True
            self.exit_code = 0xC0000409
            self.attempt_id = "ipc-post-start"
            self.task_out = out_dir

        def receive(self, timeout):
            raise companions._WorkerCrashError(
                "post-start reset",
                stage="module_start",
                work_started=True,
                error_kind="ConnectionResetError",
                winerror=10054,
                retryable=True,
            )

        def close(self):
            pass

    monkeypatch.setattr(companions, "_Worker", PostStartIpcWorker)
    with pytest.raises(RuntimeError) as exc_info:
        companions._run_worker(script, training, task_out, threading.Event(), device="auto", timeout=30.0)
    assert len(ipc_attempts) == 1
    assert "module_start" in str(exc_info.value)

    sidecar_attempts = []
    task_out2 = tmp_path / "Poe2GuideExperiments" / "ui-navigation" / "ui"

    class SidecarRaceWorker:
        def __init__(self, target_script, root, out_dir, device="cpu", cancel=None, *, conservative_cpu=False):
            sidecar_attempts.append((device, conservative_cpu))
            self.stage = "import_torch"
            self.work_started = False
            self.exit_code = 0xC0000409
            self.attempt_id = "sidecar-race-id"
            self.task_out = out_dir
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / companions._WORKER_DIAG_FILE).write_text(
                json.dumps({
                    "schema": 1,
                    "last_attempt_id": self.attempt_id,
                    "stage": "module_start",
                    "work_started": True,
                }),
                encoding="utf-8",
            )

        def receive(self, timeout):
            raise companions._WorkerCrashError(
                "rst race",
                stage="import_torch",
                work_started=False,
                error_kind="ConnectionResetError",
                winerror=10054,
                retryable=True,
            )

        def close(self):
            pass

    monkeypatch.setattr(companions, "_Worker", SidecarRaceWorker)
    with pytest.raises(RuntimeError) as exc_info2:
        companions._run_worker(script, training, task_out2, threading.Event(), device="cpu", timeout=30.0)
    assert len(sidecar_attempts) == 1
    assert "module_start" in str(exc_info2.value)


class _InMemoryConn:
    def __init__(self, rx_chunks: list[bytes | BaseException]):
        self._rx = list(rx_chunks)
        self._buf = bytearray()
        self.sent = bytearray()
        self.closed = False
        self.timeout = None

    def settimeout(self, t):
        self.timeout = t

    def setsockopt(self, *args):
        return None

    def sendall(self, data: bytes):
        self.sent.extend(data)

    def recv(self, size: int) -> bytes:
        while not self._buf and self._rx:
            item = self._rx.pop(0)
            if isinstance(item, BaseException):
                raise item
            self._buf.extend(item)
        if not self._buf:
            return b""
        out = bytes(self._buf[:size])
        del self._buf[:size]
        return out

    def close(self):
        self.closed = True


class _FakeListenerFactory:
    def __init__(self, make_peer_rx):
        self._make_peer_rx = make_peer_rx
        self.pending_nonce: bytes | None = None
        self.pending_mode: str = "normal"
        self.port_seq = 40000

    def __call__(self, *args, **kwargs):
        factory = self
        factory.port_seq += 1
        port = factory.port_seq

        class _Listener:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def bind(self, addr):
                return None

            def listen(self, backlog):
                return None

            def getsockname(self):
                return ("127.0.0.1", port)

            def settimeout(self, t):
                return None

            def accept(self):
                rx = factory._make_peer_rx(factory.pending_nonce, factory.pending_mode)
                return _InMemoryConn(rx), ("127.0.0.1", port + 1)

        return _Listener()


def _frame(obj: dict) -> bytes:
    raw = json.dumps(obj).encode("utf-8")
    return struct.pack("!I", len(raw)) + raw


def test_run_worker_never_retries_after_cancellation_and_preserves_deelevation_args(tmp_path, monkeypatch):
    base, training, pkg_dir = _setup_isolated_env(tmp_path, monkeypatch)
    script = pkg_dir / "vision_ui_exam.py"
    task_out = tmp_path / "Poe2GuideExperiments" / "ui-navigation" / "ui"
    cancel = threading.Event()
    attempts = []

    class CancelDuringResetWorker:
        def __init__(self, target_script, root, out_dir, device="cpu", cancel=None, *, conservative_cpu=False):
            attempts.append(conservative_cpu)
            self.stage = "import_torch"
            self.work_started = False
            self.exit_code = None
            self.attempt_id = "cancel-id"
            self.task_out = out_dir
            self._cancel = cancel

        def receive(self, timeout):
            self._cancel.set()
            raise companions._WorkerCrashError(
                "reset on cancel",
                stage="import_torch",
                work_started=False,
                error_kind="ConnectionResetError",
                winerror=10054,
                retryable=True,
            )

        def close(self):
            pass

    orig_worker_cls = companions._Worker
    monkeypatch.setattr(companions, "_Worker", CancelDuringResetWorker)
    with pytest.raises(InterruptedError):
        companions._run_worker(script, training, task_out, cancel, device="cpu", timeout=30.0)
    assert attempts == [False]

    launched_params = []

    def make_peer_rx(nonce: bytes, mode: str):
        if mode != "conservative_cpu":
            return [nonce, _frame({"stage": "import_torch"}), _make_winerror_10054()]
        return [nonce, _frame({"stage": "module_start"}), _frame({"ok": True})]

    listener_factory = _FakeListenerFactory(make_peer_rx)

    def fake_desktop_execute(exe, params, cwd):
        launched_params.append((exe, params, cwd))
        parts = params.split()
        idx = parts.index(str(pkg_dir / "vision_companions.py"))
        listener_factory.pending_nonce = bytes.fromhex(parts[idx + 2])
        listener_factory.pending_mode = parts[idx + 7] if len(parts) > idx + 7 else "normal"

    monkeypatch.setattr(companions, "_Worker", orig_worker_cls)
    monkeypatch.setattr(companions.socket, "socket", listener_factory)
    monkeypatch.setattr(companions, "_elevated", lambda: True)
    monkeypatch.setattr(companions, "_desktop_execute", fake_desktop_execute)
    res = companions._run_worker(
        script, training, task_out, threading.Event(), device="auto", timeout=10.0
    )
    assert res["ok"] is True
    assert len(launched_params) == 2
    assert "-I -B -X utf8" in launched_params[0][1]
    assert "conservative_cpu" not in launched_params[0][1]
    assert "-I -B -X utf8" in launched_params[1][1]
    assert "conservative_cpu" in launched_params[1][1]
    assert launched_params[0][2] == str(base)


def test_real_worker_framing_empty_mock_insufficient_timeout_and_bounded_diag(tmp_path, monkeypatch):
    _, training, pkg_dir = _setup_isolated_env(tmp_path, monkeypatch)
    script = pkg_dir / "vision_ui_exam.py"
    task_out = tmp_path / "Poe2GuideExperiments" / "ui-navigation" / "ui"
    launch_count = []

    def make_peer_rx(nonce: bytes, mode: str):
        return [
            nonce,
            _frame({"stage": "env_setup"}),
            _frame({"stage": "isolated"}),
            _frame({"stage": "import_media"}),
            _frame({"stage": "import_torch"}),
            _frame({"stage": "module_start"}),
            _frame({"ok": False, "exception": "ValueError", "insufficient": True}),
        ]

    listener_factory = _FakeListenerFactory(make_peer_rx)

    def fake_launch(args, env):
        launch_count.append(list(args))
        listener_factory.pending_nonce = bytes.fromhex(args[2])
        listener_factory.pending_mode = args[7] if len(args) > 7 else "normal"
        return None

    monkeypatch.setattr(companions.socket, "socket", listener_factory)
    monkeypatch.setattr(companions, "_launch", fake_launch)
    res = companions._run_worker(script, training, task_out, threading.Event(), device="cpu", timeout=10.0)
    assert res == {"ok": False, "exception": "ValueError", "insufficient": True}
    assert len(launch_count) == 1

    assert companions._is_transport_disconnect(TimeoutError("timed out")) is False
    assert companions._is_transport_disconnect(InterruptedError()) is False
    assert companions._is_transport_disconnect(_make_winerror_10054()) is True
    assert companions._is_transport_disconnect(EOFError()) is True

    for i in range(15):
        companions._append_worker_diag_event(
            task_out,
            {
                "attempt_id": f"id-{i}",
                "attempt": 0,
                "mode": "normal",
                "device": "cpu",
                "stage": "import_torch",
                "work_started": False,
                "outcome": "failed",
                "error_kind": "ConnectionResetError",
                "winerror": 10054,
                "timestamp": float(i),
            },
        )
    diag = json.loads((task_out / companions._WORKER_DIAG_FILE).read_text(encoding="utf-8"))
    assert len(diag["events"]) <= companions._WORKER_DIAG_MAX_EVENTS
    assert diag["events"][-1]["attempt_id"] == "id-14"


def test_child_main_pre_work_import_oserror_retries_once_without_masking(tmp_path, monkeypatch):
    import builtins
    import runpy
    import socket as sock_mod
    import urllib.request

    base, training, pkg_dir = _setup_isolated_env(tmp_path, monkeypatch)
    script = pkg_dir / "vision_ui_exam.py"
    out_dir = tmp_path / "Poe2GuideExperiments" / "ui-navigation" / "ui"

    sent: list[bytes] = []

    class FakeSock:
        def sendall(self, data):
            sent.append(data)

        def recv(self, n):
            return b"A" if len(sent) == 1 else b""

        def settimeout(self, t):
            pass

    monkeypatch.chdir(base)
    monkeypatch.setattr(companions, "_elevated", lambda: False)
    monkeypatch.setattr(companions.sys, "flags", type("F", (), {"isolated": True})(), raising=False)
    monkeypatch.setattr(companions.socket, "create_connection", lambda addr, timeout: FakeSock())
    monkeypatch.setattr(companions.threading, "Thread", lambda *a, **kw: Mock(start=Mock()))
    monkeypatch.setattr(companions.c.windll.kernel32, "SetDllDirectoryW", lambda arg: 1)

    orig_import = builtins.__import__

    def failing_torch_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "cv2":
            return type("FakeCv2", (), {})()
        if name == "numpy":
            return type("FakeNumpy", (), {})()
        if name == "torch":
            raise OSError("DLL initialization failed")
        return orig_import(name, globals, locals, fromlist, level)

    orig_connect = sock_mod.socket.connect
    orig_connect_ex = sock_mod.socket.connect_ex
    orig_create = sock_mod.create_connection
    orig_urlopen = urllib.request.urlopen
    orig_argv = list(sys.argv)
    orig_path = list(sys.path)
    orig_env = dict(companions.os.environ)
    orig_stdin, orig_stdout, orig_stderr = sys.stdin, sys.stdout, sys.stderr
    run_mod_spy = Mock()

    try:
        sys.argv = [
            "vision_companions.py",
            "5555",
            "ef" * 32,
            str(script),
            str(training),
            str(out_dir),
            "cpu",
        ]
        monkeypatch.setattr(builtins, "__import__", failing_torch_import)
        monkeypatch.setattr(runpy, "run_module", run_mod_spy)
        companions._child_main()
    finally:
        sock_mod.socket.connect = orig_connect
        sock_mod.socket.connect_ex = orig_connect_ex
        sock_mod.create_connection = orig_create
        urllib.request.urlopen = orig_urlopen
        sys.argv = orig_argv
        sys.path[:] = orig_path
        companions.os.environ.clear()
        companions.os.environ.update(orig_env)
        sys.stdin, sys.stdout, sys.stderr = orig_stdin, orig_stdout, orig_stderr

    run_mod_spy.assert_not_called()
    final_payload = _decode_frames(sent)[-1]
    assert final_payload["ok"] is False
    assert final_payload["insufficient"] is False
    assert final_payload["stage"] == "import_torch"
    assert final_payload["pre_work_import_failure"] is True

    retry_calls = []

    class ImportFailThenOkWorker:
        def __init__(self, target_script, root, out_dir, device="cpu", cancel=None, *, conservative_cpu=False):
            retry_calls.append((device, conservative_cpu))
            self.stage = "import_torch"
            self.work_started = False
            self.exit_code = 0
            self.attempt_id = f"imp-{len(retry_calls)}"
            self.task_out = out_dir

        def receive(self, timeout):
            if len(retry_calls) == 1:
                return dict(final_payload)
            return {"ok": True}

        def close(self):
            pass

    monkeypatch.setattr(companions, "_Worker", ImportFailThenOkWorker)
    recovered = companions._run_worker(
        script, training, out_dir, threading.Event(), device="auto", timeout=10.0
    )
    assert recovered["ok"] is True
    assert retry_calls == [("auto", False), ("cpu", True)]


def test_real_isolated_subprocess_null_stdio_and_preload_order(tmp_path):
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    probe = (
        "import json, os, sys; "
        f"sys.path.insert(0, {str(repo_root)!r}); "
        "from pathlib import Path; "
        "from play_runtime import vision_companions as vc; "
        "orig_out = sys.stdout; "
        "sys.stdin = None; sys.stdout = None; sys.stderr = None; "
        "vc._init_worker_stdio(); "
        "stdio_ok = (sys.stdout is not None and sys.stderr is not None and sys.stdin is not None); "
        "print('pythonw safe write'); "
        "stages = []; "
        "vc._preload_worker_libraries(True, stages.append); "
        "loaded = [m for m in ('cv2', 'numpy') if m in sys.modules]; "
        "orig_out.write(json.dumps({'isolated': bool(sys.flags.isolated), 'stdio_ok': stdio_ok, 'stages': stages, 'loaded': loaded}))"
    )
    res = subprocess.run(
        [sys.executable, "-I", "-B", "-X", "utf8", "-c", probe],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
        env={
            "SystemRoot": os.environ.get("SystemRoot", r"C:\Windows"),
            "TEMP": str(tmp_path),
            "TMP": str(tmp_path),
            "LOCALAPPDATA": str(tmp_path),
            "CUDA_VISIBLE_DEVICES": "",
            "POE2_COMPANION_DEVICE": "cpu",
        },
    )
    assert res.returncode == 0, res.stderr
    data = json.loads(res.stdout)
    assert data["isolated"] is True
    assert data["stdio_ok"] is True
    assert data["stages"] == ["import_media", "import_torch"]
    assert data["loaded"] == ["cv2", "numpy"]

    not_a_dir = tmp_path / "blocked_file"
    not_a_dir.write_text("x", encoding="utf-8")
    assert companions._is_safe_dir_path(not_a_dir) is False
    companions._write_worker_stage_marker(
        not_a_dir, "aid", "import_torch", mode="normal", device="cpu"
    )
    assert not_a_dir.read_text(encoding="utf-8") == "x"
