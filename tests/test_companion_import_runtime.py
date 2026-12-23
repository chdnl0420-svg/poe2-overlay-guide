import importlib
import json
import os
import runpy
import shutil
import socket
import struct
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from play_runtime import vision_companions as companions

REPO_ROOT = Path(__file__).resolve().parent.parent

_BUNDLED_PLAY_RUNTIME_FILES = (
    "__init__.py",
    "panels.py",
    "poe2_quest_goal_matcher.py",
    "poe2_label_features.npz",
    "vision_companions.py",
    "vision_exam.py",
    "vision_exam_v2.py",
    "vision_policy.py",
    "vision_ui_exam.py",
    "vision_nav_exam.py",
    "vision_quest_exam.py",
    "vision_town_exam.py",
    "vision_activity_exam.py",
)

_POISON_SHADOW_MODULES = (
    "_overlapped",
    "asyncio",
    "unittest",
    "urllib",
    "cv2",
    "numpy",
    "torch",
)


def _worker_env(localappdata: Path) -> dict[str, str]:
    env = {
        "SystemRoot": os.environ.get("SystemRoot", r"C:\Windows"),
        "TEMP": str(localappdata),
        "TMP": str(localappdata),
        "LOCALAPPDATA": str(localappdata),
        "CUDA_VISIBLE_DEVICES": "",
        "POE2_COMPANION_DEVICE": "cpu",
        "PYTHONIOENCODING": "utf-8",
    }
    sys_root = env["SystemRoot"]
    env["PATH"] = f"{sys_root}\\System32;{sys_root}\\System32\\WindowsPowerShell\\v1.0"
    return env


def _write_fake_torch_with_overlapped_import(packages_dir: Path) -> None:
    """Synthetic pure-Python torch stub reproducing torch -> unittest.mock -> asyncio -> _overlapped."""
    torch_dir = packages_dir / "torch"
    torch_dir.mkdir(parents=True, exist_ok=True)
    (torch_dir / "__init__.py").write_text(
        "\n".join(
            [
                "from contextlib import contextmanager",
                "import asyncio.windows_events as _awe",
                "import unittest.mock as _umock",
                "import _overlapped as _ov",
                "",
                "LOADED_OVERLAPPED_FILE = getattr(_ov, '__file__', None)",
                "LOADED_AWE_FILE = getattr(_awe, '__file__', None)",
                "LOADED_MOCK_FILE = getattr(_umock, '__file__', None)",
                "_THREADS = 1",
                "",
                "class _Cuda:",
                "    @staticmethod",
                "    def is_available():",
                "        return False",
                "    @staticmethod",
                "    def empty_cache():",
                "        return None",
                "",
                "cuda = _Cuda()",
                "",
                "def set_num_threads(n):",
                "    global _THREADS",
                "    _THREADS = int(n)",
                "",
                "def get_num_threads():",
                "    return _THREADS",
                "",
                "def manual_seed(n):",
                "    return None",
                "",
                "@contextmanager",
                "def inference_mode():",
                "    yield",
                "",
                "@contextmanager",
                "def no_grad():",
                "    yield",
                "",
                "class Tensor:",
                "    pass",
                "",
                "class _Module:",
                "    pass",
                "",
                "class _NN:",
                "    Module = _Module",
                "    class functional:",
                "        pass",
                "",
                "nn = _NN()",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (torch_dir / "nn.py").write_text(
        "from torch import nn as _nn\nModule = _nn.Module\nfunctional = _nn.functional\n",
        encoding="utf-8",
    )
    nn_pkg = torch_dir / "nn"
    nn_pkg.mkdir(parents=True, exist_ok=True)
    (nn_pkg / "__init__.py").write_text(
        "class Module:\n    pass\n",
        encoding="utf-8",
    )
    (nn_pkg / "functional.py").write_text("", encoding="utf-8")


def _build_poisoned_mei_bundle(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Create a realistic PyInstaller _MEI temp extraction tree poisoned with shadow modules."""
    localappdata = tmp_path / "localappdata"
    base = localappdata / "Poe2Guide"
    packages_dir = base / "vision-policy" / "packages"
    training_root = base / "training"
    packages_dir.mkdir(parents=True, exist_ok=True)
    training_root.mkdir(parents=True, exist_ok=True)

    mei_root = tmp_path / "_MEI987654"
    pkg_dir = mei_root / "play_runtime"
    data_dir = mei_root / "data"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    for name in _BUNDLED_PLAY_RUNTIME_FILES:
        src = REPO_ROOT / "play_runtime" / name
        assert src.is_file(), f"Missing bundled source: {src}"
        shutil.copy2(src, pkg_dir / name)

    shutil.copy2(REPO_ROOT / "quest_tracker_ocr.py", mei_root / "quest_tracker_ocr.py")
    shutil.copy2(REPO_ROOT / "data" / "acts_zones.json", data_dir / "acts_zones.json")

    # Poison _MEI root with synthetic shadow modules (no actual native code).
    for mod_name in _POISON_SHADOW_MODULES:
        (mei_root / f"{mod_name}.py").write_text(
            f"raise ImportError('POISONED_MEI_SHADOW:{mod_name}')\n",
            encoding="utf-8",
        )
    # Synthetic foreign CPython DLL marker (non-matching ABI version, dummy non-native bytes).
    foreign_minor = 12 if sys.version_info.minor != 12 else 14
    (mei_root / f"python3{foreign_minor}.dll").write_bytes(b"NOT_A_REAL_DLL")

    # Unallowlisted root and play_runtime modules that must never load.
    (mei_root / "evil_root.py").write_text(
        "raise RuntimeError('POISONED_MEI_EVIL_ROOT')\n",
        encoding="utf-8",
    )
    (pkg_dir / "evil_sub.py").write_text(
        "raise RuntimeError('POISONED_MEI_EVIL_SUB')\n",
        encoding="utf-8",
    )
    (pkg_dir / "_overlapped.py").write_text(
        "raise ImportError('POISONED_PKG_OVERLAPPED')\n",
        encoding="utf-8",
    )
    (pkg_dir / "vision_ui_exam.pyd").write_bytes(b"NOT_A_REAL_PYD")

    _write_fake_torch_with_overlapped_import(packages_dir)
    return localappdata, mei_root, packages_dir, training_root


def _decode_frames(chunks: list[bytes]) -> list[dict]:
    raw = b"".join(chunks[1:])
    frames = []
    pos = 0
    while pos < len(raw):
        (size,) = struct.unpack("!I", raw[pos : pos + 4])
        pos += 4
        frames.append(json.loads(raw[pos : pos + size].decode("utf-8")))
        pos += size
    return frames


def test_child_main_poisoned_mei_never_adds_extraction_root_or_loads_shadow_overlapped(
    tmp_path, monkeypatch
):
    """Reproduces the _MEI ABI-mixing bug: torch -> mock -> asyncio -> _overlapped must never load from _MEI."""
    localappdata, mei_root, packages_dir, training_root = _build_poisoned_mei_bundle(tmp_path)
    base = localappdata / "Poe2Guide"
    script = mei_root / "play_runtime" / "vision_ui_exam.py"
    out_dir = localappdata / "Poe2GuideExperiments" / "ui-navigation" / "ui"

    import socket as sock_mod
    import urllib.request

    real_flags = sys.flags

    class _IsolatedFlagsProxy:
        isolated = True

        def __getattr__(self, name):
            return getattr(real_flags, name)

    monkeypatch.setenv("LOCALAPPDATA", str(localappdata))
    monkeypatch.chdir(base)
    monkeypatch.setattr(companions, "_elevated", lambda: False)
    monkeypatch.setattr(companions.sys, "flags", _IsolatedFlagsProxy(), raising=False)
    monkeypatch.setattr(companions.threading, "Thread", lambda *a, **kw: Mock(start=Mock()))
    monkeypatch.setattr(companions.c.windll.kernel32, "SetDllDirectoryW", lambda arg: 1)

    sent: list[bytes] = []

    class FakeSock:
        def sendall(self, data):
            sent.append(data)

        def recv(self, n):
            return b"A" if len(sent) == 1 else b""

        def settimeout(self, t):
            pass

    monkeypatch.setattr(companions.socket, "create_connection", lambda addr, timeout: FakeSock())

    orig_connect = sock_mod.socket.connect
    orig_connect_ex = sock_mod.socket.connect_ex
    orig_create = sock_mod.create_connection
    orig_urlopen = urllib.request.urlopen
    orig_argv = list(sys.argv)
    orig_path = list(sys.path)
    orig_meta_path = list(sys.meta_path)
    orig_env = dict(companions.os.environ)
    orig_stdin, orig_stdout, orig_stderr = sys.stdin, sys.stdout, sys.stderr

    # Remove any cached synthetic torch module so preload exercises real import search.
    saved_modules = {}
    for key in list(sys.modules):
        if key == "torch" or key.startswith("torch."):
            saved_modules[key] = sys.modules.pop(key)

    observed = {}

    def fake_run_module(mod_name, run_name=None, alter_sys=False):
        observed["mod_name"] = mod_name
        observed["sys_path"] = list(sys.path)
        observed["mei_in_path"] = any(
            Path(p).resolve(strict=False) in (mei_root.resolve(), (mei_root / "play_runtime").resolve())
            for p in sys.path
            if p
        )
        observed["packages_in_path"] = str(packages_dir) in sys.path
        torch_mod = sys.modules.get("torch")
        observed["torch_file"] = getattr(torch_mod, "__file__", None)
        observed["overlapped_file"] = getattr(torch_mod, "LOADED_OVERLAPPED_FILE", None)

    try:
        # Simulate pre-existing poisoned _MEI entry on sys.path before worker sanitization.
        sys.path.insert(0, str(mei_root))
        sys.argv = [
            str(mei_root / "play_runtime" / "vision_companions.py"),
            "5555",
            "11" * 32,
            str(script),
            str(training_root),
            str(out_dir),
            "cpu",
        ]
        monkeypatch.setattr(runpy, "run_module", fake_run_module)
        companions._child_main()
    finally:
        sock_mod.socket.connect = orig_connect
        sock_mod.socket.connect_ex = orig_connect_ex
        sock_mod.create_connection = orig_create
        urllib.request.urlopen = orig_urlopen
        sys.argv = orig_argv
        sys.path[:] = orig_path
        sys.meta_path[:] = orig_meta_path
        companions.os.environ.clear()
        companions.os.environ.update(orig_env)
        sys.stdin, sys.stdout, sys.stderr = orig_stdin, orig_stdout, orig_stderr
        for key in list(sys.modules):
            if key == "torch" or key.startswith("torch."):
                sys.modules.pop(key, None)
        sys.modules.update(saved_modules)

    frames = _decode_frames(sent)
    assert frames[-1] == {"ok": True}, f"Worker failed on poisoned _MEI: {frames}"
    assert observed["mei_in_path"] is False
    assert observed["packages_in_path"] is True
    assert observed["torch_file"] is not None
    assert Path(observed["torch_file"]).resolve().is_relative_to(packages_dir.resolve())
    if observed["overlapped_file"] is not None:
        assert not Path(observed["overlapped_file"]).resolve().is_relative_to(mei_root.resolve())


def test_isolated_subprocess_poisoned_mei_imports_all_companions_and_blocks_shadows(tmp_path):
    """Isolated -I -B worker subprocess with poisoned _MEI imports all companion scripts & assets cleanly."""
    localappdata, mei_root, packages_dir, _ = _build_poisoned_mei_bundle(tmp_path)
    companions_py = mei_root / "play_runtime" / "vision_companions.py"
    quest_script = mei_root / "play_runtime" / "vision_quest_exam.py"

    probe = "\n".join(
        [
            "import importlib, importlib.util, json, sys",
            "from pathlib import Path",
            "assert sys.flags.isolated",
            "assert sys.dont_write_bytecode",
            "companions_py = Path(sys.argv[1]).resolve(strict=True)",
            "quest_script = Path(sys.argv[2]).resolve(strict=True)",
            "packages_dir = Path(sys.argv[3]).resolve(strict=True)",
            "mei_root = Path(sys.argv[4]).resolve(strict=True)",
            "spec = importlib.util.spec_from_file_location('vc_entry', str(companions_py))",
            "vc = importlib.util.module_from_spec(spec)",
            "spec.loader.exec_module(vc)",
            "# Pre-inject poisoned _MEI, play_runtime, and empty string to verify sanitization scrubs them.",
            "sys.path.insert(0, str(mei_root))",
            "sys.path.insert(0, str(mei_root / 'play_runtime'))",
            "sys.path.insert(0, '')",
            "finder = vc._install_worker_import_runtime(quest_script, packages_dir)",
            "try:",
            "    # 1. Verify sys.path contains no _MEI, play_runtime, or empty path.",
            "    norm_path = [str(Path(p).resolve(strict=False)) for p in sys.path if p]",
            "    assert '' not in sys.path",
            "    assert str(mei_root) not in norm_path",
            "    assert str(mei_root / 'play_runtime') not in norm_path",
            "    assert str(packages_dir) in norm_path",
            "    # 2. Verify stdlib + torch -> mock -> asyncio -> _overlapped never hit poisoned _MEI.",
            "    import torch, cv2, numpy, _overlapped, asyncio.windows_events, unittest.mock",
            "    assert Path(torch.__file__).resolve().is_relative_to(packages_dir)",
            "    assert not Path(cv2.__file__).resolve().is_relative_to(mei_root)",
            "    assert not Path(numpy.__file__).resolve().is_relative_to(mei_root)",
            "    ov_file = getattr(_overlapped, '__file__', None)",
            "    if ov_file:",
            "        assert not Path(ov_file).resolve().is_relative_to(mei_root)",
            "    # 3. Verify all 5 companion modules + quest_tracker_ocr + panels + goals load from _MEI.",
            "    loaded_files = {}",
            "    for mod_name in (",
            "        'play_runtime.vision_ui_exam',",
            "        'play_runtime.vision_nav_exam',",
            "        'play_runtime.vision_quest_exam',",
            "        'play_runtime.vision_town_exam',",
            "        'play_runtime.vision_activity_exam',",
            "        'play_runtime.vision_exam',",
            "        'play_runtime.vision_exam_v2',",
            "        'play_runtime.poe2_quest_goal_matcher',",
            "        'play_runtime.panels',",
            "        'quest_tracker_ocr',",
            "    ):",
            "        m = importlib.import_module(mod_name)",
            "        loaded_files[mod_name] = str(Path(m.__file__).resolve())",
            "    # 4. Verify relative __file__ and bundled assets resolve inside _MEI.",
            "    goals = importlib.import_module('play_runtime.poe2_quest_goal_matcher')",
            "    acts_path = Path(goals.__file__).resolve().parent.parent / 'data' / 'acts_zones.json'",
            "    npz_path = Path(goals.__file__).with_name('poe2_label_features.npz')",
            "    assert acts_path.is_file()",
            "    assert npz_path.is_file()",
            "    assert acts_path.resolve() == (mei_root / 'data' / 'acts_zones.json').resolve()",
            "    assert npz_path.resolve() == (mei_root / 'play_runtime' / 'poe2_label_features.npz').resolve()",
            "    # 5. Verify unallowlisted modules and shadow files are strictly blocked.",
            "    blocked = {}",
            "    for bad in ('evil_root', 'play_runtime.evil_sub', 'play_runtime._overlapped'):",
            "        try:",
            "            importlib.import_module(bad)",
            "            blocked[bad] = False",
            "        except ModuleNotFoundError:",
            "            blocked[bad] = True",
            "    print(json.dumps({",
            "        'loaded_files': loaded_files,",
            "        'blocked': blocked,",
            "        'pkg_path': list(sys.modules['play_runtime'].__path__),",
            "    }))",
            "finally:",
            "    vc._uninstall_worker_import_runtime(finder)",
        ]
    )

    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-X",
            "utf8",
            "-c",
            probe,
            str(companions_py),
            str(quest_script),
            str(packages_dir),
            str(mei_root),
        ],
        cwd=str(localappdata / "Poe2Guide"),
        env=_worker_env(localappdata),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    data = json.loads(proc.stdout.strip())
    assert data["pkg_path"] == []
    assert data["blocked"] == {
        "evil_root": True,
        "play_runtime.evil_sub": True,
        "play_runtime._overlapped": True,
    }
    assert Path(data["loaded_files"]["quest_tracker_ocr"]) == (mei_root / "quest_tracker_ocr.py").resolve()
    assert Path(data["loaded_files"]["play_runtime.vision_quest_exam"]) == quest_script.resolve()
    assert Path(data["loaded_files"]["play_runtime.vision_ui_exam"]) == (mei_root / "play_runtime" / "vision_ui_exam.py").resolve()
    assert not (mei_root / "play_runtime" / "__pycache__").exists()


def test_isolated_subprocess_empty_root_runs_town_and_activity_via_allowlist_on_poisoned_mei(tmp_path):
    """Real isolated offscreen empty-root execution of town & activity exams via allowlist loader."""
    localappdata, mei_root, packages_dir, training_root = _build_poisoned_mei_bundle(tmp_path)
    companions_py = mei_root / "play_runtime" / "vision_companions.py"

    for script_name, out_name in (
        ("vision_town_exam.py", "town_out"),
        ("vision_activity_exam.py", "activity_out"),
    ):
        script_path = mei_root / "play_runtime" / script_name
        out_dir = tmp_path / out_name
        probe = "\n".join(
            [
                "import importlib.util, io, json, runpy, socket, sys, urllib.request",
                "from contextlib import redirect_stdout",
                "from pathlib import Path",
                "assert sys.flags.isolated and sys.dont_write_bytecode",
                "companions_py = Path(sys.argv[1]).resolve(strict=True)",
                "script_path = Path(sys.argv[2]).resolve(strict=True)",
                "packages_dir = Path(sys.argv[3]).resolve(strict=True)",
                "empty_root = Path(sys.argv[4]).resolve(strict=True)",
                "out_dir = Path(sys.argv[5]).resolve()",
                "spec = importlib.util.spec_from_file_location('vc_entry', str(companions_py))",
                "vc = importlib.util.module_from_spec(spec)",
                "spec.loader.exec_module(vc)",
                "finder = vc._install_worker_import_runtime(script_path, packages_dir)",
                "def offline(*a, **kw): raise RuntimeError('Offline only')",
                "socket.socket.connect = socket.socket.connect_ex = socket.create_connection = offline",
                "urllib.request.urlopen = offline",
                "try:",
                "    import torch",
                "    sys.argv = [str(script_path), '--root', str(empty_root), '--out', str(out_dir), '--device', 'cpu']",
                "    buf = io.StringIO()",
                "    with redirect_stdout(buf):",
                "        runpy.run_module(f'play_runtime.{script_path.stem}', run_name='__main__', alter_sys=True)",
                "    print(json.dumps({'ok': True, 'stdout': buf.getvalue().strip()}))",
                "finally:",
                "    vc._uninstall_worker_import_runtime(finder)",
            ]
        )
        proc = subprocess.run(
            [
                sys.executable,
                "-I",
                "-B",
                "-X",
                "utf8",
                "-c",
                probe,
                str(companions_py),
                str(script_path),
                str(packages_dir),
                str(training_root),
                str(out_dir),
            ],
            cwd=str(localappdata / "Poe2Guide"),
            env=_worker_env(localappdata),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert proc.returncode == 0, f"{script_name} failed:\nstderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
        payload = json.loads(proc.stdout.strip())
        assert payload["ok"] is True
        assert (out_dir / "evaluation.json").is_file()


def test_isolated_subprocess_source_layout_works_without_repo_on_sys_path(tmp_path):
    """Source-tree app layout (non-_MEI) works identically without repo root on sys.path."""
    localappdata = tmp_path / "localappdata"
    packages_dir = localappdata / "Poe2Guide" / "vision-policy" / "packages"
    packages_dir.mkdir(parents=True, exist_ok=True)
    _write_fake_torch_with_overlapped_import(packages_dir)

    companions_py = REPO_ROOT / "play_runtime" / "vision_companions.py"
    quest_script = REPO_ROOT / "play_runtime" / "vision_quest_exam.py"

    probe = "\n".join(
        [
            "import importlib, importlib.util, json, sys",
            "from pathlib import Path",
            "assert sys.flags.isolated and sys.dont_write_bytecode",
            "companions_py = Path(sys.argv[1]).resolve(strict=True)",
            "quest_script = Path(sys.argv[2]).resolve(strict=True)",
            "packages_dir = Path(sys.argv[3]).resolve(strict=True)",
            "repo_root = Path(sys.argv[4]).resolve(strict=True)",
            "spec = importlib.util.spec_from_file_location('vc_entry', str(companions_py))",
            "vc = importlib.util.module_from_spec(spec)",
            "spec.loader.exec_module(vc)",
            "finder = vc._install_worker_import_runtime(quest_script, packages_dir)",
            "try:",
            "    norm_path = [str(Path(p).resolve(strict=False)) for p in sys.path if p]",
            "    assert str(repo_root) not in norm_path",
            "    assert str(repo_root / 'play_runtime') not in norm_path",
            "    q = importlib.import_module('play_runtime.vision_quest_exam')",
            "    ocr = importlib.import_module('quest_tracker_ocr')",
            "    goals = importlib.import_module('play_runtime.poe2_quest_goal_matcher')",
            "    assert Path(q.__file__).resolve() == quest_script",
            "    assert Path(ocr.__file__).resolve() == (repo_root / 'quest_tracker_ocr.py').resolve()",
            "    assert (Path(goals.__file__).resolve().parent.parent / 'data' / 'acts_zones.json').is_file()",
            "    print(json.dumps({'ok': True}))",
            "finally:",
            "    vc._uninstall_worker_import_runtime(finder)",
        ]
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-X",
            "utf8",
            "-c",
            probe,
            str(companions_py),
            str(quest_script),
            str(packages_dir),
            str(REPO_ROOT),
        ],
        cwd=str(localappdata / "Poe2Guide"),
        env=_worker_env(localappdata),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert json.loads(proc.stdout.strip()) == {"ok": True}


def test_isolated_subprocess_real_child_main_on_poisoned_mei_preserves_offline_and_diag(tmp_path):
    """Real isolated -I -B -X utf8 subprocess running _child_main() end-to-end on poisoned _MEI."""
    localappdata, mei_root, packages_dir, training_root = _build_poisoned_mei_bundle(tmp_path)
    base = localappdata / "Poe2Guide"
    companions_py = mei_root / "play_runtime" / "vision_companions.py"
    town_script = mei_root / "play_runtime" / "vision_town_exam.py"
    out_dir = localappdata / "Poe2GuideExperiments" / "ui-navigation" / "town"
    nonce = os.urandom(32)

    # Also plant a poisoned __pycache__ .pyc file to ensure _PureSourceFileLoader ignores bytecode cache.
    pycache = mei_root / "play_runtime" / "__pycache__"
    pycache.mkdir(parents=True, exist_ok=True)
    (pycache / f"vision_town_exam.cpython-{sys.version_info.major}{sys.version_info.minor}.pyc").write_bytes(
        b"POISONED_PYC_BYTES"
    )

    probe = "\n".join(
        [
            "import importlib.util, json, socket, struct, sys, threading, urllib.request",
            "from pathlib import Path",
            "assert sys.flags.isolated and sys.dont_write_bytecode",
            "companions_py = Path(sys.argv[1]).resolve(strict=True)",
            "town_script = Path(sys.argv[2]).resolve(strict=True)",
            "training_root = Path(sys.argv[3]).resolve(strict=True)",
            "out_dir = Path(sys.argv[4]).resolve()",
            "nonce_hex = sys.argv[5]",
            "mei_root = Path(sys.argv[6]).resolve(strict=True)",
            "packages_dir = Path(sys.argv[7]).resolve(strict=True)",
            "orig_out = sys.stdout",
            "spec = importlib.util.spec_from_file_location('vc_child_real', str(companions_py))",
            "vc = importlib.util.module_from_spec(spec)",
            "spec.loader.exec_module(vc)",
            "sent = []",
            "class MemSock:",
            "    def setsockopt(self, *a): pass",
            "    def settimeout(self, t): pass",
            "    def sendall(self, data): sent.append(data)",
            "    def recv(self, n): return b'A' if len(sent) == 1 else b''",
            "vc._elevated = lambda: False",
            "vc.socket.create_connection = lambda addr, timeout: MemSock()",
            "vc.threading.Thread = lambda *a, **kw: type('T', (), {'start': lambda self: None})()",
            "# Pre-poison sys.path with _MEI before _child_main runs.",
            "sys.path.insert(0, str(mei_root))",
            "sys.argv = [str(companions_py), '5555', nonce_hex, str(town_script), str(training_root), str(out_dir), 'cpu']",
            "vc._child_main()",
            "raw = b''.join(sent[1:])",
            "frames = []",
            "pos = 0",
            "while pos < len(raw):",
            "    (sz,) = struct.unpack('!I', raw[pos:pos + 4])",
            "    pos += 4",
            "    frames.append(json.loads(raw[pos:pos + sz].decode('utf-8')))",
            "    pos += sz",
            "# Verify offline hooks remain active after _child_main.",
            "net_blocked = False",
            "try:",
            "    socket.create_connection(('1.1.1.1', 80))",
            "except RuntimeError as err:",
            "    net_blocked = 'Offline only' in str(err)",
            "url_blocked = False",
            "try:",
            "    urllib.request.urlopen('https://example.invalid')",
            "except RuntimeError as err:",
            "    url_blocked = 'Offline only' in str(err)",
            "norm_path = [str(Path(p).resolve(strict=False)) for p in sys.path if p]",
            "torch_file = getattr(sys.modules.get('torch'), '__file__', None)",
            "ov_file = getattr(sys.modules.get('torch'), 'LOADED_OVERLAPPED_FILE', None)",
            "orig_out.write(json.dumps({",
            "    'frames': frames,",
            "    'net_blocked': net_blocked,",
            "    'url_blocked': url_blocked,",
            "    'mei_in_path': str(mei_root) in norm_path or str(mei_root / 'play_runtime') in norm_path,",
            "    'packages_in_path': str(packages_dir) in norm_path,",
            "    'torch_file': torch_file,",
            "    'overlapped_file': ov_file,",
            "    'finder_cleaned': not any(isinstance(m, vc._CompanionAllowlistFinder) for m in sys.meta_path),",
            "}))",
        ]
    )

    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-X",
            "utf8",
            "-c",
            probe,
            str(companions_py),
            str(town_script),
            str(training_root),
            str(out_dir),
            nonce.hex(),
            str(mei_root),
            str(packages_dir),
        ],
        cwd=str(base),
        env=_worker_env(localappdata),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    data = json.loads(proc.stdout.strip())
    frames = data["frames"]
    stages = [f["stage"] for f in frames if "stage" in f and "ok" not in f]
    assert "env_setup" in stages
    assert "isolated" in stages
    assert "import_media" in stages
    assert "import_torch" in stages
    assert "device_select" in stages
    assert "module_start" in stages
    assert frames[-1] == {"ok": True}, f"Unexpected final payload: {frames}"
    assert data["net_blocked"] is True
    assert data["url_blocked"] is True
    assert data["mei_in_path"] is False
    assert data["packages_in_path"] is True
    assert data["finder_cleaned"] is True
    assert data["torch_file"] is not None
    assert Path(data["torch_file"]).resolve().is_relative_to(packages_dir.resolve())
    if data["overlapped_file"] is not None:
        assert not Path(data["overlapped_file"]).resolve().is_relative_to(mei_root.resolve())
    assert (out_dir / "evaluation.json").is_file()
    assert (out_dir / companions._WORKER_DIAG_FILE).is_file()
    diag = json.loads((out_dir / companions._WORKER_DIAG_FILE).read_text(encoding="utf-8"))
    assert diag["stage"] == "module_done"
    assert diag["work_started"] is True


def test_allowlist_rejects_untrusted_script_foreign_dll_dir_link_and_non_py(tmp_path, monkeypatch):
    """Sanitizer drops foreign-ABI DLL directories and allowlist rejects untrusted scripts, links, and non-.py."""
    import stat as stat_mod

    foreign_dir = tmp_path / "host_py_foreign"
    foreign_dir.mkdir()
    foreign_minor = 12 if sys.version_info.minor != 12 else 14
    (foreign_dir / f"python3{foreign_minor}.dll").write_bytes(b"FAKE")

    pkg_dir = tmp_path / "play_runtime"
    pkg_dir.mkdir()
    evil_script = pkg_dir / "evil_runner.py"
    evil_script.write_text("print('no')\n", encoding="utf-8")
    valid_script = pkg_dir / "vision_ui_exam.py"
    valid_script.write_text("print('ok')\n", encoding="utf-8")
    pyd_script = pkg_dir / "vision_nav_exam.pyd"
    pyd_script.write_bytes(b"NOT_NATIVE")
    dir_masquerade = pkg_dir / "vision_exam.py"
    dir_masquerade.mkdir()
    link_target = pkg_dir / "vision_exam_v2.py"
    link_target.write_text("X = 1\n", encoding="utf-8")
    packages_dir = tmp_path / "packages"
    packages_dir.mkdir()

    with pytest.raises(PermissionError):
        companions._validate_companion_script_path(evil_script)
    with pytest.raises(PermissionError):
        companions._validate_companion_script_path(pyd_script)

    orig_lstat = Path.lstat

    def fake_lstat(self):
        info = orig_lstat(self)
        if self.resolve(strict=False) == link_target.resolve(strict=False):
            return type(
                "FakeLinkStat",
                (),
                {
                    "st_mode": stat_mod.S_IFLNK | 0o777,
                    "st_nlink": 1,
                    "st_file_attributes": 1024,
                },
            )()
        return info

    monkeypatch.setattr(Path, "lstat", fake_lstat)

    orig_path = list(sys.path)
    orig_meta = list(sys.meta_path)
    finder = None
    try:
        sys.path.insert(0, str(foreign_dir))
        sys.path.insert(0, str(tmp_path))
        finder = companions._install_worker_import_runtime(valid_script, packages_dir)
        assert str(foreign_dir) not in sys.path
        assert str(tmp_path) not in sys.path
        assert str(pkg_dir) not in sys.path
        assert str(packages_dir) in sys.path
        assert finder.find_spec("evil_runner") is None
        assert finder.find_spec("play_runtime.evil_runner") is None
        assert finder.find_spec("_overlapped") is None
        assert finder.find_spec("play_runtime.vision_nav_exam") is None
        assert finder.find_spec("play_runtime.vision_exam") is None
        assert finder.find_spec("play_runtime.vision_exam_v2") is None
        assert finder.find_spec("play_runtime.vision_ui_exam") is not None
    finally:
        if finder is not None:
            companions._uninstall_worker_import_runtime(finder)
        sys.path[:] = orig_path
        sys.meta_path[:] = orig_meta
