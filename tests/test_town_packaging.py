from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

import build_release

INIT_PATH = build_release.ROOT / "play_runtime" / "__init__.py"
EXAM_PATH = build_release.ROOT / "play_runtime" / "vision_exam.py"
EXAM_V2_PATH = build_release.ROOT / "play_runtime" / "vision_exam_v2.py"
COMPANIONS_PATH = build_release.ROOT / "play_runtime" / "vision_companions.py"
ACTIVITY_EXAM_PATH = build_release.ROOT / "play_runtime" / "vision_activity_exam.py"
TOWN_EXAM_PATH = build_release.ROOT / "play_runtime" / "vision_town_exam.py"

MIN_TOWN_ACTIVITY_VERSION = (1, 1, 228)

TOWN_RUNTIME_MODULES = (
    "play_runtime.vision_town_recording",
    "play_runtime.vision_activity_recorder",
    "play_runtime.vision_town_goal",
    "play_runtime.vision_town_control",
    "play_runtime.vision_town_exam",
)

TORCH_EXCLUDED_MODULES = (
    "torch",
    "torchvision",
    "play_runtime.vision_policy",
    "play_runtime.vision_ui_exam",
    "play_runtime.vision_nav_exam",
    "play_runtime.vision_quest_exam",
    "play_runtime.vision_activity_exam",
)

EXISTING_PLAY_RUNTIME_DATA = (
    "__init__.py",
    "game_worker.ps1",
    "poe2_label_features.npz",
    "skill_features.npz",
    "checkpoint_button.png",
    "poe2_play_lessons.txt",
    "reflex_tuning.json",
    "panels.py",
    "poe2_quest_goal_matcher.py",
    "vision_policy.py",
    "vision_exam.py",
    "vision_exam_v2.py",
    "vision_bridge.py",
    "vision_companions.py",
    "vision_ui_exam.py",
    "vision_nav_exam.py",
    "vision_quest_exam.py",
    "vision_reward_guard.py",
)

LEAK_PATH_TOKENS = (
    "model.pt",
    "candidate.pt",
    "inference.json",
    "evaluation.json",
    "town_goal.json",
    "town_recordings",
    "activity_recordings",
    "ui_recordings",
    "user_state",
    "settings.json",
    "dub_cache",
    ".env",
    "poe2guideexperiments",
)

LEAK_SUFFIXES = frozenset({".pt", ".pth", ".onnx", ".ckpt", ".safetensors"})


def _capture_overlay_cmd() -> list[str]:
    with patch.object(build_release.subprocess, "run") as mock_run:
        out_path = build_release.build_overlay_exe(dry_run=False)
    assert out_path == build_release.DIST_DIR / "Poe2GuideOverlay.exe"
    mock_run.assert_called_once()
    cmd = mock_run.call_args.args[0]
    assert mock_run.call_args.kwargs == {"cwd": str(build_release.ROOT), "check": True}
    return list(cmd)


def _flag_values(cmd: list[str], flag: str) -> list[str]:
    return [cmd[i + 1] for i in range(len(cmd) - 1) if cmd[i] == flag]


def _add_data_entries(cmd: list[str]) -> list[tuple[Path, str]]:
    sep = ";" if sys.platform == "win32" else ":"
    entries: list[tuple[Path, str]] = []
    for raw in _flag_values(cmd, "--add-data"):
        src, dest = raw.rsplit(sep, 1)
        entries.append((Path(src), dest))
    return entries


def _worker_env() -> dict[str, str]:
    keys = (
        "SystemRoot",
        "TEMP",
        "TMP",
        "USERPROFILE",
        "USERNAME",
        "LOCALAPPDATA",
        "APPDATA",
        "ProgramData",
    )
    env = {k: os.environ[k] for k in keys if k in os.environ}
    if "SystemRoot" in env:
        env["PATH"] = str(Path(env["SystemRoot"]) / "System32")
    return env


def _parse_version_tuple(raw: object) -> tuple[int, ...]:
    assert isinstance(raw, str), f"Expected string version, got {raw!r}"
    parts = raw.strip().split(".")
    assert len(parts) >= 3 and all(part.isdigit() for part in parts), f"Invalid version: {raw!r}"
    return tuple(int(part) for part in parts)


def _stage_extracted_mei_root(
    tmp_path: Path,
    add_data: dict[Path, str],
    required_sources: tuple[Path, ...],
) -> Path:
    extracted_root = tmp_path / "_MEI_host_root"
    for src in required_sources:
        dest_dir = extracted_root / add_data[src]
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest_dir / src.name)

    # Plant host ABI decoys in the simulated _MEI root and play_runtime dir.
    # If the host _MEI folder or native binaries ever leak onto sys.path or
    # bypass pure-source allowlisting, imports will fail or hit these traps.
    for decoy_pkg in ("cv2", "numpy", "torch"):
        decoy_dir = extracted_root / decoy_pkg
        decoy_dir.mkdir(parents=True, exist_ok=True)
        (decoy_dir / "__init__.py").write_text(
            f"raise RuntimeError('Host _MEI {decoy_pkg} leaked onto sys.path')\n",
            encoding="utf-8",
        )
    (extracted_root / "host_abi_trap.pyd").write_bytes(b"MZ\x90\x00FAKE_HOST_ABI_PYD")
    foreign_minor = 12 if sys.version_info.minor != 12 else 14
    (extracted_root / f"python3{foreign_minor}.dll").write_bytes(b"MZ\x90\x00FAKE_HOST_PYTHON_DLL")
    (extracted_root / "play_runtime" / "host_native_ext.pyd").write_bytes(
        b"MZ\x90\x00FAKE_HOST_PLAY_RUNTIME_PYD"
    )
    (extracted_root / "play_runtime" / "unlisted_host_module.py").write_text(
        "raise RuntimeError('Non-allowlisted host module loaded')\n",
        encoding="utf-8",
    )
    return extracted_root


def _pure_source_loader_probe_snippet(allowed_modules: tuple[str, ...]) -> list[str]:
    allowed_literal = ", ".join(repr(name) for name in allowed_modules)
    return [
        "import importlib.abc, importlib.machinery, importlib.util, inspect",
        f"ALLOWED_PURE_SOURCE = frozenset(({allowed_literal},))",
        "class _AllowlistedPureSourceFinder(importlib.abc.MetaPathFinder):",
        "    def __init__(self, pkg_dir, allowed):",
        "        self._pkg_dir = Path(pkg_dir).resolve(strict=True)",
        "        self._allowed = frozenset(allowed)",
        "    def find_spec(self, fullname, path=None, target=None):",
        "        if fullname not in self._allowed:",
        "            return None",
        "        if fullname == 'play_runtime':",
        "            init_file = self._pkg_dir / '__init__.py'",
        "            if not init_file.is_file() or init_file.is_symlink():",
        "                return None",
        "            resolved = init_file.resolve(strict=True)",
        "            if resolved.parent != self._pkg_dir or resolved.suffix.lower() != '.py':",
        "                return None",
        "            loader = importlib.machinery.SourceFileLoader(fullname, str(resolved))",
        "            spec = importlib.machinery.ModuleSpec(fullname, loader, origin=str(resolved), is_package=True)",
        "            spec.has_location = True",
        "            spec.submodule_search_locations = []",
        "            return spec",
        "        if not fullname.startswith('play_runtime.'):",
        "            return None",
        "        leaf = fullname.split('.', 1)[1]",
        "        if '.' in leaf:",
        "            return None",
        "        src_file = self._pkg_dir / f'{leaf}.py'",
        "        if not src_file.is_file() or src_file.is_symlink():",
        "            return None",
        "        resolved = src_file.resolve(strict=True)",
        "        if resolved.parent != self._pkg_dir or resolved.suffix.lower() != '.py':",
        "            return None",
        "        loader = importlib.machinery.SourceFileLoader(fullname, str(resolved))",
        "        return importlib.util.spec_from_file_location(fullname, str(resolved), loader=loader)",
        "def _install_safe_play_runtime_loader(script_path, packages_dir):",
        "    pkg_dir = script_path.parent.resolve(strict=True)",
        "    companions_file = pkg_dir / 'vision_companions.py'",
        "    if companions_file.is_file() and not companions_file.is_symlink():",
        "        comp_loader = importlib.machinery.SourceFileLoader('_probe_vision_companions', str(companions_file))",
        "        comp_spec = importlib.util.spec_from_file_location('_probe_vision_companions', str(companions_file), loader=comp_loader)",
        "        comp_mod = importlib.util.module_from_spec(comp_spec)",
        "        comp_spec.loader.exec_module(comp_mod)",
        "        prod_install = getattr(comp_mod, '_install_worker_import_runtime', None)",
        "        if callable(prod_install):",
        "            finder = prod_install(script_path, packages_dir)",
        "            prod_uninstall = getattr(comp_mod, '_uninstall_worker_import_runtime', None)",
        "            cleanup = (lambda: prod_uninstall(finder)) if callable(prod_uninstall) else (lambda: None)",
        "            return 'production:_install_worker_import_runtime', cleanup",
        "        helper_names = (",
        "            '_install_play_runtime_source_loader',",
        "            'install_play_runtime_source_loader',",
        "            '_install_play_runtime_loader',",
        "            'install_play_runtime_loader',",
        "            '_install_worker_source_loader',",
        "            'install_worker_source_loader',",
        "            '_install_play_runtime_finder',",
        "            'install_play_runtime_finder',",
        "        )",
        "        for name in helper_names:",
        "            fn = getattr(comp_mod, name, None)",
        "            if not callable(fn):",
        "                continue",
        "            sig = inspect.signature(fn)",
        "            req = [",
        "                p for p in sig.parameters.values()",
        "                if p.default is inspect.Parameter.empty",
        "                and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)",
        "            ]",
        "            if len(req) == 2:",
        "                returned = fn(script_path, packages_dir)",
        "            elif len(req) == 1:",
        "                pname = req[0].name.lower()",
        "                arg = script_path if ('script' in pname and 'dir' not in pname) else pkg_dir",
        "                if packages_dir is not None and str(packages_dir) not in sys.path:",
        "                    sys.path.insert(0, str(packages_dir))",
        "                returned = fn(arg)",
        "            else:",
        "                continue",
        "            if returned is not None and hasattr(returned, 'find_spec') and returned not in sys.meta_path:",
        "                insert_at = 1 if (sys.meta_path and type(sys.meta_path[0]).__name__ == 'BlockTorch') else 0",
        "                sys.meta_path.insert(insert_at, returned)",
        "            return f'production:{name}', (lambda: None)",
        "    if packages_dir is not None and str(packages_dir) not in sys.path:",
        "        sys.path.insert(0, str(packages_dir))",
        "    finder = _AllowlistedPureSourceFinder(pkg_dir, ALLOWED_PURE_SOURCE)",
        "    insert_at = 1 if (sys.meta_path and type(sys.meta_path[0]).__name__ == 'BlockTorch') else 0",
        "    sys.meta_path.insert(insert_at, finder)",
        "    def _cleanup():",
        "        if finder in sys.meta_path:",
        "            sys.meta_path.remove(finder)",
        "    return 'local_allowlist', _cleanup",
        "def _path_under(candidate, root):",
        "    if not candidate:",
        "        return False",
        "    try:",
        "        resolved = Path(candidate).resolve(strict=False)",
        "        return resolved == root or resolved.is_relative_to(root)",
        "    except OSError:",
        "        return False",
        "def _host_root_in_sys_path(host_root):",
        "    return any(_path_under(entry, host_root) for entry in sys.path)",
        "def _verify_host_binaries_blocked():",
        "    blocked = True",
        "    for bad_name in ('host_abi_trap', 'play_runtime.host_native_ext', 'play_runtime.unlisted_host_module'):",
        "        try:",
        "            importlib.import_module(bad_name)",
        "            blocked = False",
        "        except ModuleNotFoundError:",
        "            pass",
        "    return blocked",
    ]


def _write_fake_torch_package(site_dir: Path) -> None:
    torch_dir = site_dir / "torch"
    torch_dir.mkdir(parents=True, exist_ok=True)
    (torch_dir / "__init__.py").write_text(
        "\n".join(
            [
                "from . import nn",
                "_THREADS = 1",
                "class Tensor: pass",
                "class device:",
                "    def __init__(self, name='cpu'): self.type = str(name)",
                "class cuda:",
                "    @staticmethod",
                "    def is_available(): return False",
                "def get_num_threads(): return _THREADS",
                "def set_num_threads(n):",
                "    global _THREADS",
                "    _THREADS = int(n)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (torch_dir / "nn.py").write_text(
        "\n".join(
            [
                "class Module:",
                "    def __init__(self): pass",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def test_overlay_bundle_adds_town_and_activity_exam_scripts_and_excludes_only_activity_torch():
    cmd = _capture_overlay_cmd()
    assert cmd[:3] == [sys.executable, "-m", "PyInstaller"]
    assert cmd[-1] == str(build_release.ROOT / "main.py")

    add_data_set = set(_add_data_entries(cmd))
    assert (ACTIVITY_EXAM_PATH, "play_runtime") in add_data_set
    assert (TOWN_EXAM_PATH, "play_runtime") in add_data_set
    for name in EXISTING_PLAY_RUNTIME_DATA:
        assert (build_release.ROOT / "play_runtime" / name, "play_runtime") in add_data_set
    assert (build_release.ROOT / "data" / "acts_zones.json", "data") in add_data_set
    assert (build_release.ROOT / "quest_tracker_ocr.py", ".") in add_data_set

    excludes = _flag_values(cmd, "--exclude-module")
    for mod in TORCH_EXCLUDED_MODULES:
        assert mod in excludes
    for mod in TOWN_RUNTIME_MODULES:
        assert mod not in excludes

    hidden_imports = _flag_values(cmd, "--hidden-import")
    for mod in TOWN_RUNTIME_MODULES:
        assert mod in hidden_imports
    assert "play_runtime.vision_reward_guard" in hidden_imports
    assert "play_runtime.vision_activity_exam" not in hidden_imports
    assert "torch" not in hidden_imports
    assert "torchvision" not in hidden_imports

    pyi_main = pytest.importorskip("PyInstaller.__main__")
    parsed = pyi_main.generate_parser().parse_args(cmd[3:])
    assert (str(ACTIVITY_EXAM_PATH), "play_runtime") in parsed.datas
    assert (str(TOWN_EXAM_PATH), "play_runtime") in parsed.datas
    assert "play_runtime.vision_activity_exam" in parsed.excludes
    assert "play_runtime.vision_town_exam" not in parsed.excludes
    for mod in TOWN_RUNTIME_MODULES:
        assert mod in parsed.hiddenimports
        assert mod not in parsed.excludes


def test_overlay_bundle_no_model_or_user_data_leaks_and_rejects_symlinks(tmp_path, monkeypatch):
    cmd = _capture_overlay_cmd()
    root_resolved = build_release.ROOT.resolve()
    for src, _dest in _add_data_entries(cmd):
        assert not src.is_symlink()
        assert src.resolve(strict=False).is_relative_to(root_resolved)
        low = src.as_posix().lower()
        assert src.suffix.lower() not in LEAK_SUFFIXES
        for token in LEAK_PATH_TOKENS:
            assert token not in low

    for fp in build_release.DATA_DIR.rglob("*"):
        if fp.is_file() and build_release._is_safe_payload_data_file(fp):
            low = fp.relative_to(build_release.ROOT).as_posix().lower()
            assert fp.suffix.lower() not in LEAK_SUFFIXES
            for token in LEAK_PATH_TOKENS:
                assert token not in low

    monkeypatch.setattr(build_release, "ROOT", tmp_path)
    monkeypatch.setattr(build_release, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(build_release, "APP_ICON_ICO", tmp_path / "assets" / "app_icon.ico")
    orig_is_symlink = Path.is_symlink

    for script_name in ("vision_activity_exam.py", "vision_town_exam.py"):
        bad_target = tmp_path / "play_runtime" / script_name

        def fake_is_symlink(path: Path, _bad: Path = bad_target) -> bool:
            if path == _bad:
                return True
            return orig_is_symlink(path)

        monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)
        with pytest.raises(ValueError, match="Unsafe bundle path"):
            build_release.build_overlay_exe(dry_run=True)


def test_frozen_normal_imports_and_modulegraph_include_town_runtime_without_torch():
    pyi_main = pytest.importorskip("PyInstaller.__main__")
    mg_mod = pytest.importorskip("PyInstaller.lib.modulegraph.modulegraph")

    cmd = _capture_overlay_cmd()
    parsed = pyi_main.generate_parser().parse_args(cmd[3:])

    mg = mg_mod.ModuleGraph(path=[str(build_release.ROOT)], excludes=parsed.excludes)
    mg.add_script(parsed.filenames[0])
    for mod_name in parsed.hiddenimports:
        if mod_name in TOWN_RUNTIME_MODULES:
            mg.import_hook(mod_name)

    for mod_name in TOWN_RUNTIME_MODULES:
        node = mg.find_node(mod_name)
        assert isinstance(node, mg_mod.SourceModule)
        expected_path = build_release.ROOT / "play_runtime" / f"{mod_name.rsplit('.', 1)[1]}.py"
        assert Path(node.filename).resolve() == expected_path.resolve()

    for excluded_name in ("play_runtime.vision_activity_exam", "torch", "torchvision"):
        node = mg.find_node(excluded_name)
        assert not isinstance(node, (mg_mod.SourceModule, mg_mod.Package))

    probe_code = "\n".join(
        [
            "import importlib, json, sys",
            "class BlockTorch:",
            "    def find_spec(self, fullname, path=None, target=None):",
            "        if fullname == 'torch' or fullname.startswith('torch.'):",
            "            raise ModuleNotFoundError('Blocked torch in main UI')",
            "        return None",
            "sys.meta_path.insert(0, BlockTorch())",
            "mods = [",
            "    'play_runtime.vision_town_recording',",
            "    'play_runtime.vision_activity_recorder',",
            "    'play_runtime.vision_town_goal',",
            "    'play_runtime.vision_town_control',",
            "    'play_runtime.vision_town_exam',",
            "]",
            "loaded = {m: importlib.import_module(m) for m in mods}",
            "print(json.dumps({",
            "    'town_recorder': hasattr(loaded['play_runtime.vision_town_recording'], 'TownRecorder'),",
            "    'activity_recorder': hasattr(loaded['play_runtime.vision_activity_recorder'], 'ActivityRecorder'),",
            "    'read_goal': callable(getattr(loaded['play_runtime.vision_town_goal'], 'read_goal', None)),",
            "    'town_control': hasattr(loaded['play_runtime.vision_town_control'], 'TownDecisionGate'),",
            "    'town_infer': callable(getattr(loaded['play_runtime.vision_town_exam'], 'infer', None)),",
            "    'torch_loaded': 'torch' in sys.modules,",
            "}))",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "-c", probe_code],
        cwd=str(build_release.ROOT),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(proc.stdout.strip())
    assert result == {
        "town_recorder": True,
        "activity_recorder": True,
        "read_goal": True,
        "town_control": True,
        "town_infer": True,
        "torch_loaded": False,
    }


def test_isolated_worker_offline_town_exam_empty_data(tmp_path):
    cmd = _capture_overlay_cmd()
    add_data = dict(_add_data_entries(cmd))

    required_sources = (INIT_PATH, EXAM_PATH, EXAM_V2_PATH, COMPANIONS_PATH, TOWN_EXAM_PATH)
    for src in required_sources:
        assert add_data.get(src) == "play_runtime"

    extracted_root = _stage_extracted_mei_root(tmp_path, add_data, required_sources)

    empty_packages = tmp_path / "empty_packages"
    empty_packages.mkdir()
    empty_root = tmp_path / "empty_training"
    empty_root.mkdir()
    out_dir = tmp_path / "out_town"
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    extracted_script = extracted_root / "play_runtime" / "vision_town_exam.py"

    probe_code = "\n".join(
        [
            "import ctypes, importlib, io, json, runpy, socket, sys, urllib.request",
            "from contextlib import redirect_stdout",
            "from pathlib import Path",
            "assert sys.flags.isolated",
            "assert sys.dont_write_bytecode",
            "if sys.platform == 'win32':",
            "    if not ctypes.windll.kernel32.SetDllDirectoryW(None):",
            "        raise ctypes.WinError()",
            "class BlockTorch:",
            "    def find_spec(self, fullname, path=None, target=None):",
            "        if fullname == 'torch' or fullname.startswith('torch.'):",
            "            raise ModuleNotFoundError('Blocked torch')",
            "        return None",
            "sys.meta_path.insert(0, BlockTorch())",
            "def offline(*a, **kw):",
            "    raise RuntimeError('Offline only')",
            "socket.socket.connect = socket.socket.connect_ex = socket.create_connection = offline",
            "urllib.request.urlopen = offline",
            "offline_blocked = False",
            "try:",
            "    socket.create_connection(('127.0.0.1', 1), 1)",
            "except RuntimeError as err:",
            "    offline_blocked = str(err) == 'Offline only'",
            "url_blocked = False",
            "try:",
            "    urllib.request.urlopen('https://example.invalid')",
            "except RuntimeError as err:",
            "    url_blocked = str(err) == 'Offline only'",
            *_pure_source_loader_probe_snippet(
                (
                    "play_runtime",
                    "play_runtime.vision_exam",
                    "play_runtime.vision_exam_v2",
                    "play_runtime.vision_town_exam",
                )
            ),
            "script_path = Path(sys.argv[1]).resolve(strict=True)",
            "host_root = script_path.parent.parent.resolve(strict=True)",
            "packages_dir = Path(sys.argv[2]).resolve(strict=True)",
            "empty_root = Path(sys.argv[3]).resolve(strict=True)",
            "out_dir = Path(sys.argv[4]).resolve()",
            "loader_mode, cleanup_loader = _install_safe_play_runtime_loader(script_path, packages_dir)",
            "try:",
            "    mod = importlib.import_module('play_runtime.vision_town_exam')",
            "    exam_mod = importlib.import_module('play_runtime.vision_exam')",
            "    exam_v2_mod = importlib.import_module('play_runtime.vision_exam_v2')",
            "    cv2_mod = sys.modules.get('cv2')",
            "    np_mod = sys.modules.get('numpy')",
            "    mod_file = str(Path(mod.__file__).resolve())",
            "    sys.argv = [str(script_path), '--root', str(empty_root), '--out', str(out_dir), '--device', 'cpu']",
            "    buf = io.StringIO()",
            "    with redirect_stdout(buf):",
            "        runpy.run_module('play_runtime.vision_town_exam', run_name='__main__', alter_sys=True)",
            "    cli_summary = json.loads(buf.getvalue().strip())",
            "    print(json.dumps({",
            "        'loader_mode': loader_mode,",
            "        'module_file': mod_file,",
            "        'exam_file': str(Path(exam_mod.__file__).resolve()),",
            "        'exam_v2_file': str(Path(exam_v2_mod.__file__).resolve()),",
            "        'pure_source_loader': isinstance(mod.__spec__.loader, importlib.machinery.SourceFileLoader),",
            "        'play_runtime_path': list(getattr(sys.modules.get('play_runtime'), '__path__', ())),",
            "        'host_root_in_sys_path': _host_root_in_sys_path(host_root),",
            "        'host_binaries_blocked': _verify_host_binaries_blocked(),",
            "        'host_deps_isolated': (",
            "            cv2_mod is not None and not _path_under(getattr(cv2_mod, '__file__', ''), host_root)",
            "            and np_mod is not None and not _path_under(getattr(np_mod, '__file__', ''), host_root)",
            "        ),",
            "        'offline_blocked': offline_blocked and url_blocked,",
            "        'torch_loaded': 'torch' in sys.modules,",
            "        'cli_summary': cli_summary,",
            "    }))",
            "finally:",
            "    cleanup_loader()",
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
            probe_code,
            str(extracted_script),
            str(empty_packages),
            str(empty_root),
            str(out_dir),
        ],
        cwd=str(work_dir),
        env=_worker_env(),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(proc.stdout.strip())
    from play_runtime import vision_companions as companions

    if hasattr(companions, "_install_worker_import_runtime"):
        assert result["loader_mode"] == "production:_install_worker_import_runtime"
    else:
        assert result["loader_mode"].startswith(("production:", "local_allowlist"))
    assert Path(str(result["module_file"])) == extracted_script.resolve()
    assert Path(str(result["module_file"])) != TOWN_EXAM_PATH.resolve()
    assert Path(str(result["exam_file"])) == (extracted_root / "play_runtime" / "vision_exam.py").resolve()
    assert Path(str(result["exam_v2_file"])) == (extracted_root / "play_runtime" / "vision_exam_v2.py").resolve()
    assert result["pure_source_loader"] is True
    assert result["play_runtime_path"] == []
    assert result["host_root_in_sys_path"] is False
    assert result["host_binaries_blocked"] is True
    assert result["host_deps_isolated"] is True
    assert result["offline_blocked"] is True
    assert result["torch_loaded"] is False
    summary = result["cli_summary"]
    assert summary["status"] != "ready"
    assert summary["allow_actions"] is False
    assert summary["torch_used"] is False
    assert (out_dir / "evaluation.json").is_file()
    assert (out_dir / "inference.json").is_file()
    assert not (out_dir / "model.pt").exists()
    assert not (extracted_root / "play_runtime" / "__pycache__").exists()


def test_isolated_worker_offline_activity_exam_empty_data(tmp_path):
    cmd = _capture_overlay_cmd()
    add_data = dict(_add_data_entries(cmd))

    required_sources = (INIT_PATH, EXAM_PATH, EXAM_V2_PATH, COMPANIONS_PATH, ACTIVITY_EXAM_PATH)
    for src in required_sources:
        assert add_data.get(src) == "play_runtime"

    extracted_root = _stage_extracted_mei_root(tmp_path, add_data, required_sources)

    fake_site = tmp_path / "fake_site"
    _write_fake_torch_package(fake_site)

    empty_root = tmp_path / "empty_training"
    empty_root.mkdir()
    out_dir = tmp_path / "out_activity"
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    extracted_script = extracted_root / "play_runtime" / "vision_activity_exam.py"

    probe_code = "\n".join(
        [
            "import ctypes, importlib, io, json, runpy, socket, sys, urllib.request",
            "from contextlib import redirect_stdout",
            "from pathlib import Path",
            "assert sys.flags.isolated",
            "assert sys.dont_write_bytecode",
            "if sys.platform == 'win32':",
            "    if not ctypes.windll.kernel32.SetDllDirectoryW(None):",
            "        raise ctypes.WinError()",
            "def offline(*a, **kw):",
            "    raise RuntimeError('Offline only')",
            "socket.socket.connect = socket.socket.connect_ex = socket.create_connection = offline",
            "urllib.request.urlopen = offline",
            "offline_blocked = False",
            "try:",
            "    socket.create_connection(('127.0.0.1', 1), 1)",
            "except RuntimeError as err:",
            "    offline_blocked = str(err) == 'Offline only'",
            "url_blocked = False",
            "try:",
            "    urllib.request.urlopen('https://example.invalid')",
            "except RuntimeError as err:",
            "    url_blocked = str(err) == 'Offline only'",
            *_pure_source_loader_probe_snippet(
                (
                    "play_runtime",
                    "play_runtime.vision_exam",
                    "play_runtime.vision_exam_v2",
                    "play_runtime.vision_activity_exam",
                )
            ),
            "script_path = Path(sys.argv[1]).resolve(strict=True)",
            "host_root = script_path.parent.parent.resolve(strict=True)",
            "fake_site = Path(sys.argv[2]).resolve(strict=True)",
            "empty_root = Path(sys.argv[3]).resolve(strict=True)",
            "out_dir = Path(sys.argv[4]).resolve()",
            "loader_mode, cleanup_loader = _install_safe_play_runtime_loader(script_path, fake_site)",
            "try:",
            "    mod = importlib.import_module('play_runtime.vision_activity_exam')",
            "    exam_mod = importlib.import_module('play_runtime.vision_exam')",
            "    exam_v2_mod = importlib.import_module('play_runtime.vision_exam_v2')",
            "    cv2_mod = sys.modules.get('cv2')",
            "    np_mod = sys.modules.get('numpy')",
            "    torch_mod = sys.modules.get('torch')",
            "    mod_file = str(Path(mod.__file__).resolve())",
            "    sys.argv = [str(script_path), '--root', str(empty_root), '--out', str(out_dir), '--device', 'cpu']",
            "    buf = io.StringIO()",
            "    with redirect_stdout(buf):",
            "        runpy.run_module('play_runtime.vision_activity_exam', run_name='__main__', alter_sys=True)",
            "    cli_summary = json.loads(buf.getvalue().strip())",
            "    print(json.dumps({",
            "        'loader_mode': loader_mode,",
            "        'module_file': mod_file,",
            "        'exam_file': str(Path(exam_mod.__file__).resolve()),",
            "        'exam_v2_file': str(Path(exam_v2_mod.__file__).resolve()),",
            "        'torch_file': str(Path(torch_mod.__file__).resolve()) if torch_mod is not None else '',",
            "        'pure_source_loader': isinstance(mod.__spec__.loader, importlib.machinery.SourceFileLoader),",
            "        'play_runtime_path': list(getattr(sys.modules.get('play_runtime'), '__path__', ())),",
            "        'host_root_in_sys_path': _host_root_in_sys_path(host_root),",
            "        'host_binaries_blocked': _verify_host_binaries_blocked(),",
            "        'host_deps_isolated': (",
            "            cv2_mod is not None and not _path_under(getattr(cv2_mod, '__file__', ''), host_root)",
            "            and np_mod is not None and not _path_under(getattr(np_mod, '__file__', ''), host_root)",
            "            and torch_mod is not None and _path_under(getattr(torch_mod, '__file__', ''), fake_site)",
            "        ),",
            "        'offline_blocked': offline_blocked and url_blocked,",
            "        'cli_summary': cli_summary,",
            "    }))",
            "finally:",
            "    cleanup_loader()",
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
            probe_code,
            str(extracted_script),
            str(fake_site),
            str(empty_root),
            str(out_dir),
        ],
        cwd=str(work_dir),
        env=_worker_env(),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(proc.stdout.strip())
    from play_runtime import vision_companions as companions

    if hasattr(companions, "_install_worker_import_runtime"):
        assert result["loader_mode"] == "production:_install_worker_import_runtime"
    else:
        assert result["loader_mode"].startswith(("production:", "local_allowlist"))
    assert Path(str(result["module_file"])) == extracted_script.resolve()
    assert Path(str(result["module_file"])) != ACTIVITY_EXAM_PATH.resolve()
    assert Path(str(result["exam_file"])) == (extracted_root / "play_runtime" / "vision_exam.py").resolve()
    assert Path(str(result["exam_v2_file"])) == (extracted_root / "play_runtime" / "vision_exam_v2.py").resolve()
    assert Path(str(result["torch_file"])) == (fake_site / "torch" / "__init__.py").resolve()
    assert result["pure_source_loader"] is True
    assert result["play_runtime_path"] == []
    assert result["host_root_in_sys_path"] is False
    assert result["host_binaries_blocked"] is True
    assert result["host_deps_isolated"] is True
    assert result["offline_blocked"] is True
    summary = result["cli_summary"]
    assert summary["module"] == "vision_activity_exam"
    assert summary["status"] == "insufficient_data"
    assert summary["ready"] is False
    assert summary["offline_only"] is True
    assert summary["model_promoted"] is False
    assert (out_dir / "evaluation.json").is_file()
    assert not (out_dir / "model.pt").exists()
    assert not (extracted_root / "play_runtime" / "__pycache__").exists()


def test_version_json_meets_minimum_and_packages_town_activity_stably():
    assert build_release.VERSION_FILE.is_file()
    data = json.loads(build_release.VERSION_FILE.read_text(encoding="utf-8"))
    version_tuple = _parse_version_tuple(data.get("version"))
    assert version_tuple >= MIN_TOWN_ACTIVITY_VERSION
    assert _parse_version_tuple("1.1.227") < MIN_TOWN_ACTIVITY_VERSION
    assert _parse_version_tuple("1.1.228") == MIN_TOWN_ACTIVITY_VERSION
    assert _parse_version_tuple("1.1.1000") > MIN_TOWN_ACTIVITY_VERSION
    assert _parse_version_tuple("1.2.0") > MIN_TOWN_ACTIVITY_VERSION

    notes = data.get("release_notes")
    assert isinstance(notes, str) and notes.strip()

    from play_runtime import vision_companions as companions

    tasks_by_key = {task["key"]: task for task in companions.ALL_COMPANION_TASKS}
    assert "town" in tasks_by_key
    assert "activity" in tasks_by_key
    assert tasks_by_key["town"]["script"] == "vision_town_exam.py"
    assert tasks_by_key["town"]["artifact"] == "inference.json"
    assert tasks_by_key["town"].get("optional") is True
    assert tasks_by_key["activity"]["script"] == "vision_activity_exam.py"
    assert tasks_by_key["activity"]["artifact"] == "model.pt"
    assert tasks_by_key["activity"].get("optional") is True

    for mod in TOWN_RUNTIME_MODULES:
        assert mod in build_release.OVERLAY_HIDDEN_IMPORTS
    for mod in ("play_runtime.vision_activity_exam", "torch", "torchvision"):
        assert mod not in build_release.OVERLAY_HIDDEN_IMPORTS

    cmd = _capture_overlay_cmd()
    add_data = dict(_add_data_entries(cmd))
    for src in (INIT_PATH, EXAM_PATH, EXAM_V2_PATH, COMPANIONS_PATH, TOWN_EXAM_PATH, ACTIVITY_EXAM_PATH):
        assert src.is_file()
        assert add_data.get(src) == "play_runtime"
    excludes = set(_flag_values(cmd, "--exclude-module"))
    hidden_imports = set(_flag_values(cmd, "--hidden-import"))
    assert {"play_runtime.vision_activity_exam", "torch", "torchvision"}.issubset(excludes)
    assert set(TOWN_RUNTIME_MODULES).issubset(hidden_imports)
    assert set(TOWN_RUNTIME_MODULES).isdisjoint(excludes)
    assert {"play_runtime.vision_activity_exam", "torch", "torchvision"}.isdisjoint(hidden_imports)
