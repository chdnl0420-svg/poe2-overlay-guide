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
ACTIVITY_EXAM_PATH = build_release.ROOT / "play_runtime" / "vision_activity_exam.py"
TOWN_EXAM_PATH = build_release.ROOT / "play_runtime" / "vision_town_exam.py"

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

    required_sources = (INIT_PATH, EXAM_PATH, EXAM_V2_PATH, TOWN_EXAM_PATH)
    for src in required_sources:
        assert add_data.get(src) == "play_runtime"

    extracted_root = tmp_path / "extracted"
    for src in required_sources:
        dest_dir = extracted_root / add_data[src]
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest_dir / src.name)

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
            "script_path = Path(sys.argv[1]).resolve(strict=True)",
            "empty_root = Path(sys.argv[2]).resolve(strict=True)",
            "out_dir = Path(sys.argv[3]).resolve()",
            "sys.path.insert(0, str(script_path.parent.parent))",
            "mod = importlib.import_module('play_runtime.vision_town_exam')",
            "mod_file = str(Path(mod.__file__).resolve())",
            "sys.argv = [str(script_path), '--root', str(empty_root), '--out', str(out_dir), '--device', 'cpu']",
            "buf = io.StringIO()",
            "with redirect_stdout(buf):",
            "    runpy.run_module('play_runtime.vision_town_exam', run_name='__main__', alter_sys=True)",
            "cli_summary = json.loads(buf.getvalue().strip())",
            "print(json.dumps({",
            "    'module_file': mod_file,",
            "    'sys_path_0': sys.path[0],",
            "    'offline_blocked': offline_blocked and url_blocked,",
            "    'torch_loaded': 'torch' in sys.modules,",
            "    'cli_summary': cli_summary,",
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
            probe_code,
            str(extracted_script),
            str(empty_root),
            str(out_dir),
        ],
        cwd=str(work_dir),
        env=_worker_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(proc.stdout.strip())
    assert Path(str(result["module_file"])) == extracted_script.resolve()
    assert Path(str(result["module_file"])) != TOWN_EXAM_PATH.resolve()
    assert result["sys_path_0"] == str(extracted_root.resolve())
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

    required_sources = (INIT_PATH, EXAM_PATH, EXAM_V2_PATH, ACTIVITY_EXAM_PATH)
    for src in required_sources:
        assert add_data.get(src) == "play_runtime"

    extracted_root = tmp_path / "extracted"
    for src in required_sources:
        dest_dir = extracted_root / add_data[src]
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest_dir / src.name)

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
            "script_path = Path(sys.argv[1]).resolve(strict=True)",
            "fake_site = Path(sys.argv[2]).resolve(strict=True)",
            "empty_root = Path(sys.argv[3]).resolve(strict=True)",
            "out_dir = Path(sys.argv[4]).resolve()",
            "sys.path.insert(0, str(fake_site))",
            "sys.path.insert(0, str(script_path.parent.parent))",
            "mod = importlib.import_module('play_runtime.vision_activity_exam')",
            "mod_file = str(Path(mod.__file__).resolve())",
            "sys.argv = [str(script_path), '--root', str(empty_root), '--out', str(out_dir), '--device', 'cpu']",
            "buf = io.StringIO()",
            "with redirect_stdout(buf):",
            "    runpy.run_module('play_runtime.vision_activity_exam', run_name='__main__', alter_sys=True)",
            "cli_summary = json.loads(buf.getvalue().strip())",
            "print(json.dumps({",
            "    'module_file': mod_file,",
            "    'sys_path_0': sys.path[0],",
            "    'offline_blocked': offline_blocked and url_blocked,",
            "    'cli_summary': cli_summary,",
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
            probe_code,
            str(extracted_script),
            str(fake_site),
            str(empty_root),
            str(out_dir),
        ],
        cwd=str(work_dir),
        env=_worker_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    result = json.loads(proc.stdout.strip())
    assert Path(str(result["module_file"])) == extracted_script.resolve()
    assert Path(str(result["module_file"])) != ACTIVITY_EXAM_PATH.resolve()
    assert result["sys_path_0"] == str(extracted_root.resolve())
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


def test_version_json_is_1_1_228_with_town_and_activity_notes():
    data = json.loads((build_release.ROOT / "version.json").read_text(encoding="utf-8"))
    assert data["version"] == "1.1.228"
    notes = str(data.get("release_notes", "")).strip()
    assert notes
    assert len(notes) <= 220
    assert "마을" in notes
    assert "녹화" in notes
    assert "근거" in notes
    assert "경로" in notes
    assert "비유휴" in notes
    assert "오프라인" in notes
    assert "학습" in notes
    assert "안전" in notes
    assert "분리" in notes
