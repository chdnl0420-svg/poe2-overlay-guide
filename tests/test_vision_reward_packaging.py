from __future__ import annotations

import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

import build_release

GUARD_PATH = build_release.ROOT / "play_runtime" / "vision_reward_guard.py"
INIT_PATH = build_release.ROOT / "play_runtime" / "__init__.py"
JUDGE_PATH = build_release.ROOT / "play_runtime" / "vision_judge.py"

EXISTING_PLAY_RUNTIME_FILES = (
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
)

ISOLATED_WORKER_SCRIPTS = (
    "vision_policy.py",
    "vision_exam.py",
    "vision_exam_v2.py",
    "vision_bridge.py",
    "vision_companions.py",
    "vision_ui_exam.py",
    "vision_nav_exam.py",
    "vision_quest_exam.py",
)

EXISTING_EXCLUDED_MODULES = (
    "torch",
    "torchvision",
    "play_runtime.vision_policy",
    "play_runtime.vision_ui_exam",
    "play_runtime.vision_nav_exam",
    "play_runtime.vision_quest_exam",
)

EXISTING_HIDDEN_IMPORTS = (
    "pythoncom",
    "win32com.client",
    "win32com.shell.shell",
    "PySide6",
    "trade_price",
    "build_importer",
    "updater",
    "mcp_server",
    "passive_canvas",
    "passive_vision",
    "cv2",
    "numpy",
    "equipped_compare",
    "clipboard_eval",
    "data_loader",
    "log_watcher",
    "win_utils",
    "gem_guide",
    "gem_trade_price",
    "korean_dubbing",
    "rare_trade_search",
    "gem_cutting_overlay",
    "quest_tracker_ocr",
    "ai_direction_guide",
    "npc_dialog_dubber",
    "minimap_stitcher",
    "zone_router",
    "ui_header_detector",
    "in_app_game_views",
    "poe2_full_tree",
    "currency_stash_scanner",
)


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


def _probe_isolated_guard_load(extracted_guard: Path, work_dir: Path) -> dict[str, object]:
    probe_code = "\n".join(
        [
            "import ctypes, importlib, json, runpy, socket, sys, urllib.request",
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
            "extra = str(script_path.parent.parent)",
            "if extra not in sys.path:",
            "    sys.path.insert(0, extra)",
            "rel_mod = importlib.import_module('.vision_reward_guard', package='play_runtime')",
            "from play_runtime.vision_reward_guard import guarded_reward",
            "runpy_ns = runpy.run_path(str(script_path), run_name='play_runtime.vision_reward_guard')",
            "print(json.dumps({",
            "    'module_file': str(Path(rel_mod.__file__).resolve()),",
            "    'direct_callable': callable(guarded_reward),",
            "    'relative_same': rel_mod.guarded_reward is guarded_reward,",
            "    'runpy_callable': callable(runpy_ns.get('guarded_reward')),",
            "    'offline_blocked': offline_blocked and url_blocked,",
            "    'sys_path_0': sys.path[0],",
            "}))",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-B", "-X", "utf8", "-c", probe_code, str(extracted_guard)],
        cwd=str(work_dir),
        env=_worker_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def test_overlay_bundle_command_adds_vision_reward_guard_and_preserves_existing_packaging():
    cmd = _capture_overlay_cmd()
    assert cmd[:3] == [sys.executable, "-m", "PyInstaller"]
    assert cmd[-1] == str(build_release.ROOT / "main.py")

    add_data = _add_data_entries(cmd)
    add_data_set = set(add_data)
    assert (GUARD_PATH, "play_runtime") in add_data_set

    worker_dests = {
        dest
        for src, dest in add_data
        if src.parent == build_release.ROOT / "play_runtime" and src.name in ISOLATED_WORKER_SCRIPTS
    }
    assert worker_dests == {"play_runtime"}

    for name in EXISTING_PLAY_RUNTIME_FILES:
        assert (build_release.ROOT / "play_runtime" / name, "play_runtime") in add_data_set
    assert (build_release.ROOT / "data" / "acts_zones.json", "data") in add_data_set
    assert (build_release.ROOT / "quest_tracker_ocr.py", ".") in add_data_set
    if build_release.APP_ICON_ICO.exists():
        assert (build_release.APP_ICON_ICO, "assets") in add_data_set
    stash_banner = build_release.ROOT / "assets" / "header_stash_banner.png"
    if stash_banner.exists():
        assert (stash_banner, "assets") in add_data_set

    excludes = _flag_values(cmd, "--exclude-module")
    for mod in EXISTING_EXCLUDED_MODULES:
        assert mod in excludes
    assert "play_runtime.vision_reward_guard" not in excludes
    assert "play_runtime.vision_judge" not in excludes

    hidden_imports = _flag_values(cmd, "--hidden-import")
    for mod in EXISTING_HIDDEN_IMPORTS:
        assert mod in hidden_imports
    assert "play_runtime.vision_reward_guard" in hidden_imports


def test_pyinstaller_cli_parser_accepts_overlay_bundle_with_vision_reward_guard():
    pyi_main = pytest.importorskip("PyInstaller.__main__")
    cmd = _capture_overlay_cmd()
    parsed = pyi_main.generate_parser().parse_args(cmd[3:])

    assert parsed.name == "Poe2GuideOverlay"
    assert parsed.filenames == [str(build_release.ROOT / "main.py")]
    assert (str(GUARD_PATH), "play_runtime") in parsed.datas
    assert (str(INIT_PATH), "play_runtime") in parsed.datas
    for script in ISOLATED_WORKER_SCRIPTS:
        assert (str(build_release.ROOT / "play_runtime" / script), "play_runtime") in parsed.datas
    assert "play_runtime.vision_reward_guard" in parsed.hiddenimports
    assert "play_runtime.vision_reward_guard" not in parsed.excludes
    assert "play_runtime.vision_judge" not in parsed.excludes


def test_overlay_bundle_rejects_symlink_vision_reward_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(build_release, "ROOT", tmp_path)
    monkeypatch.setattr(build_release, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(build_release, "APP_ICON_ICO", tmp_path / "assets" / "app_icon.ico")
    guard_target = tmp_path / "play_runtime" / "vision_reward_guard.py"
    original_is_symlink = Path.is_symlink

    def fake_is_symlink(path: Path) -> bool:
        if path == guard_target:
            return True
        return original_is_symlink(path)

    monkeypatch.setattr(Path, "is_symlink", fake_is_symlink)
    with pytest.raises(ValueError, match="Unsafe bundle path"):
        build_release.build_overlay_exe(dry_run=True)


@pytest.mark.skipif(
    not GUARD_PATH.is_file(),
    reason="play_runtime/vision_reward_guard.py not yet present in repository",
)
def test_isolated_worker_offline_loads_extracted_vision_reward_guard(tmp_path):
    cmd = _capture_overlay_cmd()
    add_data = dict(_add_data_entries(cmd))

    assert add_data.get(INIT_PATH) == "play_runtime"
    assert add_data.get(GUARD_PATH) == "play_runtime"

    extracted_root = tmp_path / "extracted"
    for src in (INIT_PATH, GUARD_PATH):
        dest_dir = extracted_root / add_data[src]
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest_dir / src.name)

    work_dir = tmp_path / "work"
    work_dir.mkdir()
    extracted_guard = extracted_root / "play_runtime" / "vision_reward_guard.py"

    result = _probe_isolated_guard_load(extracted_guard, work_dir)
    assert Path(str(result["module_file"])) == extracted_guard.resolve()
    assert Path(str(result["module_file"])) != GUARD_PATH.resolve()
    assert result["sys_path_0"] == str(extracted_root.resolve())
    assert result["direct_callable"] is True
    assert result["relative_same"] is True
    assert result["runpy_callable"] is True
    assert result["offline_blocked"] is True
    assert not (extracted_root / "play_runtime" / "__pycache__").exists()


@pytest.mark.skipif(
    not GUARD_PATH.is_file(),
    reason="play_runtime/vision_reward_guard.py not yet present in repository",
)
def test_regular_import_and_pyinstaller_analysis_include_vision_reward_guard():
    pyi_main = pytest.importorskip("PyInstaller.__main__")
    mg_mod = pytest.importorskip("PyInstaller.lib.modulegraph.modulegraph")

    guard_mod = importlib.import_module("play_runtime.vision_reward_guard")
    guarded_reward = getattr(guard_mod, "guarded_reward", None)
    assert callable(guarded_reward)

    judge_source = JUDGE_PATH.read_text(encoding="utf-8")
    has_judge_guard_import = "vision_reward_guard" in judge_source
    regular_import_probe = "\n".join(
        [
            "import importlib, json",
            "guard = importlib.import_module('play_runtime.vision_reward_guard')",
            "judge = importlib.import_module('play_runtime.vision_judge')",
            "print(json.dumps({",
            "    'guard_callable': callable(getattr(guard, 'guarded_reward', None)),",
            "    'judge_has_same': getattr(judge, 'guarded_reward', None) is guard.guarded_reward,",
            "}))",
        ]
    )
    probe_proc = subprocess.run(
        [sys.executable, "-B", "-X", "utf8", "-c", regular_import_probe],
        cwd=str(build_release.ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    probe_result = json.loads(probe_proc.stdout.strip())
    assert probe_result["guard_callable"] is True
    if has_judge_guard_import:
        assert probe_result["judge_has_same"] is True

    cmd = _capture_overlay_cmd()
    parsed = pyi_main.generate_parser().parse_args(cmd[3:])

    mg = mg_mod.ModuleGraph(path=[str(build_release.ROOT)], excludes=parsed.excludes)
    mg.add_script(parsed.filenames[0])
    for mod_name in parsed.hiddenimports:
        if mod_name == "play_runtime.vision_reward_guard":
            mg.import_hook(mod_name)

    guard_node = mg.find_node("play_runtime.vision_reward_guard")
    assert isinstance(guard_node, mg_mod.SourceModule)
    assert Path(guard_node.filename).resolve() == GUARD_PATH.resolve()

    judge_node = mg.find_node("play_runtime.vision_judge")
    assert isinstance(judge_node, mg_mod.SourceModule)
    assert Path(judge_node.filename).resolve() == JUDGE_PATH.resolve()

    if has_judge_guard_import:
        mg_static = mg_mod.ModuleGraph(path=[str(build_release.ROOT)], excludes=parsed.excludes)
        mg_static.add_script(parsed.filenames[0])
        static_guard = mg_static.find_node("play_runtime.vision_reward_guard")
        assert isinstance(static_guard, mg_mod.SourceModule)
        assert Path(static_guard.filename).resolve() == GUARD_PATH.resolve()
