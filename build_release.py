"""POE2 오버레이 가이드 원클릭 릴리즈 빌더 (PyInstaller -> dist/Poe2GuideSetup.exe).

실행 순서:
  Step 1: Poe2GuideOverlay.exe 빌드 (--onefile --windowed --uac-admin)
  Step 2: Poe2GuideMCP.exe 빌드 (--onefile --console)
  Step 3: dist/EXE 2종 + version.json + data/ 전체를 build_stage/payload.zip으로 패키징
  Step 4: installer_gui.py + payload.zip + version.json으로 단일 설치 마법사 dist/Poe2GuideSetup.exe 빌드
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parent
DIST_DIR = ROOT / "dist"
BUILD_STAGE_DIR = ROOT / "build_stage"
DATA_DIR = ROOT / "data"
ASSETS_DIR = ROOT / "assets"
APP_ICON_ICO = ASSETS_DIR / "app_icon.ico"
VERSION_FILE = ROOT / "version.json"

OVERLAY_HIDDEN_IMPORTS: List[str] = [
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
    "play_runtime.vision_reward_guard",
    "play_runtime.vision_performance_exam",
    "play_runtime.vision_performance_events",
    "play_runtime.learning_page",
    "play_runtime.vision_ppo_session",
    "play_runtime.vision_ppo_evidence",
    "play_runtime.vision_town_recording",
    "play_runtime.vision_activity_recorder",
    "play_runtime.vision_town_goal",
    "play_runtime.vision_town_control",
    "play_runtime.vision_town_exam",
]

OPTIONAL_DUBBING_MODULES: Tuple[str, ...] = (
    "gemini_free_tier",
    "gemini_dubbing",
)

DUBBING_STDLIB_IMPORTS: Tuple[str, ...] = (
    "ssl",
    "http.client",
    "urllib.request",
    "urllib.error",
    "wave",
)

DUBBING_OPTIONAL_DEP_ALLOWLIST: Tuple[str, ...] = (
    "certifi",
    "requests",
    "httpx",
    "urllib3",
)

PAYLOAD_EXCLUDED_DIR_NAMES = frozenset({
    "dub_cache",
    "__pycache__",
    ".git",
    ".pytest_cache",
})

PAYLOAD_EXCLUDED_FILE_NAMES = frozenset({
    "user_state.json",
    "settings.json",
    "mcp_commands.json",
    ".env",
})

PAYLOAD_EXCLUDED_SUFFIXES = frozenset({
    ".wav",
    ".key",
    ".pem",
    ".env",
    ".pyc",
})

PAYLOAD_EXCLUDED_NAME_TOKENS: Tuple[str, ...] = (
    "secret",
    "api_key",
    "apikey",
    "credential",
    "token",
    "user_state",
    "dub_cache",
    "free_tier_cache",
)


def _validate_bundle_path(target: Path) -> Path:
    if target.is_symlink() or not target.resolve(strict=False).is_relative_to(ROOT.resolve()):
        raise ValueError(f"Unsafe bundle path: {target}")
    return target


def _collect_ast_top_imports(source_path: Path) -> Set[str]:
    names: Set[str] = set()
    try:
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return names
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name:
                    names.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.level == 0:
                names.add(node.module.split(".", 1)[0])
    return names


def _optional_dubbing_packaging_flags() -> Tuple[List[str], List[str]]:
    hidden_imports: List[str] = []
    collect_data: List[str] = []
    imported_names: Set[str] = set()

    for mod in OPTIONAL_DUBBING_MODULES:
        target = ROOT / f"{mod}.py"
        if target.is_symlink():
            raise ValueError(f"Unsafe bundle path: {target}")
        if target.is_file():
            _validate_bundle_path(target)
            hidden_imports.append(mod)
            imported_names.update(_collect_ast_top_imports(target))

    if not hidden_imports:
        return hidden_imports, collect_data

    for mod in DUBBING_STDLIB_IMPORTS:
        if importlib.util.find_spec(mod) is not None and mod not in hidden_imports:
            hidden_imports.append(mod)

    requested_deps = ["certifi"] + [dep for dep in DUBBING_OPTIONAL_DEP_ALLOWLIST if dep in imported_names]
    for dep in requested_deps:
        if importlib.util.find_spec(dep) is not None:
            if dep not in hidden_imports:
                hidden_imports.append(dep)
            if dep == "certifi" and dep not in collect_data:
                collect_data.append(dep)

    return hidden_imports, collect_data


def _is_safe_payload_data_file(fp: Path) -> bool:
    if fp.is_symlink():
        return False
    try:
        rel_path = fp.resolve(strict=False).relative_to(ROOT.resolve())
    except ValueError:
        return False
    lower_parts = [part.lower() for part in rel_path.parts]
    if any(part in PAYLOAD_EXCLUDED_DIR_NAMES for part in lower_parts[:-1]):
        return False
    name_low = fp.name.lower()
    if name_low in PAYLOAD_EXCLUDED_FILE_NAMES or name_low.startswith(".env"):
        return False
    if fp.suffix.lower() in PAYLOAD_EXCLUDED_SUFFIXES:
        return False
    rel_low = rel_path.as_posix().lower()
    if any(token in rel_low for token in PAYLOAD_EXCLUDED_NAME_TOKENS):
        return False
    return True


MCP_EXCLUDED_MODULES: Tuple[str, ...] = (
    "cv2",
    "numpy",
    "PIL",
    "PySide6",
    "torch",
    "torchvision",
    "play_runtime.vision_exam",
    "play_runtime.vision_exam_v2",
    "play_runtime.vision_policy",
    "play_runtime.vision_bridge",
    "play_runtime.vision_session",
    "play_runtime.economy_action_link",
    "play_runtime.learning_page",
)

PRECOMPRESSED_ZIP_SUFFIXES = frozenset({
    ".exe",
    ".npz",
    ".png",
    ".ico",
    ".jpg",
    ".jpeg",
    ".zip",
})


def _sha256_file(target: Path) -> str:
    h = hashlib.sha256()
    with target.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def _run(cmd: List[str], dry_run: bool = False) -> None:
    print("[CMD]", " ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def build_overlay_exe(dry_run: bool = False, clean: bool = False) -> Path:
    """Step 1: Poe2GuideOverlay.exe (--onefile --windowed --uac-admin)."""
    sep = ";" if sys.platform == "win32" else ":"
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
    ]
    if clean:
        cmd.append("--clean")
    cmd.extend([
        "--onefile",
        "--windowed",
        "--uac-admin",
        "--workpath",
        str(ROOT / "build" / "Poe2GuideOverlay"),
        "--specpath",
        str(ROOT / "build" / "Poe2GuideOverlay"),
        "--exclude-module", "torch",
        "--exclude-module", "torchvision",
        "--exclude-module", "play_runtime.vision_policy",
        "--exclude-module", "play_runtime.vision_ui_exam",
        "--exclude-module", "play_runtime.vision_nav_exam",
        "--exclude-module", "play_runtime.vision_quest_exam",
        "--exclude-module", "play_runtime.vision_activity_exam",
        "--name",
        "Poe2GuideOverlay",
        "--add-data",
        f"{DATA_DIR / 'acts_zones.json'}{sep}data",
        "--add-data",
        f"{DATA_DIR / 'atlas_trade_ui_anchors.json'}{sep}data",
        "--add-data",
        f"{DATA_DIR / 'passive_tree_ui_anchors.json'}{sep}data",
        "--add-data",
        f"{DATA_DIR / 'item_eval_rules.json'}{sep}data",
        "--add-data",
        f"{DATA_DIR / 'skill_gem_guide.json'}{sep}data",
        "--add-data",
        f"{DATA_DIR / 'passive_progression.json'}{sep}data",
    ])
    for name in ("__init__.py", "game_worker.ps1", "poe2_label_features.npz", "skill_features.npz",
                 "checkpoint_button.png", "poe2_play_lessons.txt", "reflex_tuning.json",
                 "panels.py", "poe2_quest_goal_matcher.py", "vision_io_core.py", "vision_policy.py", "vision_exam.py",
                 "vision_exam_v2.py", "vision_bridge.py", "vision_companions.py", "vision_ppo_worker.py",
                 "recording_sources.py", "full_retrain.py", "play_goal.py",
                 "vision_route_map.py", "vision_route_reward.py",
                 "vision_route_policy.py", "vision_route_runtime.py",
                 "vision_combat_rl.py", "vision_meta_rl.py", "vision_atlas_rl.py",
                 "vision_trade_rl.py", "vision_build_rl.py", "vision_move_rl.py", "vision_loot_rl.py", "vision_portal_rl.py", "vision_hideout_rl.py", "vision_exit_rl.py",
                 "vision_hideout_executor.py", "vision_currency_counter.py", "vision_market_price_learner.py",
                 "poe2_build_calculator.py",
                 "vision_atlas_mapping.py", "vision_trade_upgrade.py", "vision_passive_tree.py", "vision_game_knowledge.py", "vision_endgame_crafting.py",
                 "vision_ui_exam.py", "vision_nav_exam.py", "vision_quest_exam.py",
                 "vision_performance_exam.py", "vision_performance_events.py",
                 "vision_reward_guard.py", "vision_activity_exam.py", "vision_town_exam.py"):
        target = ROOT / "play_runtime" / name
        if target.is_symlink() or not target.resolve(strict=False).is_relative_to(ROOT.resolve()):
            raise ValueError(f"Unsafe bundle path: {target}")
        cmd.extend(["--add-data", f"{target}{sep}play_runtime"])
    for name in ("poe2_ppo.py", "poe2_rollout.py"):
        target = ROOT / "tools" / name
        if target.is_symlink() or not target.resolve(strict=False).is_relative_to(ROOT.resolve()):
            raise ValueError(f"Unsafe bundle path: {target}")
        cmd.extend(["--add-data", f"{target}{sep}tools"])
    quest_ocr = ROOT / "quest_tracker_ocr.py"
    if quest_ocr.is_symlink() or not quest_ocr.resolve(strict=False).is_relative_to(ROOT.resolve()):
        raise ValueError(f"Unsafe bundle path: {quest_ocr}")
    cmd.extend(["--add-data", f"{quest_ocr}{sep}."])
    if APP_ICON_ICO.exists():
        cmd.extend(["--icon", str(APP_ICON_ICO)])
        cmd.extend(["--add-data", f"{APP_ICON_ICO}{sep}assets"])
    stash_banner = ROOT / "assets" / "header_stash_banner.png"
    if stash_banner.exists():
        cmd.extend(["--add-data", f"{stash_banner}{sep}assets"])
    for mod in OVERLAY_HIDDEN_IMPORTS:
        cmd.extend(["--hidden-import", mod])
    opt_hidden, opt_collect_data = _optional_dubbing_packaging_flags()
    if importlib.util.find_spec("certifi") is not None:
        if "certifi" not in opt_hidden:
            opt_hidden.append("certifi")
        if "certifi" not in opt_collect_data:
            opt_collect_data.append("certifi")
    for mod in opt_hidden:
        if mod not in OVERLAY_HIDDEN_IMPORTS:
            cmd.extend(["--hidden-import", mod])
    for pkg in opt_collect_data:
        cmd.extend(["--collect-data", pkg])
    cmd.extend(["--collect-binaries", "cv2"])
    cmd.append(str(ROOT / "main.py"))
    _run(cmd, dry_run=dry_run)
    return DIST_DIR / "Poe2GuideOverlay.exe"


def build_mcp_exe(dry_run: bool = False, clean: bool = False) -> Path:
    """Step 2: Poe2GuideMCP.exe (--onefile --console, 비전/UI 대형 모듈 제외로 ~10MB 경량 유지)."""
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
    ]
    if clean:
        cmd.append("--clean")
    cmd.extend([
        "--onefile",
        "--console",
        "--workpath",
        str(ROOT / "build" / "Poe2GuideMCP"),
        "--specpath",
        str(ROOT / "build" / "Poe2GuideMCP"),
        "--name",
        "Poe2GuideMCP",
    ])
    for mod in MCP_EXCLUDED_MODULES:
        cmd.extend(["--exclude-module", mod])
    if APP_ICON_ICO.exists():
        cmd.extend(["--icon", str(APP_ICON_ICO)])
    cmd.extend([
        "--hidden-import",
        "clipboard_eval",
        "--hidden-import",
        "log_watcher",
        "--hidden-import",
        "trade_price",
        "--hidden-import",
        "updater",
        "--hidden-import",
        "play_runtime.poe2_build_calculator",
    ])
    if importlib.util.find_spec("certifi") is not None:
        cmd.extend(["--hidden-import", "certifi", "--collect-data", "certifi"])
    cmd.append(str(ROOT / "mcp_server.py"))
    _run(cmd, dry_run=dry_run)
    return DIST_DIR / "Poe2GuideMCP.exe"


def _write_zip_entry(zf: zipfile.ZipFile, src: Path, arcname: str) -> None:
    compress_type = (
        zipfile.ZIP_STORED
        if src.suffix.lower() in PRECOMPRESSED_ZIP_SUFFIXES
        else zipfile.ZIP_DEFLATED
    )
    zf.write(src, arcname=arcname, compress_type=compress_type)


def create_payload_zip(
    overlay_exe: Path,
    mcp_exe: Path,
    out_zip: Path,
    dry_run: bool = False,
) -> Path:
    """Step 3: EXE 2종 + version.json + data/를 payload.zip + .sha256으로 고속 패키징."""
    print(f"[ZIP] Creating {out_zip}")
    if dry_run:
        return out_zip

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for exe in (overlay_exe, mcp_exe):
            if not exe.exists():
                raise FileNotFoundError(f"빌드된 EXE가 없습니다: {exe}")
            _write_zip_entry(zf, exe, exe.name)

        if VERSION_FILE.exists():
            _write_zip_entry(zf, VERSION_FILE, "version.json")

        if DATA_DIR.exists():
            for fp in sorted(DATA_DIR.rglob("*")):
                if fp.is_file() and _is_safe_payload_data_file(fp):
                    rel = fp.relative_to(ROOT).as_posix()
                    _write_zip_entry(zf, fp, rel)

        for asset_name in ("app_icon.ico", "app_icon.png"):
            afp = ASSETS_DIR / asset_name
            if afp.is_file():
                _write_zip_entry(zf, afp, f"assets/{asset_name}")

    sha_hex = _sha256_file(out_zip)
    sha_file = out_zip.parent / f"{out_zip.name}.sha256"
    sha_file.write_text(f"{sha_hex}  {out_zip.name}\n", encoding="utf-8")
    print(f"[ZIP] Done: {out_zip} ({out_zip.stat().st_size:,} bytes, sha256={sha_hex[:12]}...)")
    return out_zip


def build_setup_exe(payload_zip: Path, dry_run: bool = False, clean: bool = False) -> Path:
    """Step 4: installer_gui.py + payload.zip + version.json -> dist/Poe2GuideSetup.exe."""
    sep = ";" if sys.platform == "win32" else ":"
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
    ]
    if clean:
        cmd.append("--clean")
    cmd.extend([
        "--onefile",
        "--windowed",
        "--uac-admin",
        "--workpath",
        str(ROOT / "build" / "Poe2GuideSetup"),
        "--specpath",
        str(ROOT / "build" / "Poe2GuideSetup"),
        "--name",
        "Poe2GuideSetup",
    ])
    if APP_ICON_ICO.exists():
        cmd.extend(["--icon", str(APP_ICON_ICO)])
        cmd.extend(["--add-data", f"{APP_ICON_ICO}{sep}assets"])
    stash_banner = ROOT / "assets" / "header_stash_banner.png"
    if stash_banner.exists():
        cmd.extend(["--add-data", f"{stash_banner}{sep}assets"])
    cmd.extend([
        "--add-data",
        f"{payload_zip}{sep}.",
        "--add-data",
        f"{VERSION_FILE}{sep}.",
        "--hidden-import",
        "PySide6",
        str(ROOT / "installer_gui.py"),
    ])
    _run(cmd, dry_run=dry_run)
    return DIST_DIR / "Poe2GuideSetup.exe"


def _sync_fast_release_assets(payload_zip: Path, *, dry_run: bool = False) -> Tuple[Path, Path]:
    dist_zip = DIST_DIR / payload_zip.name
    dist_sha = DIST_DIR / f"{payload_zip.name}.sha256"
    if dry_run:
        return dist_zip, dist_sha
    DIST_DIR.mkdir(parents=True, exist_ok=True)
    if payload_zip.resolve() != dist_zip.resolve():
        shutil.copy2(payload_zip, dist_zip)
    src_sha = payload_zip.parent / f"{payload_zip.name}.sha256"
    if src_sha.is_file() and src_sha.resolve() != dist_sha.resolve():
        shutil.copy2(src_sha, dist_sha)
    return dist_zip, dist_sha


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="POE2 오버레이 가이드 릴리즈 빌더")
    parser.add_argument("--dry-run", action="store_true", help="실제 PyInstaller 실행 없이 명령만 출력")
    parser.add_argument("--clean", action="store_true", help="PyInstaller 캐시(--clean)까지 초기화 후 전체 빌드")
    parser.add_argument(
        "--skip-setup",
        "--fast",
        dest="skip_setup",
        action="store_true",
        help="Poe2GuideSetup.exe 생성을 건너뛰고 경량 payload.zip(+sha256)만 빌드",
    )
    args = parser.parse_args(argv)

    if not args.dry_run and BUILD_STAGE_DIR.exists():
        shutil.rmtree(BUILD_STAGE_DIR, ignore_errors=True)
    BUILD_STAGE_DIR.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        overlay_exe = build_overlay_exe(dry_run=True, clean=args.clean)
        mcp_exe = build_mcp_exe(dry_run=True, clean=args.clean)
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            fut_overlay = pool.submit(build_overlay_exe, dry_run=False, clean=args.clean)
            fut_mcp = pool.submit(build_mcp_exe, dry_run=False, clean=args.clean)
            overlay_exe = fut_overlay.result()
            mcp_exe = fut_mcp.result()

    payload_zip = create_payload_zip(
        overlay_exe=overlay_exe,
        mcp_exe=mcp_exe,
        out_zip=BUILD_STAGE_DIR / "payload.zip",
        dry_run=args.dry_run,
    )
    dist_zip, dist_sha = _sync_fast_release_assets(payload_zip, dry_run=args.dry_run)
    if args.skip_setup:
        print(f"\n[DONE] 경량 고속 업데이트 패키지: {dist_zip} ({dist_sha})")
        return 0

    setup_exe = build_setup_exe(payload_zip=payload_zip, dry_run=args.dry_run, clean=args.clean)
    print(f"\n[DONE] 최종 설치 파일 경로: {setup_exe} (+ {dist_zip.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
