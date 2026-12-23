"""POE2 오버레이 가이드 원클릭 릴리즈 빌더 (PyInstaller -> dist/Poe2GuideSetup.exe).

실행 순서:
  Step 1: Poe2GuideOverlay.exe 빌드 (--onefile --windowed --uac-admin)
  Step 2: Poe2GuideMCP.exe 빌드 (--onefile --console)
  Step 3: dist/EXE 2종 + version.json + data/ 전체를 build_stage/payload.zip으로 패키징
  Step 4: installer_gui.py + payload.zip + version.json으로 단일 설치 마법사 dist/Poe2GuideSetup.exe 빌드
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import List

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
]


def _run(cmd: List[str], dry_run: bool = False) -> None:
    print("[CMD]", " ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def build_overlay_exe(dry_run: bool = False) -> Path:
    """Step 1: Poe2GuideOverlay.exe (--onefile --windowed --uac-admin)."""
    sep = ";" if sys.platform == "win32" else ":"
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--windowed",
        "--uac-admin",
        "--exclude-module", "torch",
        "--exclude-module", "torchvision",
        "--exclude-module", "play_runtime.vision_policy",
        "--exclude-module", "play_runtime.vision_ui_exam",
        "--exclude-module", "play_runtime.vision_nav_exam",
        "--exclude-module", "play_runtime.vision_quest_exam",
        "--name",
        "Poe2GuideOverlay",
        "--add-data",
        f"{DATA_DIR / 'acts_zones.json'}{sep}data",
    ]
    for name in ("__init__.py", "game_worker.ps1", "poe2_label_features.npz", "skill_features.npz",
                 "checkpoint_button.png", "poe2_play_lessons.txt", "reflex_tuning.json",
                 "panels.py", "poe2_quest_goal_matcher.py", "vision_policy.py", "vision_exam.py",
                 "vision_exam_v2.py", "vision_bridge.py", "vision_companions.py",
                 "vision_ui_exam.py", "vision_nav_exam.py", "vision_quest_exam.py",
                 "vision_reward_guard.py"):
        target = ROOT / "play_runtime" / name
        if target.is_symlink() or not target.resolve(strict=False).is_relative_to(ROOT.resolve()):
            raise ValueError(f"Unsafe bundle path: {target}")
        cmd.extend(["--add-data", f"{target}{sep}play_runtime"])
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
    cmd.extend(["--collect-binaries", "cv2"])
    cmd.append(str(ROOT / "main.py"))
    _run(cmd, dry_run=dry_run)
    return DIST_DIR / "Poe2GuideOverlay.exe"


def build_mcp_exe(dry_run: bool = False) -> Path:
    """Step 2: Poe2GuideMCP.exe (--onefile --console)."""
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--console",
        "--name",
        "Poe2GuideMCP",
    ]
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
        str(ROOT / "mcp_server.py"),
    ])
    _run(cmd, dry_run=dry_run)
    return DIST_DIR / "Poe2GuideMCP.exe"


def create_payload_zip(
    overlay_exe: Path,
    mcp_exe: Path,
    out_zip: Path,
    dry_run: bool = False,
) -> Path:
    """Step 3: EXE 2종 + version.json + data/(JSON/CSV 전체)를 payload.zip으로 압축."""
    print(f"[ZIP] Creating {out_zip}")
    if dry_run:
        return out_zip

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for exe in (overlay_exe, mcp_exe):
            if not exe.exists():
                raise FileNotFoundError(f"빌드된 EXE가 없습니다: {exe}")
            zf.write(exe, arcname=exe.name)

        if VERSION_FILE.exists():
            zf.write(VERSION_FILE, arcname="version.json")

        if DATA_DIR.exists():
            for fp in sorted(DATA_DIR.rglob("*")):
                if fp.is_file():
                    rel = fp.relative_to(ROOT).as_posix()
                    zf.write(fp, arcname=rel)

        for asset_name in ("app_icon.ico", "app_icon.png"):
            afp = ASSETS_DIR / asset_name
            if afp.is_file():
                zf.write(afp, arcname=f"assets/{asset_name}")

    print(f"[ZIP] Done: {out_zip} ({out_zip.stat().st_size:,} bytes)")
    return out_zip


def build_setup_exe(payload_zip: Path, dry_run: bool = False) -> Path:
    """Step 4: installer_gui.py + payload.zip + version.json -> dist/Poe2GuideSetup.exe."""
    sep = ";" if sys.platform == "win32" else ":"
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--windowed",
        "--uac-admin",
        "--name",
        "Poe2GuideSetup",
    ]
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


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="POE2 오버레이 가이드 릴리즈 빌더")
    parser.add_argument("--dry-run", action="store_true", help="실제 PyInstaller 실행 없이 명령만 출력")
    args = parser.parse_args(argv)

    if not args.dry_run and BUILD_STAGE_DIR.exists():
        shutil.rmtree(BUILD_STAGE_DIR, ignore_errors=True)
    BUILD_STAGE_DIR.mkdir(parents=True, exist_ok=True)

    overlay_exe = build_overlay_exe(dry_run=args.dry_run)
    mcp_exe = build_mcp_exe(dry_run=args.dry_run)
    payload_zip = create_payload_zip(
        overlay_exe=overlay_exe,
        mcp_exe=mcp_exe,
        out_zip=BUILD_STAGE_DIR / "payload.zip",
        dry_run=args.dry_run,
    )
    setup_exe = build_setup_exe(payload_zip=payload_zip, dry_run=args.dry_run)
    print(f"\n[DONE] 최종 설치 파일 경로: {setup_exe}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
