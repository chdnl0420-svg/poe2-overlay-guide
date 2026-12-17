"""POE2 가이드 다크 판타지 아이스 블루 설치 마법사 (PySide6 + --silent 자동 업데이트 지원)."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, Optional

DEFAULT_APP_DIR_NAME = "POE2GuideOverlay"
OVERLAY_EXE_NAME = "Poe2GuideOverlay.exe"
MCP_EXE_NAME = "Poe2GuideMCP.exe"
SHORTCUT_NAME = "POE2 가이드 오버레이.lnk"


def get_resource_dir() -> Path:
    """PyInstaller --onefile 번들(_MEIPASS) 또는 개발 디렉터리 반환."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass)
    return Path(__file__).resolve().parent


def load_installer_version() -> str:
    for base in (get_resource_dir(), Path(__file__).resolve().parent):
        cfg = base / "version.json"
        if cfg.exists():
            try:
                data = json.loads(cfg.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("version"):
                    return str(data["version"])
            except Exception:
                pass
    return "1.0.0"


def default_install_dir() -> Path:
    local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(local_app) / DEFAULT_APP_DIR_NAME


def default_payload_zip() -> Path:
    res = get_resource_dir()
    for cand in (res / "payload.zip", res / "build_stage" / "payload.zip"):
        if cand.exists():
            return cand
    return res / "payload.zip"


def kill_running_overlay() -> None:
    """기존 실행 중인 Poe2GuideOverlay.exe가 있으면 안전 종료."""
    if sys.platform != "win32":
        return
    try:
        subprocess.run(
            ["taskkill", "/F", "/IM", OVERLAY_EXE_NAME],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
        time.sleep(0.35)
    except Exception:
        pass


def register_antigravity_mcp(
    install_dir: Path,
    config_path_override: Optional[Path] = None,
) -> Dict[str, str]:
    """~/.gemini/antigravity/mcp_config.json을 .bak 백업 후 poe2-guide 항목 안전 병합."""
    cfg_path = (
        Path(config_path_override)
        if config_path_override is not None
        else Path.home() / ".gemini" / "antigravity" / "mcp_config.json"
    )
    cfg_path.parent.mkdir(parents=True, exist_ok=True)

    data: Dict[str, Any] = {}
    backup_path_str = ""
    if cfg_path.exists():
        backup_path = cfg_path.with_suffix(cfg_path.suffix + f".bak.{int(time.time())}")
        shutil.copy2(cfg_path, backup_path)
        backup_path_str = str(backup_path)
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                data = loaded
        except Exception:
            data = {}

    servers = data.get("mcpServers")
    if not isinstance(servers, dict):
        servers = {}

    mcp_exe = str((Path(install_dir) / MCP_EXE_NAME).resolve())
    servers["poe2-guide"] = {
        "command": mcp_exe,
        "args": [],
    }
    data["mcpServers"] = servers

    tmp = cfg_path.with_suffix(cfg_path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, cfg_path)
    return {
        "config_path": str(cfg_path),
        "backup_path": backup_path_str,
        "command": mcp_exe,
    }


def resolve_app_icon_path() -> Optional[Path]:
    for base in (get_resource_dir(), Path(__file__).resolve().parent):
        cand = base / "assets" / "app_icon.ico"
        if cand.exists():
            return cand
    return None


def _ps_escape(text: str) -> str:
    return text.replace("'", "''")


def create_windows_shortcuts(install_dir: Path) -> None:
    """PowerShell WScript.Shell로 바탕화면 및 시작 메뉴 .lnk 바로가기 생성."""
    if sys.platform != "win32":
        return
    target_exe = (Path(install_dir) / OVERLAY_EXE_NAME).resolve()
    workdir = Path(install_dir).resolve()
    installed_ico = (workdir / "assets" / "app_icon.ico").resolve()
    icon_loc = f"{installed_ico},0" if installed_ico.exists() else f"{target_exe},0"

    desktop_dir = Path(os.environ.get("USERPROFILE", str(Path.home()))) / "Desktop"
    start_menu_dir = (
        Path(os.environ.get("APPDATA", str(Path.home() / "AppData" / "Roaming")))
        / "Microsoft"
        / "Windows"
        / "Start Menu"
        / "Programs"
    )

    shortcut_paths = [
        desktop_dir / SHORTCUT_NAME,
        start_menu_dir / SHORTCUT_NAME,
    ]
    cmds = ["$ws = New-Object -ComObject WScript.Shell"]
    for sc in shortcut_paths:
        sc.parent.mkdir(parents=True, exist_ok=True)
        cmds.append(
            f"$s = $ws.CreateShortcut('{_ps_escape(str(sc))}'); "
            f"$s.TargetPath = '{_ps_escape(str(target_exe))}'; "
            f"$s.WorkingDirectory = '{_ps_escape(str(workdir))}'; "
            f"$s.IconLocation = '{_ps_escape(icon_loc)}'; "
            f"$s.Description = 'POE2 레인저 데드아이 아이스샷 오버레이 가이드'; "
            f"$s.Save()"
        )

    ps_script = "; ".join(cmds)
    subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=15,
        check=False,
    )
    # Windows 탐색기 및 작업표시줄 아이콘 캐시 즉시 새로고침
    try:
        import ctypes

        ctypes.windll.shell32.SHChangeNotify(0x08000000, 0x0000, None, None)
    except Exception:
        pass
    try:
        subprocess.run(
            ["ie4uinit.exe", "-show"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
    except Exception:
        pass


def _copy_zip_member_with_retry(
    zf: zipfile.ZipFile,
    member: zipfile.ZipInfo,
    member_dest: Path,
    max_retries: int = 10,
    delay_sec: float = 0.35,
    kill_cb: Optional[Callable[[], None]] = None,
) -> None:
    """Windows exe 핸들 잠금(PermissionError [Errno 13]) 해제를 기다리며 최대 max_retries회 재시도해 안전하게 복사합니다."""
    if member_dest.name == MCP_EXE_NAME and member_dest.is_file():
        with tempfile.NamedTemporaryFile(dir=member_dest.parent, delete=False) as staged:
            replacement = Path(staged.name)
        previous = replacement.with_suffix(".previous")
        try:
            with zf.open(member) as src, replacement.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            try:
                replacement.replace(member_dest)
            except PermissionError:
                member_dest.rename(previous)
                try:
                    replacement.rename(member_dest)
                except OSError:
                    previous.rename(member_dest)
                    raise
                try:
                    previous.unlink()
                except PermissionError:
                    pass
            return
        finally:
            replacement.unlink(missing_ok=True)
    total_attempts = max(1, int(max_retries))
    last_err: Optional[PermissionError] = None
    for attempt in range(1, total_attempts + 1):
        try:
            with zf.open(member, "r") as src, member_dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            return
        except PermissionError as exc:
            last_err = exc
            if attempt >= total_attempts:
                raise
            if kill_cb is not None and attempt in (1, 3):
                try:
                    kill_cb()
                except Exception:
                    pass
            time.sleep(max(0.0, float(delay_sec)))
    if last_err is not None:
        raise last_err


def install_payload(
    payload_zip: Path,
    install_dir: Path,
    register_antigravity: bool = True,
    create_shortcuts: bool = True,
    progress_cb: Optional[Callable[[int, str], None]] = None,
    mcp_config_override: Optional[Path] = None,
    kill_running: bool = True,
) -> Dict[str, Any]:
    """payload.zip 압축 해제 → MCP 등록 → 바로가기 생성까지 일괄 수행."""
    def emit(pct: int, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, msg)

    zip_path = Path(payload_zip)
    dest_dir = Path(install_dir).resolve()
    if not zip_path.exists():
        raise FileNotFoundError(f"설치 패키지(payload.zip)를 찾을 수 없습니다: {zip_path}")

    emit(5, "기존 실행 중인 POE2 오버레이 확인 중...")
    if kill_running:
        kill_running_overlay()

    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted_files = 0

    emit(15, f"설치 폴더 준비 완료: {dest_dir}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = zf.infolist()
        total = max(1, len(members))
        for idx, member in enumerate(members, start=1):
            # Zip-slip 경로 탈출 방지
            member_dest = (dest_dir / member.filename).resolve()
            if not str(member_dest).startswith(str(dest_dir)):
                raise ValueError(f"안전하지 않은 압축 경로 감지: {member.filename}")
            if member.is_dir():
                member_dest.mkdir(parents=True, exist_ok=True)
            else:
                member_dest.parent.mkdir(parents=True, exist_ok=True)
                _copy_zip_member_with_retry(
                    zf,
                    member,
                    member_dest,
                    max_retries=10,
                    delay_sec=0.35,
                    kill_cb=(kill_running_overlay if kill_running else None),
                )
                extracted_files += 1
            pct = 15 + int((idx / total) * 60)
            emit(pct, f"파일 설치 중 ({idx}/{total}): {member.filename}")

    mcp_result: Optional[Dict[str, str]] = None
    if register_antigravity:
        emit(82, "Antigravity MCP 설정 등록 중...")
        mcp_result = register_antigravity_mcp(dest_dir, config_path_override=mcp_config_override)

    if create_shortcuts:
        emit(92, "바탕화면 및 시작 메뉴 바로가기 생성 중...")
        create_windows_shortcuts(dest_dir)

    emit(100, "설치가 완료되었습니다!")
    return {
        "install_dir": str(dest_dir),
        "extracted_files": extracted_files,
        "mcp_result": mcp_result,
        "shortcuts_created": bool(create_shortcuts),
        "overlay_exe": str(dest_dir / OVERLAY_EXE_NAME),
    }


def launch_installed_overlay(install_dir: Path) -> bool:
    exe = (Path(install_dir) / OVERLAY_EXE_NAME).resolve()
    if not exe.exists():
        return False
    if sys.platform == "win32":
        import ctypes

        try:
            rc = ctypes.windll.shell32.ShellExecuteW(
                None,
                "runas",
                str(exe),
                None,
                str(exe.parent),
                1,
            )
            if rc > 32:
                return True
        except Exception:
            pass
        try:
            os.startfile(str(exe))
            return True
        except Exception:
            return False

    subprocess.Popen([str(exe)], cwd=str(exe.parent), close_fds=True)
    return True


# ---------- PySide6 Dark Fantasy Installer GUI ----------

STYLESHEET = """
QWidget {
    background-color: #0B1018;
    color: #E2E8F0;
    font-family: "Malgun Gothic", "맑은 고딕", sans-serif;
    font-size: 13px;
}
QFrame#Card {
    background-color: #121A26;
    border: 1px solid #1E293B;
    border-radius: 10px;
}
QLabel#Title {
    color: #38BDF8;
    font-size: 20px;
    font-weight: 700;
}
QLabel#VersionBadge {
    color: #E0B05C;
    background-color: #1C2536;
    border: 1px solid #E0B05C;
    border-radius: 6px;
    padding: 3px 8px;
    font-weight: 700;
    font-size: 12px;
}
QLabel#SubTitle {
    color: #94A3B8;
    font-size: 12px;
}
QLineEdit {
    background-color: #0B1018;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 7px 10px;
    color: #F8FAFC;
}
QLineEdit:focus {
    border-color: #38BDF8;
}
QCheckBox {
    spacing: 8px;
    color: #E2E8F0;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #475569;
    background-color: #0B1018;
}
QCheckBox::indicator:checked {
    background-color: #38BDF8;
    border-color: #38BDF8;
}
QProgressBar {
    background-color: #0B1018;
    border: 1px solid #334155;
    border-radius: 6px;
    text-align: center;
    color: #F8FAFC;
    height: 20px;
}
QProgressBar::chunk {
    background-color: #38BDF8;
    border-radius: 5px;
}
QPushButton {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 8px 16px;
    color: #F8FAFC;
    font-weight: 600;
}
QPushButton:hover {
    border-color: #38BDF8;
}
QPushButton#PrimaryBtn {
    background-color: #0284C7;
    border: 1px solid #38BDF8;
    color: #FFFFFF;
}
QPushButton#PrimaryBtn:hover {
    background-color: #0369A1;
}
QPushButton#PrimaryBtn:disabled {
    background-color: #1E293B;
    color: #64748B;
    border-color: #334155;
}
"""


def build_installer_window(payload_zip: Optional[Path] = None):
    """PySide6 설치 마법사 메인 윈도우 생성 (GUI 스모크 테스트에서도 직접 호출 가능)."""
    from PySide6.QtCore import Qt, QThread, Signal
    from PySide6.QtWidgets import (
        QCheckBox,
        QFileDialog,
        QFrame,
        QHBoxLayout,
        QLabel,
        QLineEdit,
        QMessageBox,
        QProgressBar,
        QPushButton,
        QVBoxLayout,
        QWidget,
    )

    class InstallWorker(QThread):
        progress = Signal(int, str)
        finished_ok = Signal(dict)
        failed = Signal(str)

        def __init__(
            self,
            zip_path: Path,
            install_dir: Path,
            reg_mcp: bool,
            shortcuts: bool,
        ) -> None:
            super().__init__()
            self.zip_path = zip_path
            self.install_dir = install_dir
            self.reg_mcp = reg_mcp
            self.shortcuts = shortcuts

        def run(self) -> None:
            try:
                res = install_payload(
                    payload_zip=self.zip_path,
                    install_dir=self.install_dir,
                    register_antigravity=self.reg_mcp,
                    create_shortcuts=self.shortcuts,
                    progress_cb=lambda pct, msg: self.progress.emit(pct, msg),
                )
                self.finished_ok.emit(res)
            except Exception as exc:
                self.failed.emit(str(exc))

    class InstallerWindow(QWidget):
        def __init__(self, zip_override: Optional[Path] = None) -> None:
            super().__init__()
            self.version = load_installer_version()
            self.payload_zip = zip_override or default_payload_zip()
            self.worker: Optional[InstallWorker] = None

            self.setWindowTitle(f"POE2 가이드 설치 마법사 v{self.version}")
            self.setFixedSize(560, 410)
            self.setStyleSheet(STYLESHEET)
            icon_path = resolve_app_icon_path()
            if icon_path is not None:
                from PySide6.QtGui import QIcon

                self.setWindowIcon(QIcon(str(icon_path)))

            root = QVBoxLayout(self)
            root.setContentsMargins(20, 20, 20, 20)
            root.setSpacing(14)

            # Header
            header = QHBoxLayout()
            title = QLabel("❄️ POE2 가이드 설치 마법사")
            title.setObjectName("Title")
            badge = QLabel(f"v{self.version}")
            badge.setObjectName("VersionBadge")
            header.addWidget(title)
            header.addStretch(1)
            header.addWidget(badge)
            root.addLayout(header)

            sub = QLabel("카카오 POE2 1.0 레인저 데드아이 아이스샷 오버레이 & 내장 MCP 서버 설치")
            sub.setObjectName("SubTitle")
            root.addWidget(sub)

            # Card
            card = QFrame()
            card.setObjectName("Card")
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(16, 16, 16, 16)
            card_layout.setSpacing(12)

            path_label = QLabel("설치 경로")
            path_label.setStyleSheet("color: #E0B05C; font-weight: 700;")
            card_layout.addWidget(path_label)

            path_row = QHBoxLayout()
            self.path_edit = QLineEdit(str(default_install_dir()))
            self.browse_btn = QPushButton("찾아보기")
            self.browse_btn.clicked.connect(self._browse_dir)
            path_row.addWidget(self.path_edit, 1)
            path_row.addWidget(self.browse_btn)
            card_layout.addLayout(path_row)

            self.chk_mcp = QCheckBox("Antigravity MCP 자동 등록 (~/.gemini/antigravity/mcp_config.json)")
            self.chk_mcp.setChecked(True)
            self.chk_shortcuts = QCheckBox("바탕화면 · 시작 메뉴 바로가기 생성 (관리자 권한 실행)")
            self.chk_shortcuts.setChecked(True)
            self.chk_launch = QCheckBox("설치 완료 후 POE2 가이드 바로 실행")
            self.chk_launch.setChecked(True)

            card_layout.addWidget(self.chk_mcp)
            card_layout.addWidget(self.chk_shortcuts)
            card_layout.addWidget(self.chk_launch)
            root.addWidget(card)

            # Progress & Log
            self.progress_bar = QProgressBar()
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            self.log_label = QLabel("설치 준비 완료. [설치 시작] 버튼을 눌러 진행하세요.")
            self.log_label.setStyleSheet("color: #94A3B8; font-size: 12px;")
            root.addWidget(self.progress_bar)
            root.addWidget(self.log_label)

            # Buttons
            btn_row = QHBoxLayout()
            btn_row.addStretch(1)
            self.install_btn = QPushButton("설치 시작")
            self.install_btn.setObjectName("PrimaryBtn")
            self.install_btn.clicked.connect(self._start_install)
            self.close_btn = QPushButton("닫기")
            self.close_btn.clicked.connect(self.close)
            btn_row.addWidget(self.install_btn)
            btn_row.addWidget(self.close_btn)
            root.addLayout(btn_row)

        def _browse_dir(self) -> None:
            chosen = QFileDialog.getExistingDirectory(self, "설치 폴더 선택", self.path_edit.text())
            if chosen:
                self.path_edit.setText(chosen)

        def _start_install(self) -> None:
            target = Path(self.path_edit.text().strip() or str(default_install_dir()))
            self.install_btn.setEnabled(False)
            self.browse_btn.setEnabled(False)
            self.progress_bar.setValue(0)

            self.worker = InstallWorker(
                zip_path=self.payload_zip,
                install_dir=target,
                reg_mcp=self.chk_mcp.isChecked(),
                shortcuts=self.chk_shortcuts.isChecked(),
            )
            self.worker.progress.connect(self._on_progress)
            self.worker.finished_ok.connect(self._on_finished)
            self.worker.failed.connect(self._on_failed)
            self.worker.start()

        def _on_progress(self, pct: int, msg: str) -> None:
            self.progress_bar.setValue(pct)
            self.log_label.setText(msg)

        def _on_finished(self, res: dict) -> None:
            self.progress_bar.setValue(100)
            self.log_label.setText(f"설치 완료! ({res['extracted_files']}개 파일 설치됨)")
            self.install_btn.setText("설치 완료")
            if self.chk_launch.isChecked():
                launch_installed_overlay(Path(res["install_dir"]))
                self.close()
            else:
                QMessageBox.information(
                    self,
                    "설치 완료",
                    f"POE2 가이드 설치가 완료되었습니다.\n경로: {res['install_dir']}",
                )

        def _on_failed(self, err: str) -> None:
            self.install_btn.setEnabled(True)
            self.browse_btn.setEnabled(True)
            self.log_label.setText(f"설치 실패: {err}")
            QMessageBox.critical(self, "설치 오류", f"설치 중 오류가 발생했습니다:\n{err}")

    return InstallerWindow(zip_override=payload_zip)


def parse_installer_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    raw = list(sys.argv[1:] if argv is None else argv)
    normalized: list[str] = []
    for tok in raw:
        upper = tok.upper()
        if upper in ("/VERYSILENT", "/SILENT"):
            normalized.append("--silent")
        elif upper in ("/SUPPRESSMSGBOXES", "/NORESTART"):
            continue
        else:
            normalized.append(tok)

    parser = argparse.ArgumentParser(description="POE2 가이드 설치 마법사")
    parser.add_argument("--silent", action="store_true", help="GUI 없이 자동 업데이트용 무인 설치")
    parser.add_argument("--install-dir", type=str, default="", help="설치 대상 폴더")
    parser.add_argument("--payload", type=str, default="", help="payload.zip 경로 지정")
    parser.add_argument("--no-launch", action="store_true", help="무인 설치 후 앱 자동 실행 안 함")
    args, _unknown = parser.parse_known_args(normalized)
    return args


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_installer_args(argv)

    zip_path = Path(args.payload) if args.payload else default_payload_zip()
    dest = Path(args.install_dir) if args.install_dir else default_install_dir()

    if args.silent:
        res = install_payload(
            payload_zip=zip_path,
            install_dir=dest,
            register_antigravity=True,
            create_shortcuts=True,
            progress_cb=lambda pct, msg: print(f"[{pct:3d}%] {msg}"),
        )
        if not args.no_launch:
            launch_installed_overlay(Path(res["install_dir"]))
        return 0

    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("POE2Guide.Installer.102")
        except Exception:
            pass

    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    app = QApplication(sys.argv)
    icon_path = resolve_app_icon_path()
    if icon_path is not None:
        app.setWindowIcon(QIcon(str(icon_path)))
    win = build_installer_window(payload_zip=zip_path)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
