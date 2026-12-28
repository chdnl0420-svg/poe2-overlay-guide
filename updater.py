"""POE2 오버레이 가이드 GitHub Releases 자동 업데이터 (순수 표준 라이브러리)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

DEFAULT_VERSION = "1.0.0"
DEFAULT_REPO = "chdnl0420-svg/poe2-overlay-guide"
DEFAULT_ASSET_NAME = "Poe2GuideSetup.exe"
FAST_PAYLOAD_ASSET_NAME = "payload.zip"
FAST_SHA256_ASSET_NAME = "payload.zip.sha256"
OVERLAY_EXE_NAME = "Poe2GuideOverlay.exe"
MCP_EXE_NAME = "Poe2GuideMCP.exe"
USER_AGENT = "poe2-overlay-guide-updater/1.0"

_SEMVER_RE = re.compile(r"(\d+)(?:\.(\d+))?(?:\.(\d+))?")
_SHA256_RE = re.compile(r"\b([0-9a-fA-F]{64})\b")


@dataclass
class UpdateInfo:
    has_update: bool
    current_version: str
    latest_version: str
    download_url: str
    release_notes: str
    html_url: str
    fast_download_url: str = ""
    fast_sha256_url: str = ""
    fast_asset_name: str = ""
    fast_expected_sha256: str = ""


def get_app_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def load_version_config(base_dir: Optional[Path] = None) -> Dict[str, str]:
    root = base_dir or get_app_base_dir()
    cfg_path = root / "version.json"
    default_cfg = {
        "version": DEFAULT_VERSION,
        "github_repo": DEFAULT_REPO,
        "installer_asset_name": DEFAULT_ASSET_NAME,
    }
    if not cfg_path.exists():
        return default_cfg
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return {
                "version": str(raw.get("version") or DEFAULT_VERSION),
                "github_repo": str(raw.get("github_repo") or DEFAULT_REPO),
                "installer_asset_name": str(raw.get("installer_asset_name") or DEFAULT_ASSET_NAME),
            }
    except Exception:
        pass
    return default_cfg


def parse_semver(version: str) -> Tuple[int, int, int]:
    """'v1.0.1', '1.2', '1.0.0-rc1' 등을 (major, minor, patch) 튜플로 변환."""
    cleaned = (version or "").strip()
    m = _SEMVER_RE.search(cleaned)
    if not m:
        return (0, 0, 0)
    major = int(m.group(1) or 0)
    minor = int(m.group(2) or 0)
    patch = int(m.group(3) or 0)
    return (major, minor, patch)


_TAG_FROM_URL_RE = re.compile(r"/releases/tag/([^/?#]+)")


def _certifi_cafile() -> Optional[str]:
    try:
        import certifi
    except Exception:
        return None
    cafile = certifi.where()
    return cafile if isinstance(cafile, str) and cafile and Path(cafile).is_file() else None


def _is_ssl_cert_verify_error(exc: BaseException) -> bool:
    if isinstance(exc, ssl.SSLCertVerificationError):
        return True
    if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, ssl.SSLCertVerificationError):
        return True
    return False


def _urlopen(req: Any, timeout: float) -> Any:
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except Exception as exc:
        if not _is_ssl_cert_verify_error(exc):
            raise
        cafile = _certifi_cafile()
        if not cafile:
            raise
        ctx = ssl.create_default_context(cafile=cafile)
        return urllib.request.urlopen(req, timeout=timeout, context=ctx)


def _default_fetch_json(url: str, timeout: float) -> Any:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/vnd.github+json",
        },
    )
    with _urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def _default_resolve_redirect_url(url: str, timeout: float) -> str:
    """GitHub 웹 /releases/latest 리다이렉트 최종 URL 조회 (API 레이트 제한 없음)."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml",
        },
    )
    with _urlopen(req, timeout=timeout) as resp:
        return str(resp.geturl() or "")


def _check_via_web_redirect(
    repo: str,
    cur_clean: str,
    installer_asset_name: str,
    timeout: float,
    redirect_fetcher: Callable[[str, float], str],
) -> Optional[UpdateInfo]:
    latest_web_url = f"https://github.com/{repo}/releases/latest"
    final_url = redirect_fetcher(latest_web_url, timeout)
    m = _TAG_FROM_URL_RE.search(final_url or "")
    if not m:
        return None
    tag = m.group(1).strip()
    latest_clean = tag.lstrip("vV")
    has_update = parse_semver(latest_clean) > parse_semver(cur_clean)
    asset = (installer_asset_name or DEFAULT_ASSET_NAME).strip()
    download_url = (
        f"https://github.com/{repo}/releases/download/{tag}/{asset}"
        if asset
        else ""
    )
    fast_download_url = f"https://github.com/{repo}/releases/download/{tag}/payload.zip"
    fast_sha256_url = f"https://github.com/{repo}/releases/download/{tag}/payload.zip.sha256"
    return UpdateInfo(
        has_update=has_update,
        current_version=cur_clean,
        latest_version=latest_clean,
        download_url=download_url,
        release_notes="",
        html_url=final_url,
        fast_download_url=fast_download_url,
        fast_sha256_url=fast_sha256_url,
        fast_asset_name="payload.zip",
    )


def check_for_update(
    current_version: str,
    github_repo: str,
    timeout: float = 4.0,
    installer_asset_name: str = DEFAULT_ASSET_NAME,
    fetcher: Optional[Callable[[str, float], Any]] = None,
    redirect_fetcher: Optional[Callable[[str, float], str]] = None,
) -> UpdateInfo:
    """GitHub Releases 최신 버전을 확인하고 UpdateInfo를 반환 (API 403 시 웹 리다이렉트 폴백)."""
    cur_clean = (current_version or DEFAULT_VERSION).strip().lstrip("vV")
    safe_default = UpdateInfo(
        has_update=False,
        current_version=cur_clean,
        latest_version=cur_clean,
        download_url="",
        release_notes="",
        html_url="",
    )
    repo = (github_repo or "").strip().strip("/")
    if not repo or "/" not in repo:
        return safe_default

    url = f"https://api.github.com/repos/{repo}/releases/latest"
    fetch = fetcher or _default_fetch_json
    resolve_redirect = redirect_fetcher or _default_resolve_redirect_url

    try:
        data = fetch(url, timeout)
        if isinstance(data, dict):
            tag = str(data.get("tag_name") or data.get("name") or "").strip()
            if tag:
                latest_clean = tag.lstrip("vV")
                has_update = parse_semver(latest_clean) > parse_semver(cur_clean)

                download_url = ""
                fast_download_url = ""
                fast_sha256_url = ""
                fast_asset_name = ""
                fast_expected_sha256 = ""
                assets = data.get("assets") or []
                target_lower = (installer_asset_name or DEFAULT_ASSET_NAME).lower()
                if isinstance(assets, list):
                    for asset in assets:
                        if not isinstance(asset, dict):
                            continue
                        name = str(asset.get("name") or "")
                        name_low = name.lower()
                        url_str = str(asset.get("browser_download_url") or "")
                        if name_low == target_lower and not download_url:
                            download_url = url_str
                        elif name_low == FAST_PAYLOAD_ASSET_NAME and not fast_download_url:
                            fast_download_url = url_str
                            fast_asset_name = name
                            digest = str(asset.get("digest") or "")
                            if digest.lower().startswith("sha256:"):
                                m_dig = _SHA256_RE.search(digest)
                                if m_dig:
                                    fast_expected_sha256 = m_dig.group(1).lower()
                        elif name_low == FAST_SHA256_ASSET_NAME and not fast_sha256_url:
                            fast_sha256_url = url_str
                    if not download_url:
                        for asset in assets:
                            if not isinstance(asset, dict):
                                continue
                            name = str(asset.get("name") or "")
                            if name.lower().endswith(".exe"):
                                download_url = str(asset.get("browser_download_url") or "")
                                break
                    if not fast_sha256_url and not fast_expected_sha256:
                        fast_download_url = ""
                        fast_asset_name = ""

                return UpdateInfo(
                    has_update=has_update,
                    current_version=cur_clean,
                    latest_version=latest_clean,
                    download_url=download_url or fast_download_url,
                    release_notes=str(data.get("body") or "").strip(),
                    html_url=str(data.get("html_url") or "").strip(),
                    fast_download_url=fast_download_url,
                    fast_sha256_url=fast_sha256_url,
                    fast_asset_name=fast_asset_name,
                    fast_expected_sha256=fast_expected_sha256,
                )
    except Exception:
        pass

    # API 실패(403 rate limit 등) 시 호출 제한 없는 웹 리다이렉트 폴백
    try:
        fallback = _check_via_web_redirect(
            repo=repo,
            cur_clean=cur_clean,
            installer_asset_name=installer_asset_name,
            timeout=timeout,
            redirect_fetcher=resolve_redirect,
        )
        if fallback is not None:
            return fallback
    except Exception:
        pass

    return safe_default


def download_installer(
    download_url: str,
    dest_path: Path,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    timeout: float = 60.0,
) -> Path:
    """설치 파일을 임시 파일(.part)로 내려받은 뒤 원자적으로 교체."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_suffix(dest.suffix + ".part")

    req = urllib.request.Request(download_url, headers={"User-Agent": USER_AGENT})
    downloaded = 0
    with _urlopen(req, timeout=timeout) as resp:
        total_hdr = resp.headers.get("Content-Length")
        total = int(total_hdr) if total_hdr and total_hdr.isdigit() else 0
        with part_path.open("wb") as f:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                f.write(chunk)
                downloaded += len(chunk)
                if progress_cb is not None:
                    progress_cb(downloaded, total)

    os.replace(part_path, dest)
    return dest


def launch_installer_and_exit(
    installer_path: Path,
    silent: bool = False,
    exit_app: bool = True,
) -> None:
    """다운로드된 설치 마법사를 실행하고 필요 시 현재 앱을 종료 (Windows UAC runas 지원)."""
    exe = Path(installer_path).resolve()
    if not exe.exists():
        raise FileNotFoundError(f"설치 파일을 찾을 수 없습니다: {exe}")

    if sys.platform == "win32":
        import ctypes

        params = "--silent" if silent else ""
        rc = ctypes.windll.shell32.ShellExecuteW(
            None,
            "runas",
            str(exe),
            params,
            str(exe.parent),
            1,
        )
        if rc <= 32:
            raise OSError(f"설치 파일 실행 실패 (ShellExecuteW code={rc})")
        if exit_app:
            sys.exit(0)
        return

    args = [str(exe)]
    if silent:
        args.append("--silent")
    subprocess.Popen(args, close_fds=True)
    if exit_app:
        sys.exit(0)


def parse_sha256_text(raw: str) -> str:
    m = _SHA256_RE.search(raw or "")
    return m.group(1).lower() if m else ""


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def verify_file_sha256(path: Path, expected_sha256: str) -> bool:
    expected = parse_sha256_text(expected_sha256)
    if not expected or not Path(path).is_file():
        return False
    return compute_file_sha256(path) == expected


def fetch_expected_sha256(sha256_url: str, timeout: float = 8.0) -> str:
    if not sha256_url:
        return ""
    req = urllib.request.Request(sha256_url, headers={"User-Agent": USER_AGENT})
    with _urlopen(req, timeout=timeout) as resp:
        text = resp.read(1024).decode("utf-8", errors="replace")
    return parse_sha256_text(text)


def select_fast_update_asset(info: Any, app_dir: Optional[Path] = None) -> Tuple[str, str]:
    """payload.zip + SHA256 + 로컬 Poe2GuideMCP.exe가 모두 있으면 경량 zip 경로를 선택."""
    fast_url = str(getattr(info, "fast_download_url", "") or "").strip()
    sha_url = str(getattr(info, "fast_sha256_url", "") or "").strip()
    sha_hex = str(getattr(info, "fast_expected_sha256", "") or "").strip()
    base = Path(app_dir) if app_dir is not None else get_app_base_dir()
    if fast_url and (sha_url or parse_sha256_text(sha_hex)) and (base / MCP_EXE_NAME).is_file():
        return fast_url, "zip"
    return str(getattr(info, "download_url", "") or ""), "exe"


def wait_for_pid_exit(pid: int, timeout: float = 15.0) -> bool:
    """지정 PID가 종료될 때까지 대기."""
    if not pid or pid <= 0:
        return True
    deadline = time.monotonic() + max(0.0, float(timeout))
    if sys.platform == "win32":
        import ctypes

        SYNCHRONIZE = 0x00100000
        WAIT_OBJECT_0 = 0x00000000
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(SYNCHRONIZE, False, int(pid))
        if not handle:
            return True
        try:
            ms = max(0, int((deadline - time.monotonic()) * 1000))
            res = kernel32.WaitForSingleObject(handle, ms)
            return res == WAIT_OBJECT_0
        finally:
            kernel32.CloseHandle(handle)

    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except OSError:
            return True
        time.sleep(0.05)
    return False


def _replace_zip_member(
    zf: zipfile.ZipFile,
    member: zipfile.ZipInfo,
    member_dest: Path,
    max_retries: int = 12,
    delay_sec: float = 0.25,
) -> None:
    """잠긴 EXE를 포함한 ZIP 멤버를 원자적 교체 및 재시도로 안전하게 설치."""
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

    attempts = max(1, int(max_retries))
    last_err: Optional[PermissionError] = None
    for attempt in range(1, attempts + 1):
        try:
            with zf.open(member, "r") as src, member_dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            return
        except PermissionError as exc:
            last_err = exc
            if attempt >= attempts:
                raise
            time.sleep(max(0.0, float(delay_sec)))
    if last_err is not None:
        raise last_err


def cleanup_previous_artifacts(install_dir: Path) -> int:
    """이전 업데이트에서 남은 tmp*.previous 잔여 파일을 안전 정리."""
    removed = 0
    dest = Path(install_dir)
    if not dest.is_dir():
        return 0
    for stale in dest.glob("tmp*.previous"):
        if stale.is_file():
            try:
                stale.unlink()
                removed += 1
            except OSError:
                pass
    return removed


def apply_payload_zip(
    payload_zip: Path,
    install_dir: Path,
    *,
    expected_sha256: str = "",
    clean_previous: bool = True,
) -> Dict[str, Any]:
    """SHA256 검증 후 payload.zip을 설치 폴더에 직접 압축 해제."""
    zip_path = Path(payload_zip)
    dest_dir = Path(install_dir).resolve()
    if not zip_path.is_file():
        raise FileNotFoundError(f"업데이트 패키지를 찾을 수 없습니다: {zip_path}")
    if expected_sha256 and not verify_file_sha256(zip_path, expected_sha256):
        raise ValueError("payload.zip SHA256 무결성 검증에 실패했습니다.")

    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            member_dest = (dest_dir / member.filename).resolve()
            if not member_dest.is_relative_to(dest_dir):
                raise ValueError(f"안전하지 않은 압축 경로 감지: {member.filename}")
            if member.is_dir():
                member_dest.mkdir(parents=True, exist_ok=True)
            else:
                member_dest.parent.mkdir(parents=True, exist_ok=True)
                _replace_zip_member(zf, member, member_dest)
                extracted += 1

    cleaned = cleanup_previous_artifacts(dest_dir) if clean_previous else 0
    return {
        "install_dir": str(dest_dir),
        "extracted_files": extracted,
        "cleaned_previous": cleaned,
        "overlay_exe": str(dest_dir / OVERLAY_EXE_NAME),
    }


_PYINSTALLER_ENV_KEYS = (
    "_PYI_ARCHIVE_FILE",
    "_PYI_APPLICATION_HOME_DIR",
    "_PYI_PARENT_PROCESS_LEVEL",
    "_PYI_SPLASH_IPC",
    "_MEIPASS",
    "_MEIPASS2",
    "QT_PLUGIN_PATH",
    "QML2_IMPORT_PATH",
    "QT_QPA_PLATFORM_PLUGIN_PATH",
)
_PYINSTALLER_ENV_KEYS_UPPER = frozenset(k.upper() for k in _PYINSTALLER_ENV_KEYS)
_MEI_DIR_RE = re.compile(r"^_MEI(\d+)$", re.I)
_BINARY_LOCK_SUFFIXES = frozenset((".dll", ".pyd", ".exe"))


def _is_mei_path(entry: str, temp_root: Path, active_meipass: Optional[Path]) -> bool:
    raw = entry.strip().strip('"')
    if not raw:
        return False
    norm = os.path.normcase(os.path.normpath(raw))
    if active_meipass is not None:
        act = os.path.normcase(os.path.normpath(str(active_meipass)))
        if norm == act or norm.startswith(act + os.sep):
            return True
    temp_prefix = os.path.normcase(os.path.normpath(str(temp_root))) + os.sep
    if norm.startswith(temp_prefix):
        first_part = norm[len(temp_prefix):].split(os.sep, 1)[0]
        if _MEI_DIR_RE.match(first_part):
            return True
    parts = [p for p in norm.split(os.sep) if p]
    return any(_MEI_DIR_RE.match(p) for p in parts)


def _clean_pyinstaller_env(
    base_env: Optional[Dict[str, str]] = None,
    *,
    temp_dir: Optional[Path] = None,
    active_meipass: Optional[Path] = None,
) -> Dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    temp_root = Path(temp_dir) if temp_dir is not None else Path(tempfile.gettempdir())
    meipass = active_meipass
    if meipass is None:
        raw_mp = getattr(sys, "_MEIPASS", None)
        if raw_mp:
            meipass = Path(str(raw_mp))
    for k in list(env.keys()):
        if k.upper() in _PYINSTALLER_ENV_KEYS_UPPER:
            env.pop(k, None)
    for k in list(env.keys()):
        if k.upper() == "PATH":
            entries = [p for p in env[k].split(os.pathsep) if not _is_mei_path(p, temp_root, meipass)]
            env[k] = os.pathsep.join(entries)
    env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
    return env


def _is_admin() -> bool:
    if sys.platform != "win32":
        return False
    try:
        import ctypes

        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            kernel32.OpenProcess.restype = ctypes.c_void_p
            kernel32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
            kernel32.GetExitCodeProcess.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
            kernel32.CloseHandle.restype = wintypes.BOOL

            handle = kernel32.OpenProcess(0x00100000 | 0x1000, False, int(pid))
            if not handle:
                return ctypes.get_last_error() == 5
            try:
                code = wintypes.DWORD(0)
                if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return code.value == 259
                return True
            finally:
                kernel32.CloseHandle(handle)
        except Exception:
            return True
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def _has_locked_binary(dir_path: Path) -> bool:
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateFileW.argtypes = [
            wintypes.LPCWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.c_void_p,
            wintypes.DWORD,
            wintypes.DWORD,
            ctypes.c_void_p,
        ]
        kernel32.CreateFileW.restype = ctypes.c_void_p
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = wintypes.BOOL
        invalid_handle = ctypes.c_void_p(-1).value
        for walk_root, _, files in os.walk(dir_path, followlinks=False):
            for fname in files:
                if os.path.splitext(fname)[1].lower() not in _BINARY_LOCK_SUFFIXES:
                    continue
                full = os.path.join(walk_root, fname)
                if os.path.islink(full):
                    return True
                handle = kernel32.CreateFileW(full, 0xC0000000, 0, None, 3, 0x80, None)
                if not handle or handle == invalid_handle:
                    return True
                kernel32.CloseHandle(handle)
        return False
    except Exception:
        return True


def _norm_path_variants(p: Path) -> set[str]:
    variants = {os.path.normcase(os.path.normpath(str(p)))}
    try:
        variants.add(os.path.normcase(os.path.normpath(str(p.resolve()))))
    except OSError:
        pass
    return variants


def cleanup_stale_mei_dirs(
    temp_dir: Optional[Path] = None,
    *,
    min_age_sec: float = 7200.0,
    active_meipass: Optional[Path] = None,
    now: Optional[float] = None,
    pid_alive_fn: Optional[Callable[[int], bool]] = None,
    binary_locked_fn: Optional[Callable[[Path], bool]] = None,
) -> int:
    root = Path(temp_dir) if temp_dir is not None else Path(tempfile.gettempdir())
    if not root.is_dir():
        return 0
    meipass = active_meipass
    if meipass is None:
        raw_mp = getattr(sys, "_MEIPASS", None)
        if raw_mp:
            meipass = Path(str(raw_mp))
    active_norms = _norm_path_variants(meipass) if meipass is not None else set()
    now_ts = time.time() if now is None else float(now)
    is_alive = pid_alive_fn or _pid_is_alive
    is_locked = binary_locked_fn or _has_locked_binary
    removed = 0
    try:
        entries = list(root.iterdir())
    except OSError:
        return 0
    for child in entries:
        if (child.is_symlink()
                or (hasattr(os.path, "isjunction") and os.path.isjunction(child))
                or not child.is_dir()):
            continue
        m = _MEI_DIR_RE.match(child.name)
        if not m:
            continue
        if active_norms and (active_norms & _norm_path_variants(child)):
            continue
        try:
            age = now_ts - child.stat().st_mtime
        except OSError:
            continue
        if age < float(min_age_sec):
            continue
        digits = m.group(1)
        candidate_pids = [int(digits)]
        for trim in (1, 2, 3):
            if len(digits) > trim:
                candidate_pids.append(int(digits[:-trim]))
        if any(is_alive(p) for p in candidate_pids if p > 0):
            continue
        if is_locked(child):
            continue
        try:
            shutil.rmtree(child, ignore_errors=False)
            removed += 1
        except OSError:
            pass
    return removed


def launch_installed_overlay(install_dir: Path) -> bool:
    exe = (Path(install_dir) / OVERLAY_EXE_NAME).resolve()
    if not exe.exists():
        return False
    clean_env = _clean_pyinstaller_env()
    if sys.platform == "win32":
        if _is_admin():
            try:
                flags = getattr(subprocess, "DETACHED_PROCESS", 0x00000008) | getattr(
                    subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200
                )
                subprocess.Popen(
                    [str(exe)],
                    cwd=str(exe.parent),
                    env=clean_env,
                    close_fds=True,
                    creationflags=flags,
                )
                return True
            except Exception as exc:
                logging.getLogger(__name__).warning("launch_installed_overlay admin Popen failed: %s", exc)
        import ctypes

        saved_env = dict(os.environ)
        try:
            for k in [k for k in list(os.environ.keys()) if k not in clean_env]:
                os.environ.pop(k, None)
            for k, v in clean_env.items():
                if os.environ.get(k) != v:
                    os.environ[k] = v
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
            except Exception as exc:
                logging.getLogger(__name__).warning("launch_installed_overlay ShellExecuteW failed: %s", exc)
            try:
                os.startfile(str(exe))
                return True
            except Exception as exc:
                logging.getLogger(__name__).warning("launch_installed_overlay startfile failed: %s", exc)
                return False
        finally:
            for k in [k for k in list(os.environ.keys()) if k not in saved_env]:
                os.environ.pop(k, None)
            for k, v in saved_env.items():
                if os.environ.get(k) != v:
                    os.environ[k] = v

    subprocess.Popen([str(exe)], cwd=str(exe.parent), env=clean_env, close_fds=True)
    return True


def launch_payload_updater_and_exit(
    payload_zip: Path,
    install_dir: Path,
    *,
    expected_sha256: str = "",
    exit_app: bool = True,
) -> Path:
    """Poe2GuideMCP.exe를 임시 업데이터로 복사 실행해 payload.zip을 직접 적용·재기동."""
    zip_path = Path(payload_zip).resolve()
    dest_dir = Path(install_dir).resolve()
    if not zip_path.is_file():
        raise FileNotFoundError(f"업데이트 패키지를 찾을 수 없습니다: {zip_path}")
    if expected_sha256 and not verify_file_sha256(zip_path, expected_sha256):
        raise ValueError("payload.zip SHA256 무결성 검증에 실패했습니다.")

    mcp_exe = dest_dir / MCP_EXE_NAME
    if not mcp_exe.is_file():
        raise FileNotFoundError(f"MCP 실행 파일이 없습니다: {mcp_exe}")

    try:
        cleanup_stale_mei_dirs()
    except Exception:
        pass

    temp_updater = Path(tempfile.gettempdir()) / f"Poe2GuideUpdater_{os.getpid()}.exe"
    shutil.copy2(mcp_exe, temp_updater)

    cmd = [
        str(temp_updater),
        "--apply-update",
        "--payload",
        str(zip_path),
        "--install-dir",
        str(dest_dir),
        "--wait-pid",
        str(os.getpid()),
    ]
    if expected_sha256:
        cmd.extend(["--sha256", parse_sha256_text(expected_sha256)])

    popen_kwargs: Dict[str, Any] = {
        "close_fds": True,
        "cwd": str(temp_updater.parent),
        "env": _clean_pyinstaller_env(),
    }
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    subprocess.Popen(cmd, **popen_kwargs)
    if exit_app:
        sys.exit(0)
    return temp_updater
