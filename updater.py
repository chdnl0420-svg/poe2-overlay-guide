"""POE2 오버레이 가이드 GitHub Releases 자동 업데이터 (순수 표준 라이브러리)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

DEFAULT_VERSION = "1.0.0"
DEFAULT_REPO = "chdnl0420-svg/poe2-overlay-guide"
DEFAULT_ASSET_NAME = "Poe2GuideSetup.exe"
USER_AGENT = "poe2-overlay-guide-updater/1.0"

_SEMVER_RE = re.compile(r"(\d+)(?:\.(\d+))?(?:\.(\d+))?")


@dataclass
class UpdateInfo:
    has_update: bool
    current_version: str
    latest_version: str
    download_url: str
    release_notes: str
    html_url: str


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


def _default_fetch_json(url: str, timeout: float) -> Any:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/vnd.github+json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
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
    with urllib.request.urlopen(req, timeout=timeout) as resp:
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
    return UpdateInfo(
        has_update=has_update,
        current_version=cur_clean,
        latest_version=latest_clean,
        download_url=download_url,
        release_notes="",
        html_url=final_url,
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
                assets = data.get("assets") or []
                target_lower = (installer_asset_name or DEFAULT_ASSET_NAME).lower()
                if isinstance(assets, list):
                    for asset in assets:
                        if not isinstance(asset, dict):
                            continue
                        name = str(asset.get("name") or "")
                        if name.lower() == target_lower:
                            download_url = str(asset.get("browser_download_url") or "")
                            break
                    if not download_url:
                        for asset in assets:
                            if not isinstance(asset, dict):
                                continue
                            name = str(asset.get("name") or "")
                            if name.lower().endswith(".exe"):
                                download_url = str(asset.get("browser_download_url") or "")
                                break

                return UpdateInfo(
                    has_update=has_update,
                    current_version=cur_clean,
                    latest_version=latest_clean,
                    download_url=download_url,
                    release_notes=str(data.get("body") or "").strip(),
                    html_url=str(data.get("html_url") or "").strip(),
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
    with urllib.request.urlopen(req, timeout=timeout) as resp:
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
