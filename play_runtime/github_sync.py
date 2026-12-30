"""Bidirectional private GitHub Releases sync for recordings, audits, and models."""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import hashlib
import http.client
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile

import cv2
import numpy as np


SYNC_REPO = "chdnl0420-svg/poe2-guide-sync"
_REPO_OWNER = SYNC_REPO.split("/", 1)[0]
TAG_RECORDINGS = "recordings-inbox"
TAG_AUDIT = "audit-inbox"
TAG_MODELS = "models-latest"
MAX_ZIP_BYTES = 450 * 1024 * 1024
BATCH_ZIP_MAX_BYTES = 120 * 1024 * 1024
BATCH_MAX_SESSIONS = 25
_GITHUB_API = "https://api.github.com"
_AUTH_FILENAME = "github_sync_auth.dat"
_SYNC_STATE_FILENAME = "github_sync_cache.json"
_DEFAULT_AUDIT_LOCK = threading.Lock()
_AUTH_LOCK = threading.Lock()
_MODEL_SYNC_LOCK = threading.Lock()
_RECORDING_UPLOAD_LOCK = threading.Lock()
_UPLOAD_STATE_LOCK = threading.Lock()
_UPLOAD_STATE = {"running": False, "rescan": False, "clear_active": False}
DEFAULT_MODEL_SYNC_INTERVAL_SEC = 600.0
DEFAULT_AUDIT_BATCH_SIZE = 20
DEFAULT_AUDIT_INTERVAL_SEC = 360.0


class _DataBlob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]


class _AssetRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        host = (urllib.parse.urlparse(newurl).hostname or "").lower()
        if host not in ("api.github.com", "uploads.github.com"):
            for hdr in ("Authorization", "authorization"):
                new_req.headers.pop(hdr, None)
                new_req.unredirected_hdrs.pop(hdr, None)
        return new_req


def _default_auth_path() -> Path:
    local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(local_app) / "Poe2Guide" / _AUTH_FILENAME


def _dpapi_protect(raw_bytes: bytes) -> bytes:
    if sys.platform != "win32":
        raise OSError("Windows DPAPI is only available on Windows")
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    buf = (ctypes.c_ubyte * len(raw_bytes)).from_buffer_copy(raw_bytes)
    in_blob = _DataBlob(len(raw_bytes), buf)
    out_blob = _DataBlob()
    if not crypt32.CryptProtectData(ctypes.byref(in_blob), "Poe2GuideGitHubSync", None, None, None, 0, ctypes.byref(out_blob)):
        raise ctypes.WinError()
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _dpapi_unprotect(enc_bytes: bytes) -> bytes:
    if sys.platform != "win32":
        raise OSError("Windows DPAPI is only available on Windows")
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    buf = (ctypes.c_ubyte * len(enc_bytes)).from_buffer_copy(enc_bytes)
    in_blob = _DataBlob(len(enc_bytes), buf)
    out_blob = _DataBlob()
    if not crypt32.CryptUnprotectData(ctypes.byref(in_blob), None, None, None, None, 0, ctypes.byref(out_blob)):
        raise ctypes.WinError()
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        kernel32.LocalFree(out_blob.pbData)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def save_sync_token_dpapi(token: str, auth_path: Path | str | None = None) -> Path:
    clean = str(token or "").strip()
    if not clean:
        raise ValueError("empty token")
    target = Path(auth_path) if auth_path is not None else _default_auth_path()
    protected = _dpapi_protect(clean.encode("utf-8"))
    _atomic_write_bytes(target, protected)
    return target


def load_sync_token_dpapi(auth_path: Path | str | None = None) -> str:
    target = Path(auth_path) if auth_path is not None else _default_auth_path()
    if not target.is_file():
        return ""
    try:
        raw = target.read_bytes()
        if not raw:
            return ""
        return _dpapi_unprotect(raw).decode("utf-8").strip()
    except Exception:
        return ""


def _find_cli_exe(name: str, extra_relpaths: tuple[tuple[str, ...], ...]) -> str:
    found = shutil.which(name)
    if found:
        return found
    roots = (
        os.environ.get("ProgramFiles") or r"C:\Program Files",
        str(Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local")) / "Programs"),
        os.environ.get("ProgramFiles(x86)") or r"C:\Program Files (x86)",
    )
    for base in roots:
        if not base:
            continue
        for rel in extra_relpaths:
            cand = Path(base).joinpath(*rel)
            if cand.is_file():
                return str(cand)
    return ""


def _gh_cli_token() -> str:
    gh = _find_cli_exe("gh", (("GitHub CLI", "gh.exe"),))
    if not gh:
        return ""
    kwargs = {
        "capture_output": True,
        "text": True,
        "timeout": 3.0,
        "stdin": subprocess.DEVNULL,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    attempts = (
        [gh, "auth", "token", "-h", "github.com", "-u", _REPO_OWNER],
        [gh, "auth", "token", "-h", "github.com"],
        [gh, "auth", "token"],
    )
    for cmd in attempts:
        try:
            proc = subprocess.run(cmd, **kwargs)
        except Exception:
            continue
        if proc.returncode == 0:
            tok = (proc.stdout or "").strip()
            if tok:
                return tok
    return ""


def _git_credential_token() -> str:
    git_exe = _find_cli_exe("git", (("Git", "cmd", "git.exe"), ("Git", "bin", "git.exe")))
    if not git_exe:
        return ""
    env = dict(os.environ)
    env["GCM_INTERACTIVE"] = "never"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["GIT_ASKPASS"] = ""
    env["SSH_ASKPASS"] = ""
    env["DISPLAY"] = ""
    kwargs = {
        "capture_output": True,
        "text": True,
        "timeout": 3.0,
        "env": env,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    queries = (
        f"protocol=https\nhost=github.com\nusername={_REPO_OWNER}\n\n",
        "protocol=https\nhost=github.com\n\n",
    )
    for query in queries:
        try:
            proc = subprocess.run([git_exe, "-c", "core.askPass=", "credential", "fill"], input=query, **kwargs)
        except Exception:
            continue
        if proc.returncode != 0:
            continue
        for line in (proc.stdout or "").splitlines():
            if line.startswith("password="):
                tok = line.split("=", 1)[1].strip()
                if tok:
                    return tok
    return ""


def _cache_discovered_token(tok: str, auth_path: Path | str | None = None) -> None:
    try:
        save_sync_token_dpapi(tok, auth_path)
    except Exception:
        pass


def resolve_sync_token(
    auth_path: Path | str | None = None,
    *,
    refresh: bool = False,
    exclude_tokens=(),
) -> tuple[str, str]:
    excluded = {str(t).strip() for t in (exclude_tokens or ()) if str(t).strip()}
    with _AUTH_LOCK:
        for key in ("POE2_GITHUB_SYNC_TOKEN", "GITHUB_TOKEN"):
            val = (os.environ.get(key) or "").strip()
            if val and val not in excluded:
                return val, "env"
        if not refresh:
            dpapi_val = load_sync_token_dpapi(auth_path)
            if dpapi_val and dpapi_val not in excluded:
                return dpapi_val, "dpapi"
        gh_val = _gh_cli_token()
        if gh_val and gh_val not in excluded:
            _cache_discovered_token(gh_val, auth_path)
            return gh_val, "gh"
        git_val = _git_credential_token()
        if git_val and git_val not in excluded:
            _cache_discovered_token(git_val, auth_path)
            return git_val, "git"
        return "", "none"


def _refresh_token_after_401(
    failed_token: str,
    source: str,
    auth_path: Path | str | None = None,
    tried_tokens: set[str] | None = None,
) -> tuple[str, str]:
    if source == "explicit":
        return "", source
    blocked = set(tried_tokens or ())
    if failed_token:
        blocked.add(failed_token)
    new_tok, new_src = resolve_sync_token(auth_path, refresh=True, exclude_tokens=blocked)
    if new_tok and new_tok not in blocked:
        return new_tok, new_src
    return "", new_src


def _github_headers(token: str, *, accept: str = "application/vnd.github+json", content_type: str | None = None) -> dict[str, str]:
    headers = {
        "Accept": accept,
        "User-Agent": "Poe2GuideOverlay-Sync/1.0",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if content_type:
        headers["Content-Type"] = content_type
    return headers


class _ChunkedUploadStream:
    def __init__(self, path: Path, total_size: int, on_chunk=None, chunk_size: int = 65536):
        self.path = path
        self.total_size = int(total_size)
        self.on_chunk = on_chunk
        self.chunk_size = max(4096, int(chunk_size))
        self.sent = 0
        self._fh = None

    def __enter__(self):
        if self._fh is not None:
            self._fh.close()
        self.sent = 0
        self._fh = self.path.open("rb")
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def read(self, size: int = -1) -> bytes:
        if self._fh is None:
            return b""
        n = self.chunk_size if (size is None or size < 0) else min(self.chunk_size, int(size))
        return self._fh.read(n)

    def report_sent(self, count: int) -> None:
        if count <= 0:
            return
        self.sent += int(count)
        if self.on_chunk is not None:
            try:
                self.on_chunk(self.sent, self.total_size)
            except Exception:
                pass


def _emit_progress(progress_cb, payload: dict) -> None:
    if progress_cb is None:
        return
    try:
        progress_cb(dict(payload))
    except Exception:
        pass


_ALLOWED_UPLOAD_HOSTS = ("api.github.com", "uploads.github.com")


def _to_http_message(headers_seq) -> http.client.HTTPMessage:
    msg = http.client.HTTPMessage()
    for k, v in headers_seq or ():
        msg[k] = v
    return msg


def _open_https_connection(parsed: urllib.parse.ParseResult, timeout: float):
    target_host = parsed.hostname or ""
    if parsed.scheme.lower() != "https" or not parsed.netloc or not target_host:
        raise ValueError(f"HTTPS upload requires https scheme and valid host: {parsed.geturl()}")
    if target_host.lower() not in _ALLOWED_UPLOAD_HOSTS:
        raise RuntimeError(f"disallowed upload host: {target_host}")
    proxy_url = None
    if not urllib.request.proxy_bypass(target_host):
        proxies = urllib.request.getproxies()
        proxy_url = proxies.get("https") or proxies.get("all")
    if proxy_url:
        p_raw = proxy_url if "://" in proxy_url else f"http://{proxy_url}"
        p_parsed = urllib.parse.urlparse(p_raw)
        if p_parsed.hostname:
            p_port = p_parsed.port or (443 if p_parsed.scheme.lower() == "https" else 8080)
            conn = http.client.HTTPSConnection(
                p_parsed.hostname + (f":{p_port}" if p_port else ""),
                timeout=timeout,
            )
            tunnel_headers = None
            if p_parsed.username is not None:
                creds = f"{urllib.parse.unquote(p_parsed.username)}:{urllib.parse.unquote(p_parsed.password or '')}"
                tok = base64.b64encode(creds.encode("utf-8")).decode("ascii")
                tunnel_headers = {"Proxy-Authorization": f"Basic {tok}"}
            conn.set_tunnel(target_host, parsed.port or 443, headers=tunnel_headers)
            return conn
    return http.client.HTTPSConnection(parsed.netloc, timeout=timeout)


def _stream_https_upload(
    url: str,
    *,
    method: str,
    headers: dict[str, str],
    stream: _ChunkedUploadStream,
    timeout: float,
) -> tuple[int, bytes, http.client.HTTPMessage]:
    cur_url = url
    req_headers = {k: v for k, v in headers.items() if k.lower() != "content-length"}
    req_headers["Content-Length"] = str(stream.total_size)
    for _ in range(5):
        parsed = urllib.parse.urlparse(cur_url)
        req_path = (parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
        conn = _open_https_connection(parsed, timeout)
        try:
            conn.putrequest(method, req_path)
            for k, v in req_headers.items():
                conn.putheader(k, v)
            conn.endheaders()
            with stream as fh:
                while True:
                    chunk = fh.read(fh.chunk_size)
                    if not chunk:
                        break
                    conn.send(chunk)
                    fh.report_sent(len(chunk))
            resp = conn.getresponse()
            status = int(resp.status)
            raw_hdrs = getattr(resp, "headers", None)
            resp_headers = raw_hdrs if isinstance(raw_hdrs, http.client.HTTPMessage) else _to_http_message(resp.getheaders())
            body = resp.read()
        finally:
            conn.close()
        if status in (301, 302, 303, 307, 308):
            loc = resp_headers.get("location") or ""
            if not loc or status == 303:
                err = RuntimeError(f"GitHub HTTP {status}: upload redirect aborted")
                err.http_code = status
                err.headers = resp_headers
                raise err
            cur_url = urllib.parse.urljoin(cur_url, loc)
            next_parsed = urllib.parse.urlparse(cur_url)
            next_scheme = next_parsed.scheme.lower()
            next_host = (next_parsed.hostname or "").lower()
            if next_scheme != "https" or next_host not in _ALLOWED_UPLOAD_HOSTS:
                for k in list(req_headers):
                    if k.lower() == "authorization":
                        req_headers.pop(k, None)
                err = RuntimeError(f"disallowed upload redirect target: {next_scheme}://{next_host}")
                err.http_code = status
                err.headers = resp_headers
                raise err
            continue
        if status >= 400:
            err = RuntimeError(f"GitHub HTTP {status}: {body.decode('utf-8', errors='replace')[:240]}")
            err.http_code = status
            err.headers = resp_headers
            raise err
        return status, body, resp_headers
    raise RuntimeError("too many redirects")


def _request_bytes(
    url: str,
    *,
    method: str = "GET",
    token: str = "",
    data: bytes | _ChunkedUploadStream | None = None,
    accept: str = "application/vnd.github+json",
    content_type: str | None = None,
    timeout: float = 30.0,
    extra_headers: dict[str, str] | None = None,
    return_meta: bool = False,
):
    headers = _github_headers(token, accept=accept, content_type=content_type)
    if extra_headers:
        headers.update(extra_headers)
    if isinstance(data, _ChunkedUploadStream):
        status, body, resp_headers = _stream_https_upload(
            url,
            method=method,
            headers=headers,
            stream=data,
            timeout=timeout,
        )
        if return_meta:
            return status, body, resp_headers
        return status, body
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers=headers,
    )
    opener = urllib.request.build_opener(_AssetRedirectHandler())
    try:
        with opener.open(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200))
            body = resp.read()
            resp_headers = dict(getattr(resp, "headers", {}) or {})
            if return_meta:
                return status, body, resp_headers
            return status, body
    except urllib.error.HTTPError as exc:
        resp_headers = dict(getattr(exc, "headers", {}) or {})
        if exc.code == 304 and return_meta:
            return 304, b"", resp_headers
        body = exc.read() if hasattr(exc, "read") else b""
        err = RuntimeError(f"GitHub HTTP {exc.code}: {body.decode('utf-8', errors='replace')[:240]}")
        err.http_code = exc.code
        err.headers = resp_headers
        raise err from exc


_DEFAULT_REQUEST_BYTES = _request_bytes


def _load_sync_cache(cache_path: Path) -> dict:
    if not cache_path.is_file():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_sync_cache(cache_path: Path, data: dict) -> None:
    try:
        _atomic_write_bytes(cache_path, json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"))
    except OSError:
        pass


def _update_rate_limit_backoff(cache: dict, headers: dict | None, *, http_code: int | None = None, now: float | None = None) -> None:
    import time as _time
    cur = _time.time() if now is None else float(now)
    hdrs = {str(k).lower(): str(v) for k, v in (headers or {}).items()}
    remaining_raw = hdrs.get("x-ratelimit-remaining")
    reset_raw = hdrs.get("x-ratelimit-reset")
    retry_after_raw = hdrs.get("retry-after")
    low_remaining = False
    if remaining_raw is not None and remaining_raw.isdigit():
        low_remaining = int(remaining_raw) < 50
    if http_code in (403, 429) or low_remaining:
        streak = min(6, int(cache.get("backoff_streak") or 0) + 1)
        delay = min(3600.0, 60.0 * (2 ** (streak - 1)))
        if retry_after_raw and retry_after_raw.strip().isdigit():
            delay = max(delay, float(retry_after_raw.strip()))
        until = cur + delay
        if reset_raw and reset_raw.strip().isdigit():
            until = max(until, float(reset_raw.strip()) + 5.0)
        cache["backoff_streak"] = streak
        cache["backoff_until"] = until
    elif http_code and 200 <= http_code < 400:
        cache["backoff_streak"] = 0
        cache.pop("backoff_until", None)


def _default_sync_cache_path(training_root: Path | str | None = None) -> Path:
    if training_root is not None:
        return Path(training_root) / "score_rl" / _SYNC_STATE_FILENAME
    return _default_auth_path().with_name(_SYNC_STATE_FILENAME)


def _mask_jpeg_bytes_for_upload(src_path: Path) -> bytes:
    raw = src_path.read_bytes()
    if not raw:
        return raw
    arr = np.frombuffer(raw, np.uint8)
    if arr.size == 0:
        return raw
    from .demo_recording import default_chat_detectors_active, fast_chat_probe_bgr, mask_chat_only_bgr
    if default_chat_detectors_active():
        try:
            half = cv2.imdecode(arr, cv2.IMREAD_REDUCED_COLOR_2)
            if half is not None and not fast_chat_probe_bgr(half):
                return raw
        except Exception:
            pass
    try:
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return raw
    if img is None or img.ndim != 3 or img.shape[2] != 3:
        return raw
    masked_img, changed = mask_chat_only_bgr(img, copy=False, fail_closed=True)
    if not changed:
        return raw
    ok, enc = cv2.imencode(".jpg", masked_img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise RuntimeError(f"failed to encode masked jpeg: {src_path.name}")
    return enc.tobytes()


def _prepare_frames_parallel(frame_paths: list[Path], on_progress=None) -> dict[Path, bytes]:
    total = len(frame_paths)
    if total == 0:
        return {}
    if total == 1:
        data = _mask_jpeg_bytes_for_upload(frame_paths[0])
        if on_progress is not None:
            on_progress(1, 1)
        return {frame_paths[0]: data}
    workers = min(8, max(2, os.cpu_count() or 4), total)
    step = max(1, total // 15)
    prepared: dict[Path, bytes] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for idx, (fp, data) in enumerate(zip(frame_paths, pool.map(_mask_jpeg_bytes_for_upload, frame_paths)), start=1):
            prepared[fp] = data
            if on_progress is not None and (idx == total or idx % step == 0):
                on_progress(idx, total)
    return prepared


def _safe_bundle_filename(raw_name: str, default_name: str, ext: str) -> str:
    name = str(raw_name or default_name).strip()
    if (
        not name
        or name in (".", "..")
        or ".." in name
        or not re.fullmatch(r"[A-Za-z0-9._-]+", name)
        or not name.lower().endswith(ext.lower())
    ):
        raise ValueError(f"unsafe bundle filename: {name}")
    return name


def _read_policy_updates(path: Path) -> int:
    try:
        _validate_policy_npz(path)
        with np.load(path, allow_pickle=False) as data:
            return int(data["updates"]) if "updates" in data.files else 0
    except Exception:
        return -1


def _validate_policy_npz(path: Path) -> None:
    from .vision_score_policy import ScorePolicy
    from .vision_score_scene import ACTION_DIM, STATE_DIM
    with np.load(path, allow_pickle=False) as data:
        required = ("arr_0", "arr_1", "arr_2", "arr_3")
        if any(k not in data.files for k in required):
            raise ValueError("policy npz missing weights")
        if data["arr_0"].shape != (STATE_DIM, 64) or data["arr_2"].shape != (STATE_DIM, 64):
            raise ValueError(f"incompatible policy encoder shape: {data['arr_0'].shape}")
        if data["arr_1"].shape != (65, ACTION_DIM) or data["arr_3"].shape != (65, ACTION_DIM):
            raise ValueError(f"incompatible policy weights shape: {data['arr_1'].shape}")
        for k in required:
            if not np.isfinite(data[k]).all():
                raise ValueError(f"non-finite policy array: {k}")
        has_replay = "states" in data.files
    if has_replay:
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_dir = Path(tmp_str)
            (tmp_dir / "score_policy_v1.npz").write_bytes(path.read_bytes())
            ScorePolicy(tmp_dir, STATE_DIM, ACTION_DIM)


def _validate_reward_npz(path: Path) -> None:
    from .vision_reward_net import VisionRewardNet
    if VisionRewardNet.load(path) is None:
        raise ValueError("invalid reward_net npz")


def _guarded_request(
    url: str,
    *,
    cache_path: Path | None = None,
    method: str = "GET",
    token: str = "",
    data=None,
    accept: str = "application/vnd.github+json",
    content_type: str | None = None,
    timeout: float = 30.0,
    extra_headers: dict[str, str] | None = None,
):
    import time as _time
    now_ts = _time.time()
    cache = _load_sync_cache(cache_path) if cache_path is not None else {}
    backoff_until = float(cache.get("backoff_until") or 0.0)
    if backoff_until > now_ts:
        err = RuntimeError("rate_limit_backoff")
        err.http_code = 429
        err.retry_after_sec = round(backoff_until - now_ts, 1)
        raise err
    try:
        res = _request_bytes(
            url,
            method=method,
            token=token,
            data=data,
            accept=accept,
            content_type=content_type,
            timeout=timeout,
            extra_headers=extra_headers,
            return_meta=True,
        )
    except RuntimeError as exc:
        if cache_path is not None:
            _update_rate_limit_backoff(cache, getattr(exc, "headers", None), http_code=getattr(exc, "http_code", None), now=now_ts)
            _save_sync_cache(cache_path, cache)
        raise
    if len(res) == 3:
        status, body, resp_headers = res
    else:
        status, body = res
        resp_headers = {}
    if cache_path is not None:
        _update_rate_limit_backoff(cache, resp_headers, http_code=status, now=now_ts)
        _save_sync_cache(cache_path, cache)
    return status, body, resp_headers


def _request_json(
    url: str,
    *,
    method: str = "GET",
    token: str = "",
    payload: dict | None = None,
    timeout: float = 20.0,
    cache_path: Path | None = None,
) -> dict:
    raw = json.dumps(payload).encode("utf-8") if payload is not None else None
    ctype = "application/json; charset=utf-8" if payload is not None else None
    _, body, _ = _guarded_request(url, cache_path=cache_path, method=method, token=token, data=raw, content_type=ctype, timeout=timeout)
    return json.loads(body.decode("utf-8"))


def verify_sync_token(token: str, *, repo: str = SYNC_REPO) -> dict:
    clean = str(token or "").strip()
    if not clean:
        raise ValueError("empty token")
    info = _request_json(f"{_GITHUB_API}/repos/{repo}", token=clean, timeout=10.0)
    if not isinstance(info, dict) or not info.get("full_name"):
        raise RuntimeError("invalid repository response")
    return info


def _get_or_create_release(repo: str, tag: str, token: str, *, cache_path: Path | None = None) -> dict:
    url = f"{_GITHUB_API}/repos/{repo}/releases/tags/{urllib.parse.quote(tag, safe='')}"
    try:
        return _request_json(url, token=token, timeout=15.0, cache_path=cache_path)
    except RuntimeError as exc:
        if "HTTP 404" not in str(exc):
            raise
    return _request_json(
        f"{_GITHUB_API}/repos/{repo}/releases",
        method="POST",
        token=token,
        payload={"tag_name": tag, "name": tag, "draft": False, "prerelease": False},
        timeout=15.0,
        cache_path=cache_path,
    )


def _upload_release_asset(
    release: dict,
    asset_path: Path,
    asset_name: str,
    token: str,
    repo: str,
    *,
    cache_path: Path | None = None,
    on_chunk=None,
) -> dict:
    for existing in release.get("assets") or ():
        if existing.get("name") == asset_name and existing.get("id"):
            try:
                _guarded_request(
                    f"{_GITHUB_API}/repos/{repo}/releases/assets/{existing['id']}",
                    cache_path=cache_path,
                    method="DELETE",
                    token=token,
                    timeout=15.0,
                )
            except Exception:
                pass
    upload_tmpl = str(release.get("upload_url") or "")
    upload_base = upload_tmpl.split("{", 1)[0]
    if not upload_base:
        raise RuntimeError("missing upload_url on release")
    upload_url = f"{upload_base}?name={urllib.parse.quote(asset_name)}"
    ctype = "application/json" if asset_name.endswith(".json") else "application/zip"
    file_size = asset_path.stat().st_size
    if _request_bytes is _DEFAULT_REQUEST_BYTES:
        stream = _ChunkedUploadStream(asset_path, file_size, on_chunk=on_chunk, chunk_size=65536)
        _, raw, _ = _guarded_request(
            upload_url,
            cache_path=cache_path,
            method="POST",
            token=token,
            data=stream,
            content_type=ctype,
            timeout=120.0,
            extra_headers={"Content-Length": str(file_size)},
        )
    elif file_size <= 32 * 1024 * 1024:
        payload = asset_path.read_bytes()
        _, raw, _ = _guarded_request(
            upload_url,
            cache_path=cache_path,
            method="POST",
            token=token,
            data=payload,
            content_type=ctype,
            timeout=120.0,
            extra_headers={"Content-Length": str(file_size)},
        )
        if on_chunk is not None:
            pos = 0
            while pos < file_size:
                pos = min(file_size, pos + 65536)
                try:
                    on_chunk(pos, file_size)
                except Exception:
                    pass
    else:
        with asset_path.open("rb") as fh:
            _, raw, _ = _guarded_request(
                upload_url,
                cache_path=cache_path,
                method="POST",
                token=token,
                data=fh,
                content_type=ctype,
                timeout=120.0,
                extra_headers={"Content-Length": str(file_size)},
            )
    return json.loads(raw.decode("utf-8"))


def _download_release_asset(
    asset: dict,
    token: str,
    timeout: float = 60.0,
    *,
    cache_path: Path | None = None,
) -> bytes:
    api_url = str(asset.get("url") or asset.get("browser_download_url") or "")
    if not api_url:
        raise RuntimeError("missing asset url")
    _, raw, _ = _guarded_request(
        api_url,
        cache_path=cache_path,
        method="GET",
        token=token,
        accept="application/octet-stream",
        timeout=timeout,
    )
    return raw


def _sanitize_node_name() -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "-", platform.node() or "pc").strip("-")
    return (cleaned[:24] or "pc")


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _write_recording_part_zip(
    zip_path: Path,
    part_meta: dict,
    part_frames: list[Path],
    manifest: Path,
    events: Path,
    include_logs: bool,
    prepared: dict[Path, bytes] | None = None,
) -> int:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("meta.json", json.dumps(part_meta, ensure_ascii=False, indent=2), compress_type=zipfile.ZIP_DEFLATED)
        if include_logs:
            zf.write(manifest, arcname="manifest.jsonl", compress_type=zipfile.ZIP_DEFLATED)
            if events.is_file():
                zf.write(events, arcname="events.jsonl", compress_type=zipfile.ZIP_DEFLATED)
        for fp in part_frames:
            data = prepared[fp] if (prepared is not None and fp in prepared) else _mask_jpeg_bytes_for_upload(fp)
            zf.writestr(f"frames/{fp.name}", data, compress_type=zipfile.ZIP_STORED)
    return zip_path.stat().st_size


def _write_recording_batch_zip(
    zip_path: Path,
    batch_meta: dict,
    session_items: list[tuple[Path, Path, Path | None, list[Path]]],
    prepared: dict[Path, bytes],
) -> int:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("meta.json", json.dumps(batch_meta, ensure_ascii=False, indent=2), compress_type=zipfile.ZIP_DEFLATED)
        for folder, manifest, events, frames in session_items:
            sid = folder.name
            zf.write(manifest, arcname=f"sessions/{sid}/manifest.jsonl", compress_type=zipfile.ZIP_DEFLATED)
            if events is not None and events.is_file():
                zf.write(events, arcname=f"sessions/{sid}/events.jsonl", compress_type=zipfile.ZIP_DEFLATED)
            for fp in frames:
                data = prepared[fp] if fp in prepared else _mask_jpeg_bytes_for_upload(fp)
                zf.writestr(f"sessions/{sid}/frames/{fp.name}", data, compress_type=zipfile.ZIP_STORED)
    return zip_path.stat().st_size


def upload_recording_session(
    session_dir: Path | str,
    *,
    token: str | None = None,
    auth_path: Path | str | None = None,
    repo: str = SYNC_REPO,
    max_zip_bytes: int = MAX_ZIP_BYTES,
    allow_active: bool = False,
    cache_path: Path | str | None = None,
    progress_cb=None,
    session_index: int = 1,
    session_total: int = 1,
    prior_sent_bytes: int = 0,
    total_batch_bytes: int | None = None,
    _emit_done: bool = True,
) -> dict:
    folder = Path(session_dir)
    if not allow_active and (folder / ".recording_active").is_file():
        return {"uploaded": False, "reason": "session_active"}
    marker = folder / ".uploaded_github.json"
    if marker.is_file():
        return {"uploaded": False, "reason": "already_uploaded"}
    manifest = folder / "manifest.jsonl"
    frames_dir = folder / "frames"
    if not manifest.is_file() or not frames_dir.is_dir():
        return {"uploaded": False, "reason": "missing_session_files"}
    frame_files = sorted(p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() == ".jpg")
    if not frame_files:
        return {"uploaded": False, "reason": "no_frames"}
    resolved_token, source = (token, "explicit") if token else resolve_sync_token(auth_path)
    if not resolved_token:
        return {"uploaded": False, "reason": "no_token"}

    resolved_cache = Path(cache_path) if cache_path is not None else _default_sync_cache_path(folder.parent.parent if folder.parent.name == "sessions" else None)
    events = folder / "events.jsonl"
    created_utc = _utc_stamp()
    machine = _sanitize_node_name()
    sid = folder.name
    meta = {
        "schema": 1,
        "kind": "manual_recording",
        "session_id": sid,
        "created_utc": created_utc,
        "machine": platform.node() or machine,
        "frame_count": len(frame_files),
    }

    limit_bytes = max(32768, int(max_zip_bytes))
    budget = max(16384, limit_bytes - 4096)
    overhead = manifest.stat().st_size + (events.stat().st_size if events.is_file() else 0) + 1024
    chunks: list[list[Path]] = []
    cur: list[Path] = []
    cur_bytes = overhead
    for fp in frame_files:
        sz = fp.stat().st_size + 128
        if cur and (cur_bytes + sz) > budget:
            chunks.append(cur)
            cur = [fp]
            cur_bytes = sz + 1024
        else:
            cur.append(fp)
            cur_bytes += sz
    if cur:
        chunks.append(cur)

    uploaded_assets: list[str] = []
    base_name = f"rec_{created_utc}_{machine}_{sid[:12]}"
    est_session_bytes = sum(fp.stat().st_size for fp in frame_files) + overhead
    pack_total = max(int(total_batch_bytes or 0), prior_sent_bytes + est_session_bytes)
    total_frame_count = len(frame_files)
    prepared_so_far = 0

    def _pack_progress(done_n: int, tot_n: int, *, base_done: int = 0) -> None:
        frac = (base_done + done_n) / max(1, total_frame_count)
        if session_total <= 1:
            pct = 15.0 * frac
        else:
            s_lo = 100.0 * (session_index - 1) / session_total
            s_hi = 100.0 * session_index / session_total
            pct = s_lo + (s_hi - s_lo) * (0.15 * frac)
        _emit_progress(
            progress_cb,
            {
                "phase": "packaging",
                "session_index": session_index,
                "session_total": session_total,
                "part_index": 1,
                "part_total": max(1, len(chunks)),
                "sent_bytes": prior_sent_bytes,
                "total_bytes": pack_total,
                "percent": round(min(100.0, pct), 1),
            },
        )

    _pack_progress(0, total_frame_count)
    release = None
    tried_tokens = {resolved_token}
    for attempt in range(3):
        try:
            release = _get_or_create_release(repo, TAG_RECORDINGS, resolved_token, cache_path=resolved_cache)
            break
        except RuntimeError as exc:
            if attempt < 2 and getattr(exc, "http_code", None) == 401:
                new_tok, new_src = _refresh_token_after_401(resolved_token, source, auth_path, tried_tokens)
                if new_tok:
                    resolved_token, source = new_tok, new_src
                    tried_tokens.add(resolved_token)
                    continue
            raise
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        built_parts: list[Path] = []
        idx = 0
        pending_chunks = list(chunks)
        chunk_cache: dict[Path, bytes] = {}
        while pending_chunks:
            part_frames = pending_chunks.pop(0)
            missing = [fp for fp in part_frames if fp not in chunk_cache]
            if missing:
                base_done = prepared_so_far
                new_prep = _prepare_frames_parallel(
                    missing,
                    on_progress=lambda dn, tn, bd=base_done: _pack_progress(dn, tn, base_done=bd),
                )
                chunk_cache.update(new_prep)
                prepared_so_far += len(missing)
            include_logs = (idx == 0)
            probe_path = tmp_dir / f"probe_{idx:03d}.zip"
            part_meta = dict(meta, part=idx + 1, total_parts=idx + 1 + len(pending_chunks))
            actual_sz = _write_recording_part_zip(
                probe_path,
                part_meta,
                part_frames,
                manifest,
                events,
                include_logs,
                prepared=chunk_cache,
            )
            if actual_sz > limit_bytes:
                probe_path.unlink(missing_ok=True)
                if len(part_frames) > 1:
                    mid = len(part_frames) // 2
                    pending_chunks.insert(0, part_frames[mid:])
                    pending_chunks.insert(0, part_frames[:mid])
                    continue
                if include_logs:
                    logs_only = tmp_dir / f"probe_{idx:03d}_logs.zip"
                    if _write_recording_part_zip(logs_only, part_meta, [], manifest, events, True) <= limit_bytes:
                        built_parts.append(logs_only)
                        idx += 1
                        pending_chunks.insert(0, part_frames)
                        continue
                raise ValueError(f"recording part exceeds max_zip_bytes ({actual_sz} > {limit_bytes})")
            for fp in part_frames:
                chunk_cache.pop(fp, None)
            built_parts.append(probe_path)
            idx += 1
        chunk_cache.clear()

        total_parts = len(built_parts)
        session_zip_bytes = sum(p.stat().st_size for p in built_parts)
        display_total = max(int(total_batch_bytes or 0), prior_sent_bytes + session_zip_bytes)
        _emit_progress(
            progress_cb,
            {
                "phase": "packaging",
                "session_index": session_index,
                "session_total": session_total,
                "part_index": total_parts,
                "part_total": total_parts,
                "sent_bytes": prior_sent_bytes,
                "total_bytes": display_total,
                "percent": 15.0 if session_total <= 1 else round(100.0 * (session_index - 1 + 0.15) / session_total, 1),
            },
        )
        uploaded_parts_bytes = 0
        for p_idx, src_zip in enumerate(built_parts, start=1):
            suffix = "" if total_parts == 1 else f"_part{p_idx:02d}of{total_parts:02d}"
            zip_name = f"{base_name}{suffix}.zip"
            part_size = src_zip.stat().st_size

            def _part_chunk(sent_in_part: int, part_total_bytes: int, base_off: int = uploaded_parts_bytes, pi: int = p_idx):
                cur_sess_sent = base_off + min(sent_in_part, part_total_bytes)
                frac = min(1.0, cur_sess_sent / max(1, session_zip_bytes))
                if session_total <= 1:
                    pct = 15.0 + 85.0 * frac
                else:
                    s_lo = 100.0 * (session_index - 1) / session_total
                    s_hi = 100.0 * session_index / session_total
                    pct = s_lo + (s_hi - s_lo) * (0.15 + 0.85 * frac)
                _emit_progress(
                    progress_cb,
                    {
                        "phase": "uploading",
                        "session_index": session_index,
                        "session_total": session_total,
                        "part_index": pi,
                        "part_total": total_parts,
                        "sent_bytes": prior_sent_bytes + cur_sess_sent,
                        "total_bytes": display_total,
                        "percent": round(min(100.0, pct), 1),
                    },
                )

            _upload_release_asset(
                release,
                src_zip,
                zip_name,
                resolved_token,
                repo,
                cache_path=resolved_cache,
                on_chunk=_part_chunk,
            )
            uploaded_parts_bytes += part_size
            uploaded_assets.append(zip_name)

    marker_payload = {
        "schema": 1,
        "uploaded_utc": _utc_stamp(),
        "repo": repo,
        "tag": TAG_RECORDINGS,
        "assets": uploaded_assets,
        "frame_count": len(frame_files),
        "token_source": source,
    }
    _atomic_write_bytes(marker, json.dumps(marker_payload, ensure_ascii=False, indent=2).encode("utf-8"))
    if _emit_done:
        _emit_progress(
            progress_cb,
            {
                "phase": "done",
                "session_index": session_index,
                "session_total": session_total,
                "part_index": total_parts,
                "part_total": total_parts,
                "sent_bytes": prior_sent_bytes + session_zip_bytes,
                "total_bytes": prior_sent_bytes + session_zip_bytes,
                "percent": 100.0,
            },
        )
    return {
        "uploaded": True,
        "assets": uploaded_assets,
        "frame_count": len(frame_files),
        "zip_bytes": session_zip_bytes,
    }


def _upload_recording_batch(
    batch_items: list[tuple[Path, Path, Path | None, list[Path]]],
    *,
    token: str | None = None,
    auth_path: Path | str | None = None,
    repo: str = SYNC_REPO,
    cache_path: Path | None = None,
    progress_cb=None,
    done_sessions: int = 0,
    total_sessions: int = 1,
    prior_sent_bytes: int = 0,
    total_batch_bytes: int = 0,
    batch_max_bytes: int = BATCH_ZIP_MAX_BYTES,
) -> dict:
    active_items = []
    for folder, manifest, events, frames in batch_items:
        if (
            folder.is_symlink()
            or (folder / ".recording_active").is_file()
            or (folder / ".uploaded_github.json").is_file()
            or manifest.is_symlink()
            or not manifest.is_file()
            or not frames
        ):
            continue
        safe_frames = [fp for fp in frames if not fp.is_symlink() and fp.is_file()]
        if safe_frames:
            active_items.append((folder, manifest, events if (events is not None and not events.is_symlink()) else None, safe_frames))
    pre_skipped = len(batch_items) - len(active_items)
    if not active_items:
        return {"uploaded": 0, "skipped": pre_skipped, "errors": 0, "assets": [], "zip_bytes": 0}
    if len(active_items) == 1:
        folder = active_items[0][0]
        res = upload_recording_session(
            folder,
            token=token,
            auth_path=auth_path,
            repo=repo,
            max_zip_bytes=max(32768, int(batch_max_bytes)),
            cache_path=cache_path,
            progress_cb=progress_cb,
            session_index=min(total_sessions, done_sessions + 1),
            session_total=total_sessions,
            prior_sent_bytes=prior_sent_bytes,
            total_batch_bytes=total_batch_bytes,
            _emit_done=False,
        )
        return {
            "uploaded": 1 if res.get("uploaded") else 0,
            "skipped": pre_skipped + (0 if res.get("uploaded") else 1),
            "errors": 0,
            "assets": list(res.get("assets") or ()),
            "zip_bytes": int(res.get("zip_bytes") or 0),
        }

    resolved_token, source = (token, "explicit") if token else resolve_sync_token(auth_path)
    if not resolved_token:
        raise RuntimeError("no_token")
    resolved_cache = cache_path
    all_frames = [fp for _, _, _, frames in active_items for fp in frames]
    s_lo = 100.0 * done_sessions / max(1, total_sessions)
    s_hi = 100.0 * (done_sessions + len(active_items)) / max(1, total_sessions)
    est_group_bytes = sum(
        fp.stat().st_size for fp in all_frames
    ) + sum(
        m.stat().st_size + (e.stat().st_size if e is not None and e.is_file() else 0)
        for _, m, e, _ in active_items
    )
    pack_total = max(int(total_batch_bytes or 0), prior_sent_bytes + est_group_bytes)

    def _pack_progress(done_n: int, tot_n: int) -> None:
        frac = done_n / max(1, tot_n)
        pct = s_lo + (s_hi - s_lo) * (0.15 * frac)
        _emit_progress(
            progress_cb,
            {
                "phase": "packaging",
                "session_index": min(total_sessions, done_sessions + len(active_items)),
                "session_total": total_sessions,
                "part_index": 1,
                "part_total": 1,
                "sent_bytes": prior_sent_bytes,
                "total_bytes": pack_total,
                "percent": round(min(100.0, pct), 1),
            },
        )

    _pack_progress(0, len(all_frames))
    release = None
    tried_tokens = {resolved_token}
    for attempt in range(3):
        try:
            release = _get_or_create_release(repo, TAG_RECORDINGS, resolved_token, cache_path=resolved_cache)
            break
        except RuntimeError as exc:
            if attempt < 2 and getattr(exc, "http_code", None) == 401:
                new_tok, new_src = _refresh_token_after_401(resolved_token, source, auth_path, tried_tokens)
                if new_tok:
                    resolved_token, source = new_tok, new_src
                    tried_tokens.add(resolved_token)
                    continue
            raise

    prepared_frames = _prepare_frames_parallel(all_frames, on_progress=_pack_progress)
    created_utc = _utc_stamp()
    machine = _sanitize_node_name()
    uploaded_assets: list[str] = []
    uploaded_count = 0
    total_zip_bytes = 0
    pending_batches = [active_items]
    oversized_singles: list[Path] = []
    limit_bytes = max(32768, int(batch_max_bytes))

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        built_zips: list[tuple[str, Path, list[tuple[Path, Path, Path | None, list[Path]]]]] = []
        b_idx = 0
        while pending_batches:
            chunk_items = pending_batches.pop(0)
            sids = [f.name for f, _, _, _ in chunk_items]
            frame_cnt = sum(len(frames) for _, _, _, frames in chunk_items)
            batch_hash = hashlib.sha256("|".join(sids).encode("utf-8")).hexdigest()[:8]
            zip_name = f"rec_{created_utc}_{machine}_batch_{batch_hash}.zip"
            zip_path = tmp_dir / f"batch_{b_idx:03d}.zip"
            batch_meta = {
                "schema": 2,
                "kind": "manual_recording_batch",
                "session_ids": sids,
                "created_utc": created_utc,
                "machine": platform.node() or machine,
                "frame_count": frame_cnt,
            }
            actual_sz = _write_recording_batch_zip(zip_path, batch_meta, chunk_items, prepared_frames)
            if actual_sz > limit_bytes:
                zip_path.unlink(missing_ok=True)
                if len(chunk_items) >= 2:
                    mid = len(chunk_items) // 2
                    pending_batches.insert(0, chunk_items[mid:])
                    pending_batches.insert(0, chunk_items[:mid])
                    continue
                oversized_singles.append(chunk_items[0][0])
                continue
            built_zips.append((zip_name, zip_path, chunk_items))
            b_idx += 1
        prepared_frames.clear()

        group_zip_total = sum(p.stat().st_size for _, p, _ in built_zips)
        display_total = max(int(total_batch_bytes or 0), prior_sent_bytes + group_zip_total)
        _emit_progress(
            progress_cb,
            {
                "phase": "packaging",
                "session_index": min(total_sessions, done_sessions + len(active_items)),
                "session_total": total_sessions,
                "part_index": 1,
                "part_total": max(1, len(built_zips)),
                "sent_bytes": prior_sent_bytes,
                "total_bytes": display_total,
                "percent": round(min(100.0, s_lo + (s_hi - s_lo) * 0.15), 1),
            },
        )
        sent_so_far = 0
        last_err = None
        for z_idx, (zip_name, zip_path, chunk_items) in enumerate(built_zips, start=1):
            z_size = zip_path.stat().st_size

            def _chunk_cb(sent_in_zip: int, zip_tot: int, base_off: int = sent_so_far, zi: int = z_idx):
                cur_sent = base_off + min(sent_in_zip, zip_tot)
                frac = min(1.0, cur_sent / max(1, group_zip_total))
                pct = s_lo + (s_hi - s_lo) * (0.15 + 0.85 * frac)
                _emit_progress(
                    progress_cb,
                    {
                        "phase": "uploading",
                        "session_index": min(total_sessions, done_sessions + len(active_items)),
                        "session_total": total_sessions,
                        "part_index": zi,
                        "part_total": len(built_zips),
                        "sent_bytes": prior_sent_bytes + cur_sent,
                        "total_bytes": display_total,
                        "percent": round(min(100.0, pct), 1),
                    },
                )

            try:
                _upload_release_asset(
                    release,
                    zip_path,
                    zip_name,
                    resolved_token,
                    repo,
                    cache_path=resolved_cache,
                    on_chunk=_chunk_cb,
                )
            except Exception as exc:
                last_err = exc
                break
            sent_so_far += z_size
            total_zip_bytes += z_size
            uploaded_assets.append(zip_name)
            batch_sids = [f.name for f, _, _, _ in chunk_items]
            for folder, _, _, frames in chunk_items:
                marker_payload = {
                    "schema": 1,
                    "uploaded_utc": _utc_stamp(),
                    "repo": repo,
                    "tag": TAG_RECORDINGS,
                    "assets": [zip_name],
                    "frame_count": len(frames),
                    "token_source": source,
                    "batch_session_ids": batch_sids,
                }
                _atomic_write_bytes(
                    folder / ".uploaded_github.json",
                    json.dumps(marker_payload, ensure_ascii=False, indent=2).encode("utf-8"),
                )
                uploaded_count += 1

    if last_err is None:
        for single_folder in oversized_singles:
            try:
                s_res = upload_recording_session(
                    single_folder,
                    token=token,
                    auth_path=auth_path,
                    repo=repo,
                    max_zip_bytes=limit_bytes,
                    cache_path=resolved_cache,
                    progress_cb=progress_cb,
                    session_index=min(total_sessions, done_sessions + uploaded_count + 1),
                    session_total=total_sessions,
                    prior_sent_bytes=prior_sent_bytes + total_zip_bytes,
                    total_batch_bytes=max(display_total, prior_sent_bytes + total_zip_bytes),
                    _emit_done=False,
                )
                if s_res.get("uploaded"):
                    uploaded_count += 1
                    total_zip_bytes += int(s_res.get("zip_bytes") or 0)
                    uploaded_assets.extend(s_res.get("assets") or ())
                else:
                    pre_skipped += 1
            except Exception as exc:
                last_err = exc
                break

    batch_errors = max(0, len(active_items) - uploaded_count) if last_err is not None else 0
    return {
        "uploaded": uploaded_count,
        "skipped": pre_skipped,
        "errors": batch_errors,
        "assets": uploaded_assets,
        "zip_bytes": total_zip_bytes,
        "error": last_err,
    }


def upload_pending_recordings(
    training_root: Path | str,
    *,
    token: str | None = None,
    auth_path: Path | str | None = None,
    repo: str = SYNC_REPO,
    active_sessions=None,
    progress_cb=None,
    batch_max_bytes: int = BATCH_ZIP_MAX_BYTES,
    batch_max_sessions: int = BATCH_MAX_SESSIONS,
) -> dict:
    with _UPLOAD_STATE_LOCK:
        if _UPLOAD_STATE["running"]:
            _UPLOAD_STATE["rescan"] = True
            if not active_sessions:
                _UPLOAD_STATE["clear_active"] = True
            return {"uploaded": 0, "skipped": 0, "errors": 0, "reason": "upload_in_progress", "rescan_queued": True}
        _UPLOAD_STATE["running"] = True
        _UPLOAD_STATE["rescan"] = False
        _UPLOAD_STATE["clear_active"] = False
    try:
        root = Path(training_root)
        sessions_dir = root / "sessions"
        if not sessions_dir.is_dir():
            _emit_progress(progress_cb, {"phase": "idle", "sent_bytes": 0, "total_bytes": 0, "percent": 0.0})
            return {"uploaded": 0, "skipped": 0, "errors": 0}
        active_set = set(active_sessions or ())
        cache_path = _default_sync_cache_path(root)
        max_bytes_limit = max(32768, int(batch_max_bytes))
        max_sess_limit = max(1, int(batch_max_sessions))
        uploaded = 0
        skipped = 0
        errors = 0
        assets: list[str] = []
        total_sent = 0
        max_pct = [0.0]
        rate_limited = False
        no_token = False
        scan_error = False
        last_total_sessions = 0
        last_est_total = 0
        last_s_idx = 1

        def _monotonic_cb(payload: dict) -> None:
            out = dict(payload)
            if out.get("phase") in ("packaging", "uploading"):
                pct = min(100.0, max(max_pct[0], float(out.get("percent") or 0.0)))
                max_pct[0] = pct
                out["percent"] = round(pct, 1)
            elif out.get("phase") == "done":
                max_pct[0] = 100.0
                out["percent"] = 100.0
            _emit_progress(progress_cb, out)

        for _rescan_pass in range(8):
            pending_entries = []
            pass_skipped = 0
            try:
                session_dirs = sorted(sessions_dir.iterdir())
            except OSError:
                scan_error = True
                break
            for folder in session_dirs:
                try:
                    if not folder.is_dir() or folder.is_symlink():
                        continue
                    if folder.name in active_set or (folder / ".recording_active").is_file() or (folder / ".uploaded_github.json").is_file():
                        pass_skipped += 1
                        continue
                    manifest = folder / "manifest.jsonl"
                    fdir = folder / "frames"
                    if manifest.is_symlink() or not manifest.is_file() or fdir.is_symlink() or not fdir.is_dir():
                        pass_skipped += 1
                        continue
                    frame_files = sorted(
                        p for p in fdir.iterdir()
                        if not p.is_symlink() and p.is_file() and p.suffix.lower() == ".jpg"
                    )
                    if not frame_files:
                        pass_skipped += 1
                        continue
                    events = folder / "events.jsonl"
                    ev_path = events if (events.is_file() and not events.is_symlink()) else None
                    est_sz = manifest.stat().st_size + (ev_path.stat().st_size if ev_path is not None else 0) + sum(p.stat().st_size for p in frame_files)
                    sort_mtime = float(manifest.stat().st_mtime)
                    pending_entries.append((sort_mtime, folder, manifest, ev_path, frame_files, est_sz))
                except OSError:
                    pass_skipped += 1
                    continue
            if _rescan_pass == 0:
                skipped = pass_skipped
            if not pending_entries:
                with _UPLOAD_STATE_LOCK:
                    if _UPLOAD_STATE["rescan"] and _rescan_pass < 7:
                        _UPLOAD_STATE["rescan"] = False
                        if _UPLOAD_STATE["clear_active"]:
                            active_set = set()
                            _UPLOAD_STATE["clear_active"] = False
                        continue
                    _UPLOAD_STATE["running"] = False
                    _UPLOAD_STATE["rescan"] = False
                    _UPLOAD_STATE["clear_active"] = False
                break
            pending_entries.sort(key=lambda item: (-item[0], item[1].name))
            resolved_token, _ = (token, "explicit") if token else resolve_sync_token(auth_path)
            if not resolved_token:
                no_token = True
                break
            est_total = sum(item[5] for item in pending_entries)
            total_sessions = len(pending_entries)
            pass_base_sent = total_sent
            pass_est_total = pass_base_sent + est_total
            last_total_sessions = total_sessions
            last_est_total = max(last_est_total, pass_est_total)
            groups: list[list[tuple[Path, Path, Path | None, list[Path]]]] = []
            cur_group: list[tuple[Path, Path, Path | None, list[Path]]] = []
            cur_bytes = 0
            for _, folder, manifest, ev_path, frame_files, est_sz in pending_entries:
                if est_sz > max_bytes_limit:
                    if cur_group:
                        groups.append(cur_group)
                        cur_group = []
                        cur_bytes = 0
                    groups.append([(folder, manifest, ev_path, frame_files)])
                    continue
                if cur_group and (len(cur_group) >= max_sess_limit or (cur_bytes + est_sz) > max_bytes_limit):
                    groups.append(cur_group)
                    cur_group = []
                    cur_bytes = 0
                cur_group.append((folder, manifest, ev_path, frame_files))
                cur_bytes += est_sz
            if cur_group:
                groups.append(cur_group)

            init_pct = round(min(2.0, 100.0 * 0.05 / max(1, total_sessions)), 1)
            _monotonic_cb(
                {
                    "phase": "packaging",
                    "session_index": 1,
                    "session_total": total_sessions,
                    "part_index": 1,
                    "part_total": 1,
                    "sent_bytes": pass_base_sent,
                    "total_bytes": pass_est_total,
                    "percent": init_pct,
                },
            )
            done_sessions = 0
            for group in groups:
                last_s_idx = min(total_sessions, done_sessions + 1)
                try:
                    if len(group) == 1:
                        folder = group[0][0]
                        res = upload_recording_session(
                            folder,
                            token=token,
                            auth_path=auth_path,
                            repo=repo,
                            cache_path=cache_path,
                            progress_cb=_monotonic_cb,
                            session_index=min(total_sessions, done_sessions + 1),
                            session_total=total_sessions,
                            prior_sent_bytes=total_sent,
                            total_batch_bytes=pass_est_total,
                            _emit_done=False,
                        )
                        done_sessions += 1
                        if res.get("uploaded"):
                            uploaded += 1
                            total_sent += int(res.get("zip_bytes") or 0)
                            assets.extend(res.get("assets") or ())
                        else:
                            skipped += 1
                    else:
                        res = _upload_recording_batch(
                            group,
                            token=token,
                            auth_path=auth_path,
                            repo=repo,
                            cache_path=cache_path,
                            progress_cb=_monotonic_cb,
                            done_sessions=done_sessions,
                            total_sessions=total_sessions,
                            prior_sent_bytes=total_sent,
                            total_batch_bytes=pass_est_total,
                            batch_max_bytes=max_bytes_limit,
                        )
                        done_sessions += len(group)
                        uploaded += int(res.get("uploaded") or 0)
                        skipped += int(res.get("skipped") or 0)
                        errors += int(res.get("errors") or 0)
                        total_sent += int(res.get("zip_bytes") or 0)
                        assets.extend(res.get("assets") or ())
                        b_err = res.get("error")
                        if b_err is not None and (
                            getattr(b_err, "http_code", None) in (403, 429) or "rate_limit_backoff" in str(b_err)
                        ):
                            rate_limited = True
                            break
                except RuntimeError as exc:
                    done_sessions += len(group)
                    errors += len(group)
                    if getattr(exc, "http_code", None) in (403, 429) or "rate_limit_backoff" in str(exc):
                        rate_limited = True
                        break
                    continue
                except Exception:
                    done_sessions += len(group)
                    errors += len(group)
                    continue
            with _UPLOAD_STATE_LOCK:
                if rate_limited or not _UPLOAD_STATE["rescan"] or _rescan_pass == 7:
                    _UPLOAD_STATE["running"] = False
                    _UPLOAD_STATE["rescan"] = False
                    _UPLOAD_STATE["clear_active"] = False
                    break
                _UPLOAD_STATE["rescan"] = False
                if _UPLOAD_STATE["clear_active"]:
                    active_set = set()
                    _UPLOAD_STATE["clear_active"] = False

        if scan_error:
            _emit_progress(progress_cb, {"phase": "error", "sent_bytes": total_sent, "total_bytes": max(last_est_total, total_sent), "percent": round(max_pct[0], 1), "reason": "scan_error"})
            return {"uploaded": uploaded, "skipped": skipped, "errors": max(1, errors), "assets": assets, "sent_bytes": total_sent, "reason": "scan_error"}
        if no_token:
            _emit_progress(progress_cb, {"phase": "error", "sent_bytes": total_sent, "total_bytes": max(last_est_total, total_sent), "percent": round(max_pct[0], 1), "reason": "no_token"})
            return {"uploaded": uploaded, "skipped": skipped, "errors": errors, "assets": assets, "sent_bytes": total_sent, "reason": "no_token"}
        if uploaded > 0 and errors == 0 and not rate_limited:
            _emit_progress(
                progress_cb,
                {
                    "phase": "done",
                    "session_index": last_total_sessions or 1,
                    "session_total": last_total_sessions or 1,
                    "part_index": 1,
                    "part_total": 1,
                    "sent_bytes": total_sent,
                    "total_bytes": total_sent,
                    "percent": 100.0,
                },
            )
        elif rate_limited:
            _emit_progress(
                progress_cb,
                {
                    "phase": "backoff",
                    "session_index": last_s_idx,
                    "session_total": last_total_sessions or 1,
                    "sent_bytes": total_sent,
                    "total_bytes": max(last_est_total, total_sent),
                    "percent": round(min(100.0, max(max_pct[0], 100.0 * total_sent / max(1, last_est_total))), 1) if last_est_total else 0.0,
                    "reason": "rate_limit_backoff",
                },
            )
        elif errors > 0:
            _emit_progress(
                progress_cb,
                {
                    "phase": "error",
                    "session_index": last_s_idx,
                    "session_total": last_total_sessions or 1,
                    "sent_bytes": total_sent,
                    "total_bytes": max(last_est_total, total_sent),
                    "percent": round(min(100.0, max(max_pct[0], 100.0 * total_sent / max(1, last_est_total))), 1) if last_est_total else 0.0,
                },
            )
        else:
            _emit_progress(progress_cb, {"phase": "idle", "sent_bytes": 0, "total_bytes": 0, "percent": 0.0})
        return {"uploaded": uploaded, "skipped": skipped, "errors": errors, "assets": assets, "sent_bytes": total_sent}
    finally:
        with _UPLOAD_STATE_LOCK:
            _UPLOAD_STATE["running"] = False
            _UPLOAD_STATE["rescan"] = False
            _UPLOAD_STATE["clear_active"] = False


def sync_latest_models(
    training_root: Path | str,
    *,
    token: str | None = None,
    auth_path: Path | str | None = None,
    repo: str = SYNC_REPO,
    force: bool = True,
    min_interval_sec: float = DEFAULT_MODEL_SYNC_INTERVAL_SEC,
    preserve_policy: bool = False,
) -> dict:
    if not _MODEL_SYNC_LOCK.acquire(blocking=bool(force)):
        return {"updated": False, "reason": "sync_in_progress"}
    try:
        return _sync_latest_models_locked(
            training_root,
            token=token,
            auth_path=auth_path,
            repo=repo,
            force=force,
            min_interval_sec=min_interval_sec,
            preserve_policy=preserve_policy,
        )
    finally:
        _MODEL_SYNC_LOCK.release()


def _sync_latest_models_locked(
    training_root: Path | str,
    *,
    token: str | None = None,
    auth_path: Path | str | None = None,
    repo: str = SYNC_REPO,
    force: bool = True,
    min_interval_sec: float = DEFAULT_MODEL_SYNC_INTERVAL_SEC,
    preserve_policy: bool = False,
) -> dict:
    import time as _time
    resolved_token, tok_source = (token, "explicit") if token else resolve_sync_token(auth_path)
    if not resolved_token:
        return {"updated": False, "reason": "no_token"}
    root = Path(training_root)
    score_dir = root / "score_rl"
    reward_dir = root / "reward_ai"
    cache_path = _default_sync_cache_path(root)
    cache = _load_sync_cache(cache_path)
    now_ts = _time.time()
    backoff_until = float(cache.get("backoff_until") or 0.0)
    if backoff_until > now_ts:
        return {"updated": False, "reason": "rate_limit_backoff", "retry_after_sec": round(backoff_until - now_ts, 1)}
    last_check = float(cache.get("models_checked_at") or 0.0)
    if not force and (now_ts - last_check) < float(min_interval_sec):
        return {"updated": False, "reason": "cooldown_skipped"}

    state_path = score_dir / "model_sync_state.json"
    local_ok = (score_dir / "score_policy_v1.npz").is_file() and (reward_dir / "reward_net_v1.npz").is_file()
    if state_path.is_file():
        try:
            st_data = json.loads(state_path.read_text(encoding="utf-8"))
            inst = st_data.get("installed") or []
            if inst:
                local_ok = all((root / rel).is_file() for rel in inst)
        except Exception:
            local_ok = False
    etag = str(cache.get("models_etag") or "").strip() if local_ok else ""
    extra = {"If-None-Match": etag} if etag else None
    rel_url = f"{_GITHUB_API}/repos/{repo}/releases/tags/{urllib.parse.quote(TAG_MODELS, safe='')}"
    status = 0
    raw_body = b""
    resp_headers = {}
    tried_tokens = {resolved_token}
    for attempt in range(3):
        try:
            status, raw_body, resp_headers = _guarded_request(
                rel_url,
                cache_path=cache_path,
                method="GET",
                token=resolved_token,
                timeout=15.0,
                extra_headers=extra,
            )
            break
        except RuntimeError as exc:
            code = getattr(exc, "http_code", None)
            if attempt < 2 and code == 401:
                new_tok, new_src = _refresh_token_after_401(resolved_token, tok_source, auth_path, tried_tokens)
                if new_tok:
                    resolved_token, tok_source = new_tok, new_src
                    tried_tokens.add(resolved_token)
                    continue
            cache = _load_sync_cache(cache_path)
            cache["models_checked_at"] = now_ts
            _save_sync_cache(cache_path, cache)
            if "HTTP 404" in str(exc):
                return {"updated": False, "reason": "no_release"}
            if code in (403, 429):
                return {"updated": False, "reason": f"rate_limited_{code}"}
            raise

    cache = _load_sync_cache(cache_path)
    cache["models_checked_at"] = now_ts
    _save_sync_cache(cache_path, cache)
    if status == 304:
        return {"updated": False, "reason": "not_modified_304"}
    release = json.loads(raw_body.decode("utf-8"))

    assets = {str(a.get("name") or ""): a for a in (release.get("assets") or ())}
    manifest_asset = assets.get("model_manifest.json")
    if manifest_asset is None:
        return {"updated": False, "reason": "no_manifest"}
    manifest = json.loads(_download_release_asset(manifest_asset, resolved_token, timeout=20.0, cache_path=cache_path).decode("utf-8"))
    remote_seq = int(manifest.get("version_seq") or 0)
    bundle_sha = str(manifest.get("bundle_sha256") or "").strip().lower()
    bundle_name = _safe_bundle_filename(manifest.get("bundle_file") or "", "models_bundle_latest.zip", ".zip")
    reward_name = _safe_bundle_filename(manifest.get("reward_net_file") or "", "reward_net_v1.npz", ".npz")
    policy_name = _safe_bundle_filename(manifest.get("score_policy_file") or "", "score_policy_v1.npz", ".npz")
    if remote_seq <= 0:
        return {"updated": False, "reason": "invalid_manifest"}

    local_seq = 0
    reward_bundle_sha = ""
    if state_path.is_file():
        try:
            prev_state = json.loads(state_path.read_text(encoding="utf-8"))
            local_seq = int(prev_state.get("version_seq") or 0)
            reward_bundle_sha = str(prev_state.get("reward_bundle_sha256") or "").strip().lower()
        except Exception:
            local_seq = 0
            reward_bundle_sha = ""
    if (
        (
            remote_seq <= local_seq
            or (preserve_policy and bundle_sha and bundle_sha == reward_bundle_sha)
        )
        and (score_dir / policy_name).is_file()
        and (reward_dir / reward_name).is_file()
    ):
        hdr_map = {str(k).lower(): str(v) for k, v in (resp_headers or {}).items()}
        if hdr_map.get("etag") and remote_seq <= local_seq:
            cache["models_etag"] = hdr_map["etag"].strip()
            _save_sync_cache(cache_path, cache)
        return {"updated": False, "reason": "up_to_date", "version_seq": local_seq}

    bundle_asset = assets.get(bundle_name)
    if bundle_asset is None:
        return {"updated": False, "reason": "missing_bundle"}
    bundle_bytes = _download_release_asset(bundle_asset, resolved_token, timeout=120.0, cache_path=cache_path)
    actual_sha = hashlib.sha256(bundle_bytes).hexdigest().lower()
    if bundle_sha and actual_sha != bundle_sha:
        raise ValueError(f"model bundle sha256 mismatch: expected {bundle_sha}, got {actual_sha}")

    installed: list[str] = []
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        zip_path = tmp_dir / "bundle.zip"
        zip_path.write_bytes(bundle_bytes)
        extract_dir = tmp_dir / "extract"
        extract_dir.mkdir(parents=True, exist_ok=True)
        extract_root = extract_dir.resolve()
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                target = (extract_dir / member.filename).resolve()
                if not target.is_relative_to(extract_root):
                    raise ValueError(f"unsafe zip member path: {member.filename}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(member.filename))

        policy_src = next((p for p in extract_dir.rglob(policy_name) if p.is_file() and p.name == policy_name), None)
        reward_src = next((p for p in extract_dir.rglob(reward_name) if p.is_file() and p.name == reward_name), None)
        if policy_src is None or reward_src is None:
            return {"updated": False, "reason": "incomplete_bundle"}

        _validate_policy_npz(policy_src)
        _validate_reward_npz(reward_src)

        score_dest = (score_dir / policy_name).resolve()
        reward_dest = (reward_dir / reward_name).resolve()
        score_reward_dest = (score_dir / reward_name).resolve()
        if (
            score_dest.parent != score_dir.resolve()
            or reward_dest.parent != reward_dir.resolve()
            or score_reward_dest.parent != score_dir.resolve()
        ):
            raise ValueError("unsafe install destination")

        policy_bytes = policy_src.read_bytes()
        reward_bytes = reward_src.read_bytes()
        should_write_policy = not preserve_policy
        policy_deferred = False
        if score_dest.is_file():
            local_updates = _read_policy_updates(score_dest)
            bundle_updates = _read_policy_updates(policy_src)
            if preserve_policy:
                policy_deferred = local_updates >= 0 and bundle_updates > local_updates
            elif local_updates >= 0 and (bundle_updates < 0 or bundle_updates <= local_updates):
                should_write_policy = False
        if should_write_policy:
            _atomic_write_bytes(score_dest, policy_bytes)
            installed.append(f"score_rl/{policy_name}")
        _atomic_write_bytes(reward_dest, reward_bytes)
        _atomic_write_bytes(score_reward_dest, reward_bytes)
        installed.append(f"reward_ai/{reward_name}")

    saved_seq = local_seq if policy_deferred else remote_seq
    sync_state = {
        "schema": 1,
        "version_seq": saved_seq,
        "bundle_sha256": actual_sha,
        "reward_bundle_sha256": actual_sha,
        "installed": installed,
        "policy_preserved": not should_write_policy,
        "policy_deferred": policy_deferred,
        "synced_utc": _utc_stamp(),
    }
    _atomic_write_bytes(state_path, json.dumps(sync_state, ensure_ascii=False, indent=2).encode("utf-8"))
    hdr_map = {str(k).lower(): str(v) for k, v in (resp_headers or {}).items()}
    if hdr_map.get("etag") and not policy_deferred:
        cache = _load_sync_cache(cache_path)
        cache["models_etag"] = hdr_map["etag"].strip()
        _save_sync_cache(cache_path, cache)
    return {
        "updated": True,
        "version_seq": saved_seq,
        "installed": installed,
        "policy_preserved": not should_write_policy,
        "policy_deferred": policy_deferred,
    }


def enqueue_audit_sample(
    audit_dir: Path | str,
    before_frame: np.ndarray,
    after_frame: np.ndarray,
    vec_64,
    local_pred_score: float,
    uncertainty: float,
    action_meta: dict,
) -> Path | None:
    if (
        not isinstance(before_frame, np.ndarray)
        or not isinstance(after_frame, np.ndarray)
        or before_frame.shape != after_frame.shape
    ):
        return None
    ok_b, jpg_b = cv2.imencode(".jpg", before_frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    ok_a, jpg_a = cv2.imencode(".jpg", after_frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not (ok_b and ok_a):
        return None
    sample_id = f"{_utc_stamp()}_{uuid.uuid4().hex[:8]}"
    sample_dir = Path(audit_dir) / sample_id
    sample_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_bytes(sample_dir / "before.jpg", jpg_b.tobytes())
    _atomic_write_bytes(sample_dir / "after.jpg", jpg_a.tobytes())
    payload = {
        "schema": 1,
        "sample_id": sample_id,
        "created_utc": _utc_stamp(),
        "machine": platform.node() or _sanitize_node_name(),
        "vec_64": [float(x) for x in np.asarray(vec_64, dtype=np.float32).ravel()[:64]],
        "local_pred_score": float(local_pred_score),
        "uncertainty": float(uncertainty),
        "action_meta": dict(action_meta or {}),
    }
    _atomic_write_bytes(sample_dir / "sample.json", json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    return sample_dir


def _write_audit_batch_zip(zip_path: Path, sample_dirs: list[Path]) -> int:
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for sdir in sample_dirs:
            js = sdir / "sample.json"
            if js.is_file():
                zf.write(js, arcname=f"{sdir.name}/sample.json", compress_type=zipfile.ZIP_DEFLATED)
            for fname in ("before.jpg", "after.jpg"):
                fpath = sdir / fname
                if fpath.is_file():
                    zf.writestr(f"{sdir.name}/{fname}", _mask_jpeg_bytes_for_upload(fpath), compress_type=zipfile.ZIP_STORED)
    return zip_path.stat().st_size


def upload_pending_audits(
    audit_dir: Path | str,
    *,
    token: str | None = None,
    auth_path: Path | str | None = None,
    repo: str = SYNC_REPO,
    min_batch: int = 1,
    max_batch: int = 50,
    max_zip_bytes: int = MAX_ZIP_BYTES,
    cache_path: Path | str | None = None,
) -> dict:
    base = Path(audit_dir)
    if not base.is_dir():
        return {"uploaded": 0}
    sample_dirs = sorted(
        p for p in base.iterdir()
        if p.is_dir() and not p.is_symlink() and not p.name.startswith(".") and (p / "sample.json").is_file()
    )
    if len(sample_dirs) < max(1, int(min_batch)):
        return {"uploaded": 0, "queued": len(sample_dirs)}
    resolved_token, aud_source = (token, "explicit") if token else resolve_sync_token(auth_path)
    if not resolved_token:
        return {"uploaded": 0, "queued": len(sample_dirs), "reason": "no_token"}

    resolved_cache = Path(cache_path) if cache_path is not None else _default_sync_cache_path(base.parent if base.name == "audit_queue" else None)
    batch = sample_dirs[:max(1, int(max_batch))]
    claim_dir = base / f".sending_{uuid.uuid4().hex[:8]}"
    claim_dir.mkdir(parents=True, exist_ok=True)
    claimed: list[Path] = []
    for sdir in batch:
        dest = claim_dir / sdir.name
        try:
            shutil.move(str(sdir), str(dest))
            claimed.append(dest)
        except OSError:
            continue
    if not claimed:
        shutil.rmtree(claim_dir, ignore_errors=True)
        return {"uploaded": 0, "queued": len(sample_dirs)}

    limit_bytes = max(32768, int(max_zip_bytes))
    uploaded_assets: list[str] = []
    uploaded_count = 0
    try:
        release = None
        tried_tokens = {resolved_token}
        for attempt in range(3):
            try:
                release = _get_or_create_release(repo, TAG_AUDIT, resolved_token, cache_path=resolved_cache)
                break
            except RuntimeError as exc:
                if attempt < 2 and getattr(exc, "http_code", None) == 401:
                    new_tok, new_src = _refresh_token_after_401(resolved_token, aud_source, auth_path, tried_tokens)
                    if new_tok:
                        resolved_token, aud_source = new_tok, new_src
                        tried_tokens.add(resolved_token)
                        continue
                raise
        stamp = _utc_stamp()
        machine = _sanitize_node_name()
        batch_id = uuid.uuid4().hex[:8]
        with tempfile.TemporaryDirectory() as tmp_str:
            tmp_dir = Path(tmp_str)
            sub_batches = [claimed]
            part_no = 0
            while sub_batches:
                part_dirs = sub_batches.pop(0)
                part_no += 1
                zip_name = f"audit_{stamp}_{machine}_{batch_id}_p{part_no:02d}.zip"
                zip_path = tmp_dir / zip_name
                actual_sz = _write_audit_batch_zip(zip_path, part_dirs)
                if actual_sz > limit_bytes:
                    zip_path.unlink(missing_ok=True)
                    if len(part_dirs) > 1:
                        mid = len(part_dirs) // 2
                        sub_batches.insert(0, part_dirs[mid:])
                        sub_batches.insert(0, part_dirs[:mid])
                        part_no -= 1
                        continue
                    raise ValueError(f"audit sample exceeds max_zip_bytes ({actual_sz} > {limit_bytes})")
                _upload_release_asset(release, zip_path, zip_name, resolved_token, repo, cache_path=resolved_cache)
                uploaded_assets.append(zip_name)
                uploaded_count += len(part_dirs)
                for sdir in part_dirs:
                    shutil.rmtree(sdir, ignore_errors=True)
        shutil.rmtree(claim_dir, ignore_errors=True)
        return {"uploaded": uploaded_count, "asset": uploaded_assets[0], "assets": uploaded_assets}
    except Exception as exc:
        for cdir in claimed:
            if cdir.exists():
                target = base / cdir.name
                if not target.exists():
                    try:
                        shutil.move(str(cdir), str(target))
                    except OSError:
                        pass
        try:
            if claim_dir.exists() and not any(claim_dir.iterdir()):
                claim_dir.rmdir()
        except OSError:
            pass
        if getattr(exc, "http_code", None) in (403, 429) or "rate_limit_backoff" in str(exc):
            return {"uploaded": uploaded_count, "queued": len(sample_dirs) - uploaded_count, "reason": "rate_limit_backoff"}
        raise
