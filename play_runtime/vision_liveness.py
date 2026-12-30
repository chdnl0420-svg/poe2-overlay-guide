"""Low-cost, nonblocking liveness gate for Path of Exile 2 AI vision play.

Combines three independent signals without blocking on a hung target window:
1. Nonblocking Win32 responsiveness polling (``IsWindow``,
   ``GetWindowThreadProcessId``, ``IsHungAppWindow``) with verified HWND/PID.
2. PID-specific, target-bounded incremental client log tailing with rollover
   support for ``Deadlock detected`` / ``Recovered from deadlock`` engine events.
3. Low-cost monotonic visual liveness over HUD- and overlay-excluded world
   pixel samples, never trusting frame identifiers alone.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import time
from typing import Any, Callable

import numpy as np


class LivenessState(StrEnum):
    """Discrete states emitted by :class:`VisionLiveness`."""

    HEALTHY = "healthy"
    HEALTHY_IDLE = "healthy_idle"
    RECOVERING = "recovering"
    FROZEN_SCREEN = "frozen_screen"
    GAME_HUNG = "game_hung"
    NO_FRAME = "no_frame"


HEALTHY_STATES: frozenset[LivenessState] = frozenset(
    {LivenessState.HEALTHY, LivenessState.HEALTHY_IDLE}
)
BLOCKED_STATES: frozenset[LivenessState] = frozenset(
    {
        LivenessState.NO_FRAME,
        LivenessState.FROZEN_SCREEN,
        LivenessState.GAME_HUNG,
        LivenessState.RECOVERING,
    }
)

_DEFAULT_EXCLUDE_RECTS: tuple[tuple[float, float, float, float], ...] = (
    (0.0, 0.0, 1.0, 0.12),
    (0.0, 0.76, 1.0, 1.0),
    (0.0, 0.0, 0.08, 1.0),
    (0.92, 0.0, 1.0, 1.0),
    (0.0, 0.0, 0.32, 0.22),
    (0.74, 0.0, 1.0, 0.44),
    (0.0, 0.42, 0.46, 1.0),
    (0.78, 0.70, 1.0, 1.0),
)

_DEFAULT_LOG_CANDIDATES: tuple[str, ...] = (
    r"C:\Kakaogames\Path of Exile2\logs\KakaoClient.txt",
    r"C:\DaumGames\Path of Exile 2\logs\KakaoClient.txt",
    r"C:\Program Files (x86)\Grinding Gear Games\Path of Exile 2\logs\Client.txt",
    r"C:\Program Files (x86)\Steam\steamapps\common\Path of Exile 2\logs\Client.txt",
)

_LOG_EVENT_RE = re.compile(
    r"^(?P<ts>\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2})\s+"
    r"(?:\S+\s+){0,3}"
    r"\[(?P<level>CRIT|ERROR|WARN|INFO|DEBUG)\s+(?:KakaoClient|Client)\s+(?P<pid>\d+)\]\s+"
    r"(?:\[[A-Z][A-Z0-9 _-]{0,23}\]\s+)?"
    r"(?P<kind>Deadlock detected|Recovered from deadlock)\b"
    r"(?P<rest>[^\r\n]{0,256})",
    re.IGNORECASE,
)
_TIMEOUT_MS_RE = re.compile(r"\btimeout\s+(\d{1,7})\s*ms\b", re.IGNORECASE)
_MAX_CARRY_BYTES = 8192
_HEAD_FINGERPRINT_BYTES = 256
_MAX_FUTURE_SKEW_SEC = 300.0
_CREATE_TIME_TOLERANCE_SEC = 5.0
_MIN_FRAME_HEIGHT = 64
_MIN_FRAME_WIDTH = 64
_MAX_RECOVERY_HASHES = 32
_FLOAT_EPS = 1e-9


@dataclass(frozen=True)
class Win32ProbeResult:
    """Result of a single nonblocking OS window responsiveness probe."""

    hwnd_verified: bool
    pid_verified: bool
    os_hung: bool | None
    error: str = ""


class DefaultWin32Probe:
    """Nonblocking Win32 probe using only ``IsWindow``, ``GetWindowThreadProcessId``,
    and ``IsHungAppWindow`` without sending synchronous window messages."""

    def __init__(
        self,
        *,
        user32: Any = None,
        create_time_fn: Callable[[int], float | None] | None = None,
    ) -> None:
        self._user32 = user32
        self._create_time_fn = create_time_fn

    def _get_user32(self) -> Any:
        if self._user32 is not None:
            return self._user32
        if os.name != "nt":
            return None
        return ctypes.windll.user32

    def _get_create_time(self, pid: int) -> float | None:
        if self._create_time_fn is not None:
            return self._create_time_fn(pid)
        try:
            import psutil

            return float(psutil.Process(pid).create_time())
        except Exception:
            return None

    def __call__(
        self,
        hwnd: int,
        pid: int,
        process_create_time: float | None = None,
    ) -> Win32ProbeResult:
        if type(hwnd) is not int or hwnd <= 0 or type(pid) is not int or pid <= 0:
            return Win32ProbeResult(False, False, None, "invalid_target")
        user32 = self._get_user32()
        if user32 is None:
            return Win32ProbeResult(False, False, None, "win32_unavailable")
        try:
            handle = wintypes.HWND(hwnd)
            if not user32.IsWindow(handle):
                return Win32ProbeResult(False, False, None, "window_invalid")
            owner_pid = wintypes.DWORD(0)
            thread_id = user32.GetWindowThreadProcessId(handle, ctypes.byref(owner_pid))
            if not thread_id or int(owner_pid.value) != pid:
                return Win32ProbeResult(True, False, None, "target_pid_mismatch")
            if process_create_time is not None:
                actual_ct = self._get_create_time(pid)
                if (
                    actual_ct is None
                    or not math.isfinite(actual_ct)
                    or abs(actual_ct - float(process_create_time)) > 1e-3
                ):
                    return Win32ProbeResult(True, False, None, "target_pid_reused")
            hung = bool(user32.IsHungAppWindow(handle))
            return Win32ProbeResult(True, True, hung, "")
        except Exception:
            return Win32ProbeResult(False, False, None, "os_probe_error")


@dataclass(frozen=True)
class LivenessConfig:
    """Thresholds and sampling parameters for :class:`VisionLiveness`.

    All durations are evaluated on the monotonic clock.
    """

    frozen_screen_sec: float = 4.0
    idle_after_sec: float = 0.75
    no_frame_timeout_sec: float = 2.5
    os_poll_interval_sec: float = 0.5
    recovery_os_poll_interval_sec: float = 0.15
    log_poll_interval_sec: float = 0.5
    log_rediscover_interval_sec: float = 5.0
    log_initial_tail_bytes: int = 262_144
    log_max_read_bytes: int = 262_144
    deadlock_stale_sec: float = 120.0
    recovery_moving_frames: int = 3
    recovery_min_span_sec: float = 0.35
    recovery_os_polls: int = 2
    deadlock_independent_moving_frames: int = 5
    deadlock_independent_min_sec: float = 2.0
    deadlock_independent_os_polls: int = 3
    world_change_abs_diff: int = 6
    world_idle_changed_ratio: float = 0.003
    world_idle_mean_diff: float = 0.5
    world_motion_changed_ratio: float = 0.025
    world_motion_mean_diff: float = 1.8
    sample_grid: tuple[int, int] = (48, 80)
    extra_exclude_rects: tuple[tuple[float, float, float, float], ...] = ()


@dataclass(frozen=True)
class LivenessSnapshot:
    """Immutable liveness decision, evidence, and counters returned to callers."""

    state: LivenessState
    allow_play: bool
    blocked: bool
    safe_for_window_calls: bool
    reason_code: str
    evidence: dict[str, Any]
    counters: dict[str, int]
    observed_mono: float

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe diagnostic payload containing no raw log or chat text."""
        return {
            "state": str(self.state),
            "allow_play": bool(self.allow_play),
            "blocked": bool(self.blocked),
            "safe_for_window_calls": bool(self.safe_for_window_calls),
            "reason_code": str(self.reason_code),
            "evidence": dict(self.evidence),
            "counters": dict(self.counters),
            "observed_mono": round(float(self.observed_mono), 3),
        }


_USER_STATE_MAX_BYTES = 262_144


def _is_plain_regular_file(path: Path) -> bool:
    try:
        st = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and not stat.S_ISLNK(st.st_mode)


def _default_log_path_resolver() -> Path | None:
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        state_path = Path(appdata) / "Poe2Guide" / "user_state.json"
        try:
            st = os.lstat(state_path)
            if (
                stat.S_ISREG(st.st_mode)
                and not stat.S_ISLNK(st.st_mode)
                and 0 < st.st_size <= _USER_STATE_MAX_BYTES
            ):
                data = json.loads(state_path.read_text(encoding="utf-8-sig"))
                if isinstance(data, dict):
                    raw_lp = str(data.get("log_path") or "").strip()
                    if raw_lp:
                        candidate = Path(raw_lp)
                        if _is_plain_regular_file(candidate):
                            return candidate
        except (OSError, ValueError, TypeError):
            pass
    for candidate_str in _DEFAULT_LOG_CANDIDATES:
        candidate = Path(candidate_str)
        if _is_plain_regular_file(candidate):
            return candidate
    return None


def _parse_local_log_epoch(ts_text: str) -> float | None:
    try:
        return datetime.strptime(ts_text, "%Y/%m/%d %H:%M:%S").timestamp()
    except (ValueError, OSError, OverflowError):
        return None


class _ClientLogMonitor:
    def __init__(
        self,
        *,
        config: LivenessConfig,
        wall_clock: Callable[[], float],
        log_path: Path | str | None = None,
        log_path_resolver: Callable[[], Path | None] | None = None,
    ) -> None:
        self._config = config
        self._wall_clock = wall_clock
        self._explicit_path = Path(log_path) if log_path is not None else None
        self._resolver = log_path_resolver
        self._resolved_path: Path | None = self._explicit_path
        self._last_resolve_mono: float | None = None
        self._last_poll_mono: float | None = None
        self._target_pid: int | None = None
        self._process_create_time: float | None = None
        self._initialized = False
        self._offset = 0
        self._carry = b""
        self._file_id: tuple[int, int] | None = None
        self._head_digest = b""
        self.status = "unconfigured"
        self.deadlock_active = False
        self.deadlock_timeout_ms: int | None = None
        self.deadlock_since_mono: float | None = None
        self.recovery_proof = ""
        self.polls = 0
        self.rollovers = 0
        self.deadlock_events = 0
        self.deadlock_recoveries = 0
        self.other_pid_ignored = 0
        self.stale_ignored = 0

    def reset_for_target(
        self,
        pid: int | None,
        process_create_time: float | None,
        *,
        log_path: Path | str | None = None,
    ) -> None:
        if log_path is not None:
            self._explicit_path = Path(log_path)
            self._resolved_path = self._explicit_path
        self._target_pid = pid
        self._process_create_time = process_create_time
        self._initialized = False
        self._offset = 0
        self._carry = b""
        self._file_id = None
        self._head_digest = b""
        self._last_poll_mono = None
        self.deadlock_active = False
        self.deadlock_timeout_ms = None
        self.deadlock_since_mono = None
        self.recovery_proof = ""

    def clear_deadlock_by_independent_proof(self) -> None:
        if self.deadlock_active:
            self.deadlock_active = False
            self.recovery_proof = "independent_motion_proof"

    def _resolve_path(self, mono_now: float) -> Path | None:
        if self._explicit_path is not None:
            return self._explicit_path
        if (
            self._resolved_path is not None
            and self._last_resolve_mono is not None
            and (mono_now - self._last_resolve_mono) < self._config.log_rediscover_interval_sec
        ):
            return self._resolved_path
        if (
            self._resolved_path is None
            and self._last_resolve_mono is not None
            and (mono_now - self._last_resolve_mono) < self._config.log_rediscover_interval_sec
        ):
            return None
        self._last_resolve_mono = mono_now
        resolver = self._resolver or _default_log_path_resolver
        try:
            found = resolver()
            self._resolved_path = Path(found) if found is not None else None
        except Exception:
            self._resolved_path = None
        return self._resolved_path

    def _safe_lstat(self, path: Path) -> os.stat_result | None:
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            self.status = "missing"
            return None
        except OSError:
            self.status = "unavailable"
            return None
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
            self.status = "unavailable"
            return None
        return st

    def _read_head_digest(self, fh: Any) -> bytes:
        fh.seek(0)
        head = fh.read(_HEAD_FINGERPRINT_BYTES)
        return hashlib.blake2b(head, digest_size=16).digest()

    def poll(self, mono_now: float, *, force: bool = False) -> bool:
        if self._target_pid is None or self._target_pid <= 0:
            self.status = "unconfigured"
            return False
        if (
            not force
            and self._last_poll_mono is not None
            and (mono_now - self._last_poll_mono) + _FLOAT_EPS < self._config.log_poll_interval_sec
        ):
            return False
        self._last_poll_mono = mono_now
        self.polls += 1
        path = self._resolve_path(mono_now)
        if path is None:
            self.status = "missing"
            return False
        st = self._safe_lstat(path)
        if st is None:
            return False
        file_id = (int(st.st_dev), int(st.st_ino))
        file_size = int(st.st_size)
        new_deadlock_seen = False
        try:
            with path.open("rb") as fh:
                head_digest = self._read_head_digest(fh)
                if not self._initialized:
                    self._initialized = True
                    self._file_id = file_id
                    self._head_digest = head_digest
                    self._carry = b""
                    tail_budget = max(256, int(self._config.log_initial_tail_bytes))
                    start = max(0, file_size - tail_budget)
                    fh.seek(start)
                    chunk = fh.read(tail_budget)
                    self._offset = start + len(chunk)
                    if start > 0:
                        nl = chunk.find(b"\n")
                        chunk = chunk[nl + 1 :] if nl != -1 else b""
                    new_deadlock_seen = self._consume_chunk(chunk, mono_now, is_initial=True)
                else:
                    rolled = (
                        file_id != self._file_id
                        or file_size < self._offset
                        or (
                            file_size >= _HEAD_FINGERPRINT_BYTES
                            and self._head_digest
                            and head_digest != self._head_digest
                        )
                    )
                    if rolled:
                        self.rollovers += 1
                        self._file_id = file_id
                        self._head_digest = head_digest
                        self._carry = b""
                        tail_budget = max(256, int(self._config.log_initial_tail_bytes))
                        start = max(0, file_size - tail_budget)
                        fh.seek(start)
                        chunk = fh.read(tail_budget)
                        self._offset = start + len(chunk)
                        if start > 0:
                            nl = chunk.find(b"\n")
                            chunk = chunk[nl + 1 :] if nl != -1 else b""
                        new_deadlock_seen = self._consume_chunk(chunk, mono_now, is_initial=False)
                    else:
                        if file_size > self._offset:
                            max_inc = max(256, int(self._config.log_max_read_bytes))
                            pending = file_size - self._offset
                            if pending > max_inc:
                                start = file_size - max_inc
                                self._carry = b""
                                fh.seek(start)
                                chunk = fh.read(max_inc)
                                self._offset = start + len(chunk)
                                nl = chunk.find(b"\n")
                                chunk = chunk[nl + 1 :] if nl != -1 else b""
                            else:
                                fh.seek(self._offset)
                                chunk = fh.read(pending)
                                self._offset += len(chunk)
                            new_deadlock_seen = self._consume_chunk(
                                chunk, mono_now, is_initial=False
                            )
                        self._head_digest = head_digest
            self.status = "ok"
        except OSError:
            self.status = "error"
            return False
        return new_deadlock_seen

    def _consume_chunk(self, chunk: bytes, mono_now: float, *, is_initial: bool) -> bool:
        if not chunk:
            return False
        combined = self._carry + chunk
        parts = combined.split(b"\n")
        trailing = parts.pop()
        if len(trailing) > _MAX_CARRY_BYTES:
            trailing = trailing[-_MAX_CARRY_BYTES:]
        self._carry = trailing
        wall_now = float(self._wall_clock())
        new_deadlock_seen = False
        for raw_line in parts:
            if not raw_line or (b"Deadlock" not in raw_line and b"deadlock" not in raw_line):
                continue
            text = raw_line.decode("utf-8", errors="ignore").strip()
            match = _LOG_EVENT_RE.match(text)
            if match is None:
                continue
            line_pid = int(match.group("pid"))
            if line_pid != self._target_pid:
                self.other_pid_ignored += 1
                continue
            event_epoch = _parse_local_log_epoch(match.group("ts"))
            if event_epoch is None:
                continue
            if (
                self._process_create_time is not None
                and event_epoch < (self._process_create_time - _CREATE_TIME_TOLERANCE_SEC)
            ):
                self.stale_ignored += 1
                continue
            age_sec = wall_now - event_epoch
            if age_sec < -_MAX_FUTURE_SKEW_SEC:
                self.stale_ignored += 1
                continue
            if is_initial and age_sec > self._config.deadlock_stale_sec:
                self.stale_ignored += 1
                continue
            kind = match.group("kind").lower()
            if kind.startswith("deadlock"):
                timeout_match = _TIMEOUT_MS_RE.search(match.group("rest") or "")
                timeout_ms = int(timeout_match.group(1)) if timeout_match else None
                self.deadlock_events += 1
                self.deadlock_active = True
                self.deadlock_timeout_ms = timeout_ms
                self.deadlock_since_mono = mono_now - max(0.0, age_sec) if is_initial else mono_now
                self.recovery_proof = ""
                new_deadlock_seen = True
            else:
                self.deadlock_recoveries += 1
                self.deadlock_active = False
                self.recovery_proof = "log_recovered"
                new_deadlock_seen = False
        return new_deadlock_seen


class _WorldSampler:
    def __init__(self, config: LivenessConfig) -> None:
        self._grid_h = max(8, int(config.sample_grid[0]))
        self._grid_w = max(8, int(config.sample_grid[1]))
        self._rects = _DEFAULT_EXCLUDE_RECTS + tuple(config.extra_exclude_rects)
        self._cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def _indices_for_shape(self, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
        key = (height, width)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        ys_1d = np.linspace(0, height - 1, self._grid_h, dtype=np.intp)
        xs_1d = np.linspace(0, width - 1, self._grid_w, dtype=np.intp)
        yy, xx = np.meshgrid(ys_1d, xs_1d, indexing="ij")
        yn = yy.astype(np.float32) / float(max(1, height))
        xn = xx.astype(np.float32) / float(max(1, width))
        keep = np.ones((self._grid_h, self._grid_w), dtype=bool)
        for x0, y0, x1, y1 in self._rects:
            excluded = (xn >= x0) & (xn < x1) & (yn >= y0) & (yn < y1)
            keep &= ~excluded
        if not np.any(keep):
            keep[self._grid_h // 4 : (3 * self._grid_h) // 4, self._grid_w // 4 : (3 * self._grid_w) // 4] = True
        pair = (yy[keep], xx[keep])
        if len(self._cache) >= 8:
            self._cache.clear()
        self._cache[key] = pair
        return pair

    def sample(self, frame: np.ndarray) -> tuple[np.ndarray, bytes]:
        height, width = frame.shape[:2]
        ys, xs = self._indices_for_shape(height, width)
        pixels = np.ascontiguousarray(frame[ys, xs], dtype=np.uint8)
        digest = hashlib.blake2b(pixels.data, digest_size=16).digest()
        return pixels, digest


def _is_valid_frame(frame: Any) -> bool:
    return (
        isinstance(frame, np.ndarray)
        and frame.ndim == 3
        and frame.shape[2] == 3
        and frame.shape[0] >= _MIN_FRAME_HEIGHT
        and frame.shape[1] >= _MIN_FRAME_WIDTH
        and frame.dtype == np.uint8
    )


def _is_valid_capture_time(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(float(value)) and float(value) >= 0.0


class VisionLiveness:
    """Low-cost, nonblocking liveness gate for AI play sessions.

    Typical session integration uses two calls:
    - :meth:`preflight`: nonblocking OS/log/staleness check before any window
      geometry, focus, or capture calls.
    - :meth:`observe`: per-frame visual and OS/log liveness update using
      ``observe(frame, capture_id, capture_time)``.
    """

    def __init__(
        self,
        hwnd: int | None = None,
        pid: int | None = None,
        process_create_time: float | None = None,
        *,
        config: LivenessConfig | None = None,
        log_path: Path | str | None = None,
        log_path_resolver: Callable[[], Path | None] | None = None,
        mono_clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
        win32_probe: Callable[[int, int, float | None], Win32ProbeResult] | None = None,
        process_create_time_fn: Callable[[int], float | None] | None = None,
    ) -> None:
        self.config = config or LivenessConfig()
        self._mono_clock = mono_clock
        self._wall_clock = wall_clock
        self._win32_probe = win32_probe or DefaultWin32Probe(create_time_fn=process_create_time_fn)
        self._sampler = _WorldSampler(self.config)
        self._log = _ClientLogMonitor(
            config=self.config,
            wall_clock=self._wall_clock,
            log_path=log_path,
            log_path_resolver=log_path_resolver,
        )
        self._hwnd: int | None = None
        self._pid: int | None = None
        self._process_create_time: float | None = None
        self._last_mono: float = 0.0
        self._init_runtime_state()
        if hwnd is not None and pid is not None:
            self.bind_target(hwnd, pid, process_create_time, log_path=log_path)

    def _init_runtime_state(self) -> None:
        self._state = LivenessState.NO_FRAME
        self._reason_code = "no_frame"
        self._needs_verified_recovery = False
        self._os_probe_result = Win32ProbeResult(False, False, None, "unpolled")
        self._last_os_poll_mono: float | None = None
        self._last_capture_id: Any = None
        self._last_capture_time: float | None = None
        self._last_fresh_frame_mono: float | None = None
        self._last_live_world_mono: float | None = None
        self._last_motion_mono: float | None = None
        self._unchanged_world_since_mono: float | None = None
        self._last_world_sample: np.ndarray | None = None
        self._interval_sample: np.ndarray | None = None
        self._interval_start = 0.
        self._last_world_hash: bytes | None = None
        self._last_world_changed_ratio: float = 0.0
        self._last_world_mean_diff: float = 0.0
        self._last_world_hash_changed: bool = False
        self._last_capture_id_advanced: bool = False
        self._last_capture_time_advanced: bool = False
        self._recovery_moving_streak: int = 0
        self._recovery_world_hashes: set[bytes] = set()
        self._recovery_first_moving_mono: float | None = None
        self._recovery_fresh_streak: int = 0
        self._recovery_first_fresh_mono: float | None = None
        self._recovery_requires_motion: bool = False
        self._recovery_os_ok_streak: int = 0
        self._counters: dict[str, int] = {
            "observations": 0,
            "preflights": 0,
            "frames_accepted": 0,
            "frames_duplicate_id": 0,
            "frames_stale_time": 0,
            "frames_invalid": 0,
            "frames_moving": 0,
            "frames_unchanged_world": 0,
            "os_polls": 0,
            "os_hung_hits": 0,
            "os_mismatch_hits": 0,
            "blocked_transitions": 0,
            "recoveries_completed": 0,
            "transitions_game_hung": 0,
            "transitions_frozen_screen": 0,
            "transitions_no_frame": 0,
            "transitions_recovering": 0,
        }

    def _mono_now(self, override: float | None = None) -> float:
        raw = float(self._mono_clock()) if override is None else float(override)
        if not math.isfinite(raw):
            return self._last_mono
        if self._last_mono > 0.0 and raw < self._last_mono:
            return self._last_mono
        self._last_mono = raw
        return raw

    def reset(self) -> None:
        """Reset all frame, recovery, and target monitoring state."""
        self._init_runtime_state()
        self._log.reset_for_target(self._pid, self._process_create_time)

    def bind_target(
        self,
        hwnd: int,
        pid: int,
        process_create_time: float | None = None,
        *,
        log_path: Path | str | None = None,
    ) -> None:
        """Bind or rebind the monitored game target ``(hwnd, pid, process_create_time)``.

        Rebinding to the same process (for example after focus loss or window
        re-validation) preserves active hung/frozen/recovery state so focus or
        rebind transitions can never clear a block.
        """
        same_process = (
            self._pid is not None
            and pid == self._pid
            and (
                process_create_time is None
                or self._process_create_time is None
                or abs(float(process_create_time) - float(self._process_create_time)) <= 1e-3
            )
        )
        self._hwnd = int(hwnd)
        self._pid = int(pid)
        if process_create_time is not None:
            self._process_create_time = float(process_create_time)
        elif not same_process:
            self._process_create_time = None
        if same_process:
            if log_path is not None:
                self._log._explicit_path = Path(log_path)
                self._log._resolved_path = Path(log_path)
            self._last_os_poll_mono = None
            return
        self._init_runtime_state()
        self._log.reset_for_target(self._pid, self._process_create_time, log_path=log_path)

    def reset_capture_stream(self) -> None:
        """Notify that the capture stream restarted (e.g., new ``GameFrames`` instance).

        Clears stream-local capture ID/timestamp baselines without clearing any
        active block, world snapshot, or deadlock status, and resets any partial
        recovery streak so recovery must be earned by fresh distinct motion.
        """
        self._last_capture_id = None
        self._last_capture_time = None
        self._reset_recovery_motion()

    def on_focus_change(self, focused: bool | None = None) -> None:
        """Record a focus transition without ever treating focus as recovery proof."""
        _ = focused
        if self._state in BLOCKED_STATES:
            self._reset_recovery_motion()

    def on_recording_change(self, recording_id: Any = None) -> None:
        """Record a recording/session identifier change without granting recovery proof."""
        _ = recording_id
        if self._state in BLOCKED_STATES:
            self._reset_recovery_motion()

    def _reset_recovery_motion(self) -> None:
        self._recovery_moving_streak = 0
        self._recovery_world_hashes.clear()
        self._recovery_first_moving_mono = None
        self._recovery_fresh_streak = 0
        self._recovery_first_fresh_mono = None

    def _reset_recovery_all(self) -> None:
        self._reset_recovery_motion()
        self._recovery_os_ok_streak = 0

    def _transition(self, new_state: LivenessState, reason_code: str) -> None:
        prev = self._state
        self._state = new_state
        self._reason_code = reason_code
        if new_state != prev:
            if new_state in BLOCKED_STATES and prev in HEALTHY_STATES:
                self._counters["blocked_transitions"] += 1
            if new_state == LivenessState.GAME_HUNG:
                self._counters["transitions_game_hung"] += 1
            elif new_state == LivenessState.FROZEN_SCREEN:
                self._counters["transitions_frozen_screen"] += 1
            elif new_state == LivenessState.NO_FRAME:
                self._counters["transitions_no_frame"] += 1
            elif new_state == LivenessState.RECOVERING:
                self._counters["transitions_recovering"] += 1

    def _poll_os_and_log(self, mono_now: float, *, force: bool = False) -> bool:
        if self._hwnd is None or self._pid is None:
            self._os_probe_result = Win32ProbeResult(False, False, None, "target_unbound")
            return False
        os_interval = (
            self.config.recovery_os_poll_interval_sec
            if (self._needs_verified_recovery or self._state in BLOCKED_STATES)
            else self.config.os_poll_interval_sec
        )
        should_poll_os = (
            force
            or self._last_os_poll_mono is None
            or (mono_now - self._last_os_poll_mono) + _FLOAT_EPS >= os_interval
        )
        if should_poll_os:
            self._last_os_poll_mono = mono_now
            self._counters["os_polls"] += 1
            res = self._win32_probe(self._hwnd, self._pid, self._process_create_time)
            self._os_probe_result = res
            if not res.hwnd_verified or not res.pid_verified or res.os_hung is None:
                self._counters["os_mismatch_hits"] += 1
                self._reset_recovery_all()
            elif res.os_hung:
                self._counters["os_hung_hits"] += 1
                self._needs_verified_recovery = True
                self._recovery_requires_motion = True
                self._reset_recovery_all()
            elif self._needs_verified_recovery:
                self._recovery_os_ok_streak += 1

        new_deadlock = self._log.poll(mono_now, force=force)
        if new_deadlock:
            self._needs_verified_recovery = True
            self._recovery_requires_motion = True
            self._reset_recovery_all()
            return True
        if self._log.deadlock_active and not self._needs_verified_recovery:
            self._needs_verified_recovery = True
            self._recovery_requires_motion = True
            self._reset_recovery_all()
            return True
        return False

    def _required_recovery_bars(self) -> tuple[int, float, int]:
        if self._log.deadlock_active:
            return (
                max(1, int(self.config.deadlock_independent_moving_frames)),
                max(0.0, float(self.config.deadlock_independent_min_sec)),
                max(1, int(self.config.deadlock_independent_os_polls)),
            )
        return (
            max(1, int(self.config.recovery_moving_frames)),
            max(0.0, float(self.config.recovery_min_span_sec)),
            max(1, int(self.config.recovery_os_polls)),
        )

    def _target_invalid_reason(self) -> str | None:
        if self._hwnd is None or self._pid is None:
            return "target_unbound"
        res = self._os_probe_result
        if not res.hwnd_verified:
            return res.error or "window_invalid"
        if not res.pid_verified:
            return res.error or "target_pid_mismatch"
        if res.os_hung is None:
            return res.error or "os_probe_error"
        return None

    def preflight(
        self,
        hwnd: int | None = None,
        pid: int | None = None,
        process_create_time: float | None = None,
        *,
        now: float | None = None,
    ) -> LivenessSnapshot:
        """Run a fast, nonblocking preflight check before window or capture calls.

        Avoids synchronous window message calls on hung targets. Check
        ``snapshot.safe_for_window_calls`` before calling window geometry or
        focus APIs, and ``snapshot.allow_play`` before dispatching inputs.
        """
        mono_now = self._mono_now(now)
        self._counters["preflights"] += 1
        if hwnd is not None and pid is not None:
            self.bind_target(hwnd, pid, process_create_time)
        self._poll_os_and_log(mono_now, force=True)

        invalid_reason = self._target_invalid_reason()
        if invalid_reason is not None:
            self._needs_verified_recovery = True
            self._reset_recovery_all()
            self._transition(LivenessState.NO_FRAME, invalid_reason)
            return self._build_snapshot(mono_now)

        if self._os_probe_result.os_hung is True:
            self._needs_verified_recovery = True
            self._reset_recovery_all()
            self._transition(LivenessState.GAME_HUNG, "os_window_hung")
            return self._build_snapshot(mono_now)

        if self._log.deadlock_active:
            self._needs_verified_recovery = True
            if self._recovery_moving_streak > 0:
                self._transition(LivenessState.RECOVERING, "recovering_deadlock")
            else:
                self._transition(LivenessState.GAME_HUNG, "client_deadlock_log")
            return self._build_snapshot(mono_now)

        if self._last_fresh_frame_mono is not None:
            if (mono_now - self._last_fresh_frame_mono) + _FLOAT_EPS >= self.config.no_frame_timeout_sec:
                self._needs_verified_recovery = True
                self._reset_recovery_motion()
                self._transition(LivenessState.NO_FRAME, "frame_timeout")
                return self._build_snapshot(mono_now)

        if self._needs_verified_recovery:
            if self._state == LivenessState.FROZEN_SCREEN:
                return self._build_snapshot(mono_now)
            if self._state == LivenessState.NO_FRAME:
                return self._build_snapshot(mono_now)
            self._transition(LivenessState.RECOVERING, "recovering_frames")
            return self._build_snapshot(mono_now)

        if self._last_fresh_frame_mono is None:
            self._transition(LivenessState.NO_FRAME, "no_frame")
            return self._build_snapshot(mono_now)

        return self._build_snapshot(mono_now)

    def observe(
        self,
        frame: Any,
        capture_id: Any,
        capture_time: Any,
        *,
        now: float | None = None,
    ) -> LivenessSnapshot:
        """Observe one captured frame and return the updated liveness decision.

        Parameters
        ----------
        frame:
            Captured BGR ``uint8`` frame array (for example ``(576, 960, 3)``),
            or ``None`` if capture produced no frame.
        capture_id:
            Monotonic or opaque frame identifier. Never treated as sole liveness
            evidence.
        capture_time:
            Capture monotonic timestamp associated with the frame.
        now:
            Optional monotonic timestamp override for deterministic tests.
        """
        mono_now = self._mono_now(now)
        self._counters["observations"] += 1
        deadlock_just_entered = self._poll_os_and_log(mono_now, force=False)

        invalid_reason = self._target_invalid_reason()
        if invalid_reason is not None:
            self._needs_verified_recovery = True
            self._reset_recovery_all()
            self._transition(LivenessState.NO_FRAME, invalid_reason)
            return self._build_snapshot(mono_now)

        if self._os_probe_result.os_hung is True:
            self._needs_verified_recovery = True
            self._reset_recovery_all()
            self._transition(LivenessState.GAME_HUNG, "os_window_hung")
            return self._build_snapshot(mono_now)

        if not _is_valid_frame(frame):
            self._counters["frames_invalid"] += 1
            if self._last_fresh_frame_mono is not None:
                self._needs_verified_recovery = True
            self._reset_recovery_motion()
            if self._log.deadlock_active:
                self._transition(LivenessState.GAME_HUNG, "client_deadlock_log")
            else:
                reason = "no_frame" if frame is None else "invalid_frame"
                self._transition(LivenessState.NO_FRAME, reason)
            return self._build_snapshot(mono_now)

        id_advanced = capture_id is not None and (
            self._last_capture_id is None or capture_id != self._last_capture_id
        )
        time_valid = _is_valid_capture_time(capture_time)
        time_advanced = time_valid and (
            self._last_capture_time is None or float(capture_time) > self._last_capture_time
        )
        self._last_capture_id_advanced = id_advanced
        self._last_capture_time_advanced = time_advanced

        if capture_id is not None and self._last_capture_id is not None and not id_advanced:
            self._counters["frames_duplicate_id"] += 1
        if not time_advanced:
            self._counters["frames_stale_time"] += 1

        is_stale_delivery = (not time_advanced) or (
            capture_id is not None and self._last_capture_id is not None and not id_advanced
        )
        if not is_stale_delivery:
            self._last_capture_id = capture_id
            self._last_capture_time = float(capture_time)
            self._last_fresh_frame_mono = mono_now
            self._counters["frames_accepted"] += 1

        world_sample, world_hash = self._sampler.sample(frame)
        if deadlock_just_entered:
            self._recovery_requires_motion = True
            if not is_stale_delivery:
                self._last_world_sample = world_sample
                self._last_world_hash = world_hash
            self._transition(LivenessState.GAME_HUNG, "client_deadlock_log")
            return self._build_snapshot(mono_now)

        has_prev_world = (
            self._last_world_sample is not None
            and self._last_world_sample.shape == world_sample.shape
        )

        if not has_prev_world:
            self._interval_sample = world_sample
            self._interval_start = mono_now
            self._last_world_sample = world_sample
            self._last_world_hash = world_hash
            self._last_world_changed_ratio = 0.0
            self._last_world_mean_diff = 0.0
            self._last_world_hash_changed = True
            self._last_live_world_mono = mono_now
            self._unchanged_world_since_mono = None
            if self._log.deadlock_active:
                self._needs_verified_recovery = True
                self._recovery_requires_motion = True
                self._transition(LivenessState.GAME_HUNG, "client_deadlock_log")
            elif self._needs_verified_recovery:
                if not is_stale_delivery and not self._log.deadlock_active and not self._recovery_requires_motion:
                    self._recovery_fresh_streak = 1
                    self._recovery_first_fresh_mono = mono_now
                self._transition(LivenessState.RECOVERING, "recovering_frames")
            else:
                self._transition(LivenessState.HEALTHY_IDLE, "idle")
            return self._build_snapshot(mono_now)

        abs_diff = np.abs(
            world_sample.astype(np.int16) - self._last_world_sample.astype(np.int16)
        )
        changed_ratio = float((abs_diff >= self.config.world_change_abs_diff).mean())
        mean_diff = float(abs_diff.mean())
        hash_changed = world_hash != self._last_world_hash
        self._last_world_changed_ratio = changed_ratio
        self._last_world_mean_diff = mean_diff
        self._last_world_hash_changed = hash_changed

        world_has_motion = (
            not is_stale_delivery
            and hash_changed
            and (
                changed_ratio >= self.config.world_motion_changed_ratio
                or mean_diff >= self.config.world_motion_mean_diff
            )
        )
        world_has_live_change = (
            not is_stale_delivery
            and hash_changed
            and (
                changed_ratio >= self.config.world_idle_changed_ratio
                or mean_diff >= self.config.world_idle_mean_diff
            )
        )

        if not is_stale_delivery:
            if mono_now - self._interval_start >= min(1., self.config.frozen_screen_sec / 2.):
                prior = self._interval_sample
                if (prior is not None and prior.shape == world_sample.shape and hash_changed
                        and not self._log.deadlock_active and self._os_probe_result.os_hung is False):
                    diff = np.abs(world_sample.astype(np.int16) - prior.astype(np.int16))
                    if (diff >= self.config.world_change_abs_diff).mean() >= self.config.world_motion_changed_ratio:
                        world_has_motion = True
                self._interval_sample = world_sample
                self._interval_start = mono_now
            self._last_world_sample = world_sample
            self._last_world_hash = world_hash

        if world_has_motion:
            self._counters["frames_moving"] += 1
            self._last_motion_mono = mono_now
            self._last_live_world_mono = mono_now
            self._unchanged_world_since_mono = None
        elif world_has_live_change:
            self._last_live_world_mono = mono_now
            self._unchanged_world_since_mono = None
        else:
            self._counters["frames_unchanged_world"] += 1
            if self._unchanged_world_since_mono is None:
                self._unchanged_world_since_mono = (
                    self._last_live_world_mono
                    if self._last_live_world_mono is not None
                    else mono_now
                )

        unchanged_sec = (
            max(0.0, mono_now - self._unchanged_world_since_mono)
            if self._unchanged_world_since_mono is not None
            else 0.0
        )

        if self._needs_verified_recovery:
            return self._step_recovery(
                mono_now,
                world_hash=world_hash,
                world_has_motion=world_has_motion,
                is_stale_delivery=is_stale_delivery,
                unchanged_sec=unchanged_sec,
            )

        if unchanged_sec + _FLOAT_EPS >= self.config.frozen_screen_sec:
            if not id_advanced and capture_id is not None:
                self._needs_verified_recovery = True
                self._recovery_requires_motion = True
                self._reset_recovery_motion()
                self._transition(LivenessState.FROZEN_SCREEN, "stale_capture_id")
                return self._build_snapshot(mono_now)
            if not time_advanced:
                self._needs_verified_recovery = True
                self._recovery_requires_motion = True
                self._reset_recovery_motion()
                self._transition(LivenessState.FROZEN_SCREEN, "stale_capture_time")
                return self._build_snapshot(mono_now)

        if world_has_motion:
            self._transition(LivenessState.HEALTHY, "ok")
        elif (
            self._last_motion_mono is not None
            and (mono_now - self._last_motion_mono) < self.config.idle_after_sec
            and unchanged_sec < self.config.idle_after_sec
        ):
            self._transition(LivenessState.HEALTHY, "ok")
        else:
            self._transition(LivenessState.HEALTHY_IDLE, "idle")
        return self._build_snapshot(mono_now)

    def _step_recovery(
        self,
        mono_now: float,
        *,
        world_hash: bytes,
        world_has_motion: bool,
        is_stale_delivery: bool,
        unchanged_sec: float,
    ) -> LivenessSnapshot:
        req_frames, req_span, req_os = self._required_recovery_bars()

        if is_stale_delivery:
            self._recovery_requires_motion = True
            self._reset_recovery_motion()
            if self._log.deadlock_active:
                self._transition(LivenessState.GAME_HUNG, "client_deadlock_log")
            else:
                self._transition(LivenessState.FROZEN_SCREEN, "stale_capture_time")
            return self._build_snapshot(mono_now)

        if not self._recovery_requires_motion and not self._log.deadlock_active:
            self._recovery_fresh_streak += 1
            if self._recovery_first_fresh_mono is None:
                self._recovery_first_fresh_mono = mono_now

        if world_has_motion:
            if world_hash not in self._recovery_world_hashes:
                if len(self._recovery_world_hashes) >= _MAX_RECOVERY_HASHES:
                    self._recovery_world_hashes.clear()
                self._recovery_world_hashes.add(world_hash)
                self._recovery_moving_streak += 1
                if self._recovery_first_moving_mono is None:
                    self._recovery_first_moving_mono = mono_now
        elif unchanged_sec + _FLOAT_EPS >= self.config.frozen_screen_sec:
            if self._log.deadlock_active:
                self._reset_recovery_motion()
                self._transition(LivenessState.GAME_HUNG, "client_deadlock_log")
                return self._build_snapshot(mono_now)
            if is_stale_delivery:
                self._reset_recovery_motion()
                self._transition(LivenessState.FROZEN_SCREEN, "stale_capture_time")
                return self._build_snapshot(mono_now)

        span_sec = (
            max(0.0, mono_now - self._recovery_first_moving_mono)
            if self._recovery_first_moving_mono is not None
            else 0.0
        )
        fresh_span_sec = (
            max(0.0, mono_now - self._recovery_first_fresh_mono)
            if self._recovery_first_fresh_mono is not None
            else 0.0
        )
        motion_ready = (
            self._recovery_moving_streak >= req_frames
            and span_sec + _FLOAT_EPS >= req_span
            and self._recovery_os_ok_streak >= req_os
            and self._os_probe_result.os_hung is False
        )
        fresh_ready = (
            not self._recovery_requires_motion
            and not self._log.deadlock_active
            and self._recovery_fresh_streak >= req_frames
            and fresh_span_sec + _FLOAT_EPS >= req_span
            and self._recovery_os_ok_streak >= req_os
            and self._os_probe_result.os_hung is False
        )

        if motion_ready or fresh_ready:
            if self._log.deadlock_active:
                self._log.clear_deadlock_by_independent_proof()
            self._needs_verified_recovery = False
            self._recovery_requires_motion = False
            self._reset_recovery_all()
            self._counters["recoveries_completed"] += 1
            if world_has_motion:
                self._transition(LivenessState.HEALTHY, "ok")
            else:
                self._transition(LivenessState.HEALTHY_IDLE, "idle")
            return self._build_snapshot(mono_now)

        if self._log.deadlock_active:
            if self._recovery_moving_streak > 0:
                self._transition(LivenessState.RECOVERING, "recovering_deadlock")
            else:
                self._transition(LivenessState.GAME_HUNG, "client_deadlock_log")
        elif (
            self._recovery_moving_streak > 0
            or self._state == LivenessState.RECOVERING
            or (
                not self._recovery_requires_motion
                and (self._recovery_fresh_streak > 0 or self._state == LivenessState.NO_FRAME)
            )
        ):
            reason = (
                "recovering_os"
                if self._recovery_os_ok_streak < req_os
                else "recovering_frames"
            )
            self._transition(LivenessState.RECOVERING, reason)
        return self._build_snapshot(mono_now)

    def snapshot(self, *, now: float | None = None) -> LivenessSnapshot:
        """Return the current liveness snapshot without performing I/O or OS probes."""
        mono_now = self._mono_now(now)
        return self._build_snapshot(mono_now)

    def _build_snapshot(self, mono_now: float) -> LivenessSnapshot:
        allow_play = self._state in HEALTHY_STATES
        invalid_reason = self._target_invalid_reason()
        safe_for_window_calls = (
            invalid_reason is None
            and self._os_probe_result.os_hung is False
            and not self._log.deadlock_active
            and self._state != LivenessState.GAME_HUNG
        )
        req_frames, _, _ = self._required_recovery_bars()
        unchanged_sec = (
            max(0.0, mono_now - self._unchanged_world_since_mono)
            if self._unchanged_world_since_mono is not None
            else 0.0
        )
        frame_age_sec = (
            max(0.0, mono_now - self._last_fresh_frame_mono)
            if self._last_fresh_frame_mono is not None
            else None
        )
        span_start = (
            self._recovery_first_moving_mono
            if self._recovery_requires_motion
            else (self._recovery_first_moving_mono or self._recovery_first_fresh_mono)
        )
        recovery_span_sec = (
            max(0.0, mono_now - span_start)
            if span_start is not None
            else 0.0
        )
        evidence: dict[str, Any] = {
            "os_hung": self._os_probe_result.os_hung,
            "hwnd_verified": self._os_probe_result.hwnd_verified,
            "pid_verified": self._os_probe_result.pid_verified,
            "deadlock_log_active": self._log.deadlock_active,
            "deadlock_timeout_ms": self._log.deadlock_timeout_ms,
            "deadlock_recovery_proof": self._log.recovery_proof,
            "log_status": self._log.status,
            "frame_age_sec": round(frame_age_sec, 3) if frame_age_sec is not None else None,
            "unchanged_world_sec": round(unchanged_sec, 3),
            "world_changed_ratio": round(self._last_world_changed_ratio, 4),
            "world_mean_diff": round(self._last_world_mean_diff, 3),
            "world_hash_changed": self._last_world_hash_changed,
            "capture_id_advanced": self._last_capture_id_advanced,
            "capture_time_advanced": self._last_capture_time_advanced,
            "recovery_moving_streak": self._recovery_moving_streak,
            "recovery_moving_required": req_frames if self._needs_verified_recovery else 0,
            "recovery_fresh_streak": self._recovery_fresh_streak,
            "recovery_requires_motion": self._recovery_requires_motion,
            "recovery_os_ok_streak": self._recovery_os_ok_streak,
            "recovery_span_sec": round(recovery_span_sec, 3),
        }
        counters = dict(self._counters)
        counters["log_polls"] = self._log.polls
        counters["log_rollovers"] = self._log.rollovers
        counters["deadlock_events"] = self._log.deadlock_events
        counters["deadlock_recoveries"] = self._log.deadlock_recoveries
        counters["log_other_pid_ignored"] = self._log.other_pid_ignored
        counters["log_stale_ignored"] = self._log.stale_ignored
        return LivenessSnapshot(
            state=self._state,
            allow_play=allow_play,
            blocked=not allow_play,
            safe_for_window_calls=safe_for_window_calls,
            reason_code=self._reason_code,
            evidence=evidence,
            counters=counters,
            observed_mono=mono_now,
        )
