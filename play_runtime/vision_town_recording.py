"""Local offline town, hideout, and waypoint navigation demo recorder.

Passive observer only: never synthesizes game input or starts the game/app.
All frames passed to ``observe`` are expected to be already masked 960x576 BGR
images from a caller that enforces window focus and screen safety.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass
from datetime import datetime
import json
import math
from pathlib import Path
import re
import threading
import time
from typing import Any, Optional
import uuid

import cv2
import numpy as np

import log_watcher
from ui_header_detector import detect_ui_headers

from . import panels, poe2_quest_goal_matcher as goals, story_travel


SCHEMA_VERSION = 1
TOWN_RECORDINGS_DIRNAME = "town_recordings"
TOWN_GOAL_FILENAME = "town_goal.json"
MAX_GOAL_AGE_SECONDS = 45.0
MAX_GOAL_FILE_BYTES = 64 * 1024
MAX_TRANSITION_WAIT_SECONDS = 45.0
MAX_WAYPOINT_OPEN_AGE_SECONDS = 120.0
LOG_TS_PAST_TOLERANCE_MS = 2_000
LOG_TS_FUTURE_TOLERANCE_MS = 5_000
OCR_INLINE_WAIT_SECONDS = 0.015
JPEG_QUALITY = 82
IDLE_SUPPRESS_SECONDS = 60.0
DEDUP_FRAME_MAD_THRESHOLD = 1.0
DEDUP_FRAME_MAX_DIFF_THRESHOLD = 8
DEDUP_CURSOR_DELTA = 1e-4
_PLAYFIELD_Y0 = 96
_PLAYFIELD_Y1 = 450
_PLAYFIELD_X0 = 192
_PLAYFIELD_X1 = 960
LOG_DISCOVERY_RETRY_SECONDS = 2.0
LOG_INITIAL_TAIL_MAX_BYTES = 1024 * 1024
LOG_CHUNK_BYTES = 65536
LOG_POLL_MAX_READ_BYTES = 2 * 1024 * 1024

_VALID_CALLER_KINDS = frozenset({"town", "hideout", "field", "waypoint", "map", "transition"})
_PERMITTED_ACTION_RE = re.compile(
    r"^(?:move_(?:up|down|left|right)|mouse_(?:left|right|middle|x1|x2)|dodge|skill_(?:[1-9]|1[0-2]))$"
)
_HIDEOUT_KO_RE = re.compile(r"^[가-힣]{1,12}\s+은신처$")
_SCENE_LINE_RE = re.compile(
    r"^(?P<ts>\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2})"
    r"(?:\s+\d+\s+[0-9a-fA-F]+)?"
    r"\s+\[INFO\s+(?:Client|KakaoClient)\s+\d+\]"
    r"\s+\[SCENE\]\s+Set\s+Source\s+\[(?P<zone>[^\]]+)\]\s*$"
)
_SESSION_END_SCENES = frozenset(
    {"login", "title", "select", "characterselect", "character selection", "캐릭터 선택", "로그인"}
)
_NULL_SCENES = frozenset({"(null)", "null", "none"})
_WAYPOINT_EVIDENCE_ROIS = (
    (21, 42, 415, 546),
    (26, 39, 606, 619),
    (47, 59, 420, 540),
    (161, 172, 930, 941),
    (192, 203, 930, 941),
    (223, 234, 930, 941),
    (254, 265, 930, 941),
    (286, 297, 930, 941),
    (317, 328, 930, 941),
    (348, 359, 930, 941),
)


def _make_waypoint_evidence_mask() -> np.ndarray:
    mask = np.zeros((576, 960), dtype=bool)
    for y0, y1, x0, x1 in _WAYPOINT_EVIDENCE_ROIS:
        mask[y0:y1, x0:x1] = True
    mask.setflags(write=False)
    return mask


_WAYPOINT_EVIDENCE_MASK = _make_waypoint_evidence_mask()


@dataclass(frozen=True)
class WaypointEvidence:
    canvas: np.ndarray


def build_waypoint_evidence(
    frame: Any,
    visible_panels: Any,
) -> Optional[WaypointEvidence]:
    if not _is_valid_frame(frame):
        return None
    if not isinstance(visible_panels, (set, frozenset)):
        return None
    if frozenset(visible_panels) != frozenset({"waypoint"}):
        return None
    try:
        header_frame, close_pt = story_travel.map_header(frame)
        if header_frame is None or close_pt is None:
            return None
        if not panels.waypoint_layout(header_frame):
            return None
    except Exception:
        return None
    canvas = np.zeros((576, 960, 3), dtype=np.uint8)
    for y0, y1, x0, x1 in _WAYPOINT_EVIDENCE_ROIS:
        canvas[y0:y1, x0:x1] = header_frame[y0:y1, x0:x1]
    canvas.setflags(write=False)
    return WaypointEvidence(canvas=canvas)


def _find_log_path() -> Optional[Path]:
    """Resolve local KakaoClient/Client log via existing app path helpers."""
    path = goals.find_poe2_log_path()
    if path is not None:
        return Path(path)
    return log_watcher.find_poe2_log_file()


def _canonical_zone(raw: Any, *, allow_korean_hideout: bool = False) -> str:
    if not isinstance(raw, str):
        return ""
    text = raw.strip()
    if not text:
        return ""
    canon = story_travel.zone(text)
    if canon:
        return canon
    if allow_korean_hideout and _HIDEOUT_KO_RE.fullmatch(text):
        return story_travel.zone("은신처") or "은신처"
    return ""


def _is_town_or_hideout(canonical_zone: str) -> bool:
    if not canonical_zone:
        return False
    entry = story_travel.catalog().get(goals.normalize_ko_text(canonical_zone))
    if isinstance(entry, dict) and entry.get("is_town") is True:
        return True
    return canonical_zone == "은신처"


def _is_valid_frame(frame: Any) -> bool:
    return (
        isinstance(frame, np.ndarray)
        and frame.shape == (576, 960, 3)
        and frame.dtype == np.uint8
    )


def _is_valid_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _sanitize_actions(actions: Any) -> list[str]:
    if not isinstance(actions, (list, tuple, set, frozenset)):
        return []
    cleaned = {
        item
        for item in actions
        if type(item) is str and _PERMITTED_ACTION_RE.fullmatch(item) is not None
    }
    return sorted(cleaned)


def _sanitize_cursor(cursor: Any) -> Optional[list[float]]:
    if cursor is None:
        return None
    if not isinstance(cursor, (list, tuple)) or len(cursor) != 2:
        return None
    u, v = cursor
    if not (_is_valid_number(u) and _is_valid_number(v)):
        return None
    uf, vf = float(u), float(v)
    if not (0.0 <= uf <= 1.0 and 0.0 <= vf <= 1.0):
        return None
    return [round(uf, 6), round(vf, 6)]


def _cursor_to_map_point(cursor: Optional[list[float]]) -> Optional[tuple[int, int]]:
    if cursor is None:
        return None
    x = int(round(cursor[0] * 960.0))
    y = int(round(cursor[1] * 576.0))
    if not (24 <= x < 910 and 64 <= y < 470):
        return None
    if abs(x - 612) <= 18 and abs(y - 32) <= 18:
        return None
    return x, y


def _frame_signature(frame: np.ndarray) -> np.ndarray:
    crop = frame[_PLAYFIELD_Y0:_PLAYFIELD_Y1, _PLAYFIELD_X0:_PLAYFIELD_X1].copy()
    crop[240 - _PLAYFIELD_Y0 :, : 448 - _PLAYFIELD_X0] = 0
    crop[: 240 - _PLAYFIELD_Y0, 768 - _PLAYFIELD_X0 :] = 0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return cv2.resize(gray, (32, 15), interpolation=cv2.INTER_AREA)


def _parse_observed_at_seconds(raw: Any) -> Optional[float]:
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return None
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
        if dt.tzinfo is None:
            return None
        ts = dt.timestamp()
        return ts if math.isfinite(ts) else None
    if _is_valid_number(raw):
        val = float(raw)
        if val <= 0.0:
            return None
        return val / 1000.0 if val >= 1e12 else val
    return None


def _parse_log_ts_ms(ts_str: str) -> Optional[int]:
    try:
        dt = datetime.strptime(ts_str, "%Y/%m/%d %H:%M:%S")
        return int(round(dt.timestamp() * 1000.0))
    except (ValueError, OSError, OverflowError):
        return None


@dataclass(frozen=True)
class _SceneEvent:
    kind: str  # "zone" | "null" | "session_end" | "unverified" | "reset"
    zone: Optional[str]
    log_utc_ms: Optional[int]
    offset: int
    seq: int


@dataclass
class _WaypointOpenSnapshot:
    frame: np.ndarray
    t: float
    utc_ms: int
    zone: str
    cursor: Optional[list[float]]
    actions: list[str]
    quest_target: Optional[str]
    committed: bool = False


@dataclass
class _PendingOcrTask:
    future: Future
    generation: int
    open_snap: _WaypointOpenSnapshot
    select_frame: np.ndarray
    select_t: float
    select_utc_ms: int
    select_cursor: list[float]
    select_actions: list[str]
    select_quest_target: Optional[str]
    from_zone: str
    select_log_offset: int
    select_log_utc_ms: Optional[int]
    select_log_seq: int


@dataclass
class _PendingTransition:
    session_id: str
    from_zone: str
    target: str
    open_t: float
    select_t: float
    select_utc_ms: int
    select_log_offset: int
    select_log_utc_ms: Optional[int]
    select_log_seq: int


class _KakaoSceneLogTracker:
    """Tracks only verified Korean canonical zone names and timestamps from SCENE Set Source."""

    def __init__(self, explicit_log_path: Optional[Path] = None) -> None:
        self._explicit_path = Path(explicit_log_path) if explicit_log_path is not None else None
        self._resolved_path: Optional[Path] = self._explicit_path
        self._last_discover_at: float = -1e9
        self._initialized: bool = False
        self._ino: Optional[int] = None
        self._mtime_ns: Optional[int] = None
        self._offset: int = 0
        self._seq: int = 0
        self._current_zone: Optional[str] = None
        self._current_log_utc_ms: Optional[int] = None
        self._in_null_scene: bool = False
        self._events: deque[_SceneEvent] = deque(maxlen=32)

    @property
    def current_zone(self) -> Optional[str]:
        if self._in_null_scene:
            return None
        return self._current_zone

    @property
    def current_log_utc_ms(self) -> Optional[int]:
        if self._in_null_scene:
            return None
        return self._current_log_utc_ms

    @property
    def offset(self) -> int:
        return self._offset

    @property
    def seq(self) -> int:
        return self._seq

    def events_after(self, seq: int) -> list[_SceneEvent]:
        return [ev for ev in self._events if ev.seq > seq]

    def _resolve_path(self, now_mono: float) -> Optional[Path]:
        if self._explicit_path is not None:
            return self._explicit_path
        if self._resolved_path is not None and self._resolved_path.is_file():
            return self._resolved_path
        if now_mono - self._last_discover_at < LOG_DISCOVERY_RETRY_SECONDS:
            return self._resolved_path
        self._last_discover_at = now_mono
        try:
            self._resolved_path = _find_log_path()
        except Exception:
            self._resolved_path = None
        return self._resolved_path

    def _parse_scene_line(self, line: str) -> Optional[tuple[str, Optional[str], Optional[int]]]:
        m = _SCENE_LINE_RE.match(line.strip())
        if m is None:
            return None
        ts_ms = _parse_log_ts_ms(m.group("ts"))
        if ts_ms is None:
            return None
        raw_zone = m.group("zone").strip()
        low = raw_zone.lower()
        if low in _NULL_SCENES:
            return ("null", None, ts_ms)
        if low in _SESSION_END_SCENES:
            return ("session_end", None, ts_ms)
        canon = _canonical_zone(raw_zone, allow_korean_hideout=True)
        if canon:
            return ("zone", canon, ts_ms)
        return ("unverified", None, ts_ms)

    def _push_event(
        self,
        kind: str,
        zone: Optional[str],
        log_utc_ms: Optional[int],
        offset: int,
    ) -> None:
        self._seq += 1
        self._events.append(
            _SceneEvent(
                kind=kind,
                zone=zone,
                log_utc_ms=log_utc_ms,
                offset=offset,
                seq=self._seq,
            )
        )

    def _apply_parsed(self, parsed: tuple[str, Optional[str], Optional[int]], offset: int) -> bool:
        kind, zone_name, ts_ms = parsed
        if kind == "null":
            self._in_null_scene = True
            self._push_event("null", None, ts_ms, offset)
            return False
        if kind == "session_end":
            self._current_zone = None
            self._current_log_utc_ms = None
            self._in_null_scene = False
            self._push_event("session_end", None, ts_ms, offset)
            return True
        if kind == "zone" and zone_name:
            self._current_zone = zone_name
            self._current_log_utc_ms = ts_ms
            self._in_null_scene = False
            self._push_event("zone", zone_name, ts_ms, offset)
            return False
        self._current_zone = None
        self._current_log_utc_ms = None
        self._in_null_scene = False
        self._push_event("unverified", None, ts_ms, offset)
        return True

    def _read_initial(self, path: Path, st: Any) -> None:
        self._current_zone = None
        self._current_log_utc_ms = None
        self._in_null_scene = False
        size = int(st.st_size)
        complete_end = size
        latest_parsed: Optional[tuple[str, Optional[str], Optional[int]]] = None
        try:
            with path.open("rb") as fp:
                if size > 0:
                    fp.seek(max(0, size - 1))
                    if fp.read(1) != b"\n":
                        # Do not advance past a partial trailing line being written.
                        scan_from = max(0, size - LOG_CHUNK_BYTES)
                        fp.seek(scan_from)
                        tail_buf = fp.read(size - scan_from)
                        last_nl = tail_buf.rfind(b"\n")
                        complete_end = scan_from + last_nl + 1 if last_nl >= 0 else 0

                pos = complete_end
                bytes_scanned = 0
                carry = b""
                while pos > 0 and bytes_scanned < LOG_INITIAL_TAIL_MAX_BYTES:
                    chunk_len = min(pos, LOG_CHUNK_BYTES)
                    pos -= chunk_len
                    bytes_scanned += chunk_len
                    fp.seek(pos)
                    buf = fp.read(chunk_len) + carry
                    lines = buf.split(b"\n")
                    carry = lines.pop(0) if pos > 0 else b""
                    for raw_line in reversed(lines):
                        if b"[SCENE]" not in raw_line:
                            continue
                        parsed = self._parse_scene_line(
                            raw_line.decode("utf-8", errors="replace")
                        )
                        if parsed is not None:
                            latest_parsed = parsed
                            break
                    if latest_parsed is not None:
                        break
                if latest_parsed is None and carry and b"[SCENE]" in carry:
                    latest_parsed = self._parse_scene_line(
                        carry.decode("utf-8", errors="replace")
                    )
        except OSError:
            return

        self._ino = getattr(st, "st_ino", None)
        self._mtime_ns = getattr(st, "st_mtime_ns", None)
        self._offset = complete_end
        self._initialized = True
        if latest_parsed is not None:
            kind, zone_name, ts_ms = latest_parsed
            if kind == "zone" and zone_name:
                self._current_zone = zone_name
                self._current_log_utc_ms = ts_ms
                self._in_null_scene = False
            elif kind == "null":
                self._in_null_scene = True

    def poll(self, now_mono: float) -> bool:
        """Poll for new SCENE Set Source lines. Returns True if continuity was invalidated."""
        path = self._resolve_path(now_mono)
        if path is None:
            return False
        try:
            st = path.stat()
        except OSError:
            return False
        ino = getattr(st, "st_ino", None)
        mtime_ns = getattr(st, "st_mtime_ns", None)
        size = int(st.st_size)

        if not self._initialized:
            self._read_initial(path, st)
            return False

        if size < self._offset or (self._ino is not None and ino is not None and ino != self._ino):
            self._read_initial(path, st)
            self._push_event("reset", None, None, self._offset)
            return True

        if size == self._offset and mtime_ns == self._mtime_ns:
            return False

        read_start = self._offset
        if size - read_start > LOG_POLL_MAX_READ_BYTES:
            self._read_initial(path, st)
            self._push_event("reset", None, None, self._offset)
            return True

        try:
            with path.open("rb") as fp:
                fp.seek(read_start)
                chunk = fp.read(size - read_start)
        except OSError:
            return False

        last_nl = chunk.rfind(b"\n")
        if last_nl < 0:
            return False

        complete = chunk[: last_nl + 1]
        new_offset = read_start + len(complete)
        self._ino = ino
        self._mtime_ns = mtime_ns
        self._offset = new_offset

        invalidated = False
        line_pos = read_start
        for raw_line in complete.splitlines(keepends=True):
            line_pos += len(raw_line)
            if b"[SCENE]" not in raw_line:
                continue
            parsed = self._parse_scene_line(raw_line.decode("utf-8", errors="replace"))
            if parsed is not None:
                if self._apply_parsed(parsed, line_pos):
                    invalidated = True
        return invalidated


def _verify_waypoint_selection(
    frame: np.ndarray,
    point: tuple[int, int],
    from_zone: str,
    menu_frame: Optional[np.ndarray] = None,
) -> Optional[str]:
    """Isolated local OCR check called ONLY on an actual waypoint left-click selection."""
    try:
        if not story_travel.waypoint_menu(menu_frame if menu_frame is not None else frame):
            return None
        lines = story_travel.tooltip(frame, point)
        if not lines:
            return None
        dest = story_travel.label(lines, [])
        if not dest or dest == from_zone:
            return None
        canon = _canonical_zone(dest, allow_korean_hideout=False)
        if not canon or canon != dest:
            return None
        return canon
    except Exception:
        return None


class TownRecorder:
    """Offline human demo recorder for town/hideout/waypoint navigation."""

    accepts_waypoint_evidence = True
    accepts_active_tick = True

    def __init__(self, root: Path, *, log_path: Optional[Path] = None) -> None:
        self.root = Path(root)
        self._lock = threading.RLock()
        self._log = _KakaoSceneLogTracker(explicit_log_path=log_path)
        self._executor: Optional[ThreadPoolExecutor] = None
        self._closed: bool = False
        self._generation: int = 0

        self._last_t: Optional[float] = None
        self._prev_actions: set[str] = set()

        self._session_id: Optional[str] = None
        self._frame_seq: int = 0

        self._last_town_sig: Optional[np.ndarray] = None
        self._last_town_actions: Optional[list[str]] = None
        self._last_town_cursor: Optional[list[float]] = None
        self._last_town_activity_t: Optional[float] = None
        self._last_town_zone: Optional[str] = None

        self._pending_open: Optional[_WaypointOpenSnapshot] = None
        self._pending_ocr: Optional[_PendingOcrTask] = None
        self._pending_transition: Optional[_PendingTransition] = None

        self._goal_cache_key: Optional[tuple[int, int]] = None
        self._goal_cache_data: Optional[dict[str, Any]] = None

    def _drop_pending_locked(self, *, end_session: bool = True) -> None:
        self._generation += 1
        self._pending_open = None
        self._pending_ocr = None
        self._pending_transition = None
        self._prev_actions.clear()
        self._last_town_sig = None
        self._last_town_actions = None
        self._last_town_cursor = None
        self._last_town_activity_t = None
        self._last_town_zone = None
        if end_session:
            self._session_id = None
            self._frame_seq = 0

    def reset(self) -> None:
        """Drop pending navigation/transition state on unsafe focus or interruption."""
        with self._lock:
            self._drop_pending_locked(end_session=True)

    def close(self) -> None:
        """Release background OCR worker and drop pending state (idempotent)."""
        executor: Optional[ThreadPoolExecutor]
        with self._lock:
            self._closed = True
            self._drop_pending_locked(end_session=True)
            executor = self._executor
            self._executor = None
        if executor is not None:
            try:
                executor.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                executor.shutdown(wait=False)

    def _ensure_executor_locked(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="town-ocr")
        return self._executor

    def _ensure_session_locked(self) -> str:
        if self._session_id is None:
            self._session_id = uuid.uuid4().hex
            self._frame_seq = 0
        return self._session_id

    def _write_row_locked(
        self,
        *,
        frame: np.ndarray,
        t: float,
        utc_ms: int,
        zone: str,
        kind: str,
        actions: list[str],
        cursor: Optional[list[float]],
        target: Optional[str],
        quest_target: Optional[str],
        extra: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        session_id = self._ensure_session_locked()
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            raise OSError("JPEG encoding failed")
        next_seq = self._frame_seq + 1
        rel_frame = f"frames/{next_seq:08d}.jpg"
        session_dir = self.root / TOWN_RECORDINGS_DIRNAME / session_id
        frames_dir = session_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        (session_dir / rel_frame).write_bytes(encoded.tobytes())

        row: dict[str, Any] = {
            "version": SCHEMA_VERSION,
            "session_id": session_id,
            "t": float(t),
            "utc_ms": int(utc_ms),
            "zone": zone,
            "kind": kind,
            "frame": rel_frame,
            "actions": list(actions),
            "cursor": cursor,
            "target": target,
            "quest_target": quest_target,
        }
        if extra:
            row.update(extra)
        with (session_dir / "manifest.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._frame_seq = next_seq
        return row

    def _read_verified_quest_target_locked(self, zone: str, now_utc_ms: int) -> Optional[str]:
        if not zone:
            return None
        goal_path = self.root / TOWN_GOAL_FILENAME
        try:
            if goal_path.is_symlink() or not goal_path.is_file():
                self._goal_cache_key = None
                self._goal_cache_data = None
                return None
            st = goal_path.stat()
            if st.st_size <= 0 or st.st_size > MAX_GOAL_FILE_BYTES:
                return None
            key = (int(st.st_mtime_ns), int(st.st_size))
            if key != self._goal_cache_key:
                parsed = json.loads(goal_path.read_text(encoding="utf-8"))
                self._goal_cache_key = key
                self._goal_cache_data = parsed if isinstance(parsed, dict) else None
            data = self._goal_cache_data
        except (OSError, ValueError, UnicodeError):
            return None

        if not isinstance(data, dict):
            return None
        if type(data.get("version")) is not int or data["version"] != SCHEMA_VERSION:
            return None
        goal_zone = _canonical_zone(data.get("zone"), allow_korean_hideout=True)
        if not goal_zone or goal_zone != zone:
            return None
        obs_sec = _parse_observed_at_seconds(data.get("observed_at"))
        if obs_sec is None:
            return None
        age = (now_utc_ms / 1000.0) - obs_sec
        if not (0.0 <= age <= MAX_GOAL_AGE_SECONDS):
            return None
        qt = _canonical_zone(data.get("quest_target"), allow_korean_hideout=False)
        return qt or None

    def _visible_panels_safe(self, frame: np.ndarray) -> Optional[set[str]]:
        try:
            headers = detect_ui_headers(frame)
            return set(getattr(headers, "visible_panels", ()) or ())
        except Exception:
            return None

    def _waypoint_layout_safe(self, frame: np.ndarray) -> bool:
        try:
            return bool(panels.waypoint_layout(frame))
        except Exception:
            return False

    def _harvest_pending_ocr_locked(self, *, wait_sec: float = 0.0) -> Optional[str]:
        task = self._pending_ocr
        if task is None:
            return None
        if task.generation != self._generation:
            self._pending_ocr = None
            return None
        if not task.future.done():
            if wait_sec <= 0.0:
                return None
            try:
                dest = task.future.result(timeout=wait_sec)
            except FutureTimeout:
                return None
            except Exception:
                self._pending_ocr = None
                return None
        else:
            try:
                dest = task.future.result()
            except Exception:
                self._pending_ocr = None
                return None

        self._pending_ocr = None
        if task.generation != self._generation or not dest:
            return None

        snap = task.open_snap
        try:
            if not snap.committed:
                self._write_row_locked(
                    frame=snap.frame,
                    t=snap.t,
                    utc_ms=snap.utc_ms,
                    zone=snap.zone,
                    kind="waypoint_open",
                    actions=snap.actions,
                    cursor=snap.cursor,
                    target=None,
                    quest_target=snap.quest_target,
                )
                snap.committed = True
            sel_row = self._write_row_locked(
                frame=task.select_frame,
                t=task.select_t,
                utc_ms=task.select_utc_ms,
                zone=task.from_zone,
                kind="waypoint_select",
                actions=task.select_actions,
                cursor=task.select_cursor,
                target=dest,
                quest_target=task.select_quest_target,
            )
        except OSError:
            return None

        self._pending_transition = _PendingTransition(
            session_id=sel_row["session_id"],
            from_zone=task.from_zone,
            target=dest,
            open_t=snap.t,
            select_t=task.select_t,
            select_utc_ms=task.select_utc_ms,
            select_log_offset=task.select_log_offset,
            select_log_utc_ms=task.select_log_utc_ms,
            select_log_seq=task.select_log_seq,
        )
        return dest

    def _is_duplicate_town_frame_locked(
        self,
        sig: np.ndarray,
        actions: list[str],
        cursor: Optional[list[float]],
    ) -> bool:
        if self._last_town_sig is None or self._last_town_actions != actions:
            return False
        if (self._last_town_cursor is None) != (cursor is None):
            return False
        if cursor is not None and self._last_town_cursor is not None:
            if (
                abs(cursor[0] - self._last_town_cursor[0]) >= DEDUP_CURSOR_DELTA
                or abs(cursor[1] - self._last_town_cursor[1]) >= DEDUP_CURSOR_DELTA
            ):
                return False
        diff = np.abs(sig.astype(np.int16) - self._last_town_sig.astype(np.int16))
        mad = float(np.mean(diff))
        max_diff = int(np.max(diff))
        return mad < DEDUP_FRAME_MAD_THRESHOLD and max_diff < DEDUP_FRAME_MAX_DIFF_THRESHOLD

    def _check_log_transition_locked(
        self,
        pending: _PendingTransition,
        now_t: float,
        now_utc_ms: int,
    ) -> tuple[str, Optional[int]]:
        """Return ('matched', log_utc_ms) | ('pending', None) | ('invalid', None)."""
        if not (pending.open_t < pending.select_t < now_t):
            return "invalid", None
        if now_t - pending.select_t > MAX_TRANSITION_WAIT_SECONDS:
            return "invalid", None
        if self._session_id != pending.session_id:
            return "invalid", None

        events = self._log.events_after(pending.select_log_seq)
        matched_log_ms: Optional[int] = None
        for ev in events:
            if ev.kind == "null":
                continue
            if ev.kind in ("session_end", "unverified", "reset"):
                return "invalid", None
            if ev.kind == "zone":
                if ev.zone != pending.target:
                    return "invalid", None
                if ev.offset <= pending.select_log_offset:
                    return "invalid", None
                if ev.log_utc_ms is None:
                    return "invalid", None
                if ev.log_utc_ms < pending.select_utc_ms - LOG_TS_PAST_TOLERANCE_MS:
                    return "invalid", None
                if ev.log_utc_ms > now_utc_ms + LOG_TS_FUTURE_TOLERANCE_MS:
                    return "invalid", None
                if (
                    pending.select_log_utc_ms is not None
                    and ev.log_utc_ms < pending.select_log_utc_ms
                ):
                    return "invalid", None
                matched_log_ms = ev.log_utc_ms

        if matched_log_ms is not None and self._log.current_zone == pending.target:
            return "matched", matched_log_ms
        return "pending", None

    def _validate_waypoint_evidence_locked(
        self,
        evidence: Any,
    ) -> tuple[bool, Optional[np.ndarray]]:
        if evidence is None:
            return True, None
        if not isinstance(evidence, WaypointEvidence):
            return False, None
        canvas = evidence.canvas
        if not _is_valid_frame(canvas):
            return False, None
        if canvas[~_WAYPOINT_EVIDENCE_MASK].any():
            return False, None
        try:
            _, close_pt = story_travel.map_header(canvas)
        except Exception:
            return False, None
        if close_pt != (612, 32):
            return False, None
        if not self._waypoint_layout_safe(canvas):
            return False, None
        ev_visible = self._visible_panels_safe(canvas)
        if ev_visible is None or (ev_visible - {"waypoint"}):
            return False, None
        return True, canvas

    def observe(
        self,
        frame: Any,
        t: Any,
        kind: Any,
        actions: Any,
        cursor: Any,
        *,
        utc_ms: Any = None,
        waypoint_evidence: Any = None,
        active_tick: Any = False,
    ) -> dict[str, Any]:
        """Observe one safe, masked game frame and return verified zone/goal metadata or {}."""
        with self._lock:
            if self._closed:
                return {}
            if type(active_tick) is not bool:
                self._drop_pending_locked(end_session=True)
                return {}
            if not _is_valid_frame(frame) or not _is_valid_number(t) or float(t) < 0.0:
                self._drop_pending_locked(end_session=True)
                return {}
            t_val = float(t)
            if self._last_t is not None and t_val < self._last_t:
                self._drop_pending_locked(end_session=True)
                return {}
            if utc_ms is None:
                now_utc_ms = int(time.time() * 1000)
            else:
                if not _is_valid_number(utc_ms) or float(utc_ms) <= 0.0:
                    self._drop_pending_locked(end_session=True)
                    return {}
                now_utc_ms = int(utc_ms)

            self._last_t = t_val

            norm_kind = kind.strip().lower() if isinstance(kind, str) else ""
            if norm_kind not in _VALID_CALLER_KINDS:
                self._drop_pending_locked(end_session=True)
                return {}
            if norm_kind != "waypoint" and waypoint_evidence is not None:
                self._drop_pending_locked(end_session=True)
                return {}

            clean_actions = _sanitize_actions(actions)
            clean_cursor = _sanitize_cursor(cursor)
            prev_actions = set(self._prev_actions)
            self._prev_actions = set(clean_actions)

            log_invalidated = self._log.poll(t_val)
            if log_invalidated:
                self._drop_pending_locked(end_session=True)
                return {}

            self._harvest_pending_ocr_locked(wait_sec=0.0)

            current_zone = self._log.current_zone

            if norm_kind == "map":
                self._drop_pending_locked(end_session=True)
                return {}

            if norm_kind == "transition":
                if self._pending_transition is not None:
                    status, _ = self._check_log_transition_locked(
                        self._pending_transition, t_val, now_utc_ms
                    )
                    if status == "invalid":
                        self._pending_transition = None
                return {}

            visible = self._visible_panels_safe(frame)
            if visible is None:
                self._drop_pending_locked(end_session=True)
                return {}

            if norm_kind in ("town", "hideout"):
                return self._handle_town_locked(
                    frame=frame,
                    t=t_val,
                    utc_ms=now_utc_ms,
                    caller_kind=norm_kind,
                    actions=clean_actions,
                    prev_actions=prev_actions,
                    cursor=clean_cursor,
                    visible=visible,
                    current_zone=current_zone,
                    active_tick=active_tick,
                )

            if norm_kind == "waypoint":
                return self._handle_waypoint_locked(
                    frame=frame,
                    t=t_val,
                    utc_ms=now_utc_ms,
                    actions=clean_actions,
                    prev_actions=prev_actions,
                    cursor=clean_cursor,
                    visible=visible,
                    current_zone=current_zone,
                    waypoint_evidence=waypoint_evidence,
                    active_tick=active_tick,
                )

            return self._handle_field_locked(
                frame=frame,
                t=t_val,
                utc_ms=now_utc_ms,
                cursor=clean_cursor,
                visible=visible,
                current_zone=current_zone,
            )

    def _handle_town_locked(
        self,
        *,
        frame: np.ndarray,
        t: float,
        utc_ms: int,
        caller_kind: str,
        actions: list[str],
        prev_actions: set[str],
        cursor: Optional[list[float]],
        visible: set[str],
        current_zone: Optional[str],
        active_tick: bool = False,
    ) -> dict[str, Any]:
        if visible or self._waypoint_layout_safe(frame):
            self._drop_pending_locked(end_session=True)
            return {}
        if not current_zone or not _is_town_or_hideout(current_zone):
            self._drop_pending_locked(end_session=True)
            return {}
        if caller_kind == "hideout" and current_zone != "은신처":
            self._drop_pending_locked(end_session=True)
            return {}

        self._pending_open = None
        if actions:
            if self._pending_ocr is not None or self._pending_transition is not None:
                self._generation += 1
                self._pending_ocr = None
                self._pending_transition = None

        quest_target = self._read_verified_quest_target_locked(current_zone, utc_ms)
        meta = {"zone": current_zone, "target": None, "quest_target": quest_target}

        if not actions:
            if active_tick:
                self._last_town_activity_t = t
            return meta

        sig = _frame_signature(frame)
        action_changed = set(actions) != prev_actions
        zone_changed = self._last_town_zone != current_zone
        is_duplicate = (
            not action_changed
            and not zone_changed
            and not active_tick
            and self._is_duplicate_town_frame_locked(sig, actions, cursor)
        )
        if is_duplicate:
            idle_elapsed = 0.0 if self._last_town_activity_t is None else (t - self._last_town_activity_t)
            if idle_elapsed >= IDLE_SUPPRESS_SECONDS:
                return meta

        try:
            self._write_row_locked(
                frame=frame,
                t=t,
                utc_ms=utc_ms,
                zone=current_zone,
                kind="town_move",
                actions=actions,
                cursor=cursor,
                target=None,
                quest_target=quest_target,
            )
            if not is_duplicate:
                self._last_town_sig = sig
                self._last_town_actions = list(actions)
                self._last_town_cursor = list(cursor) if cursor is not None else None
                self._last_town_zone = current_zone
                self._last_town_activity_t = t
        except OSError:
            pass
        return meta

    def _handle_waypoint_locked(
        self,
        *,
        frame: np.ndarray,
        t: float,
        utc_ms: int,
        actions: list[str],
        prev_actions: set[str],
        cursor: Optional[list[float]],
        visible: set[str],
        current_zone: Optional[str],
        waypoint_evidence: Any = None,
        active_tick: bool = False,
    ) -> dict[str, Any]:
        ev_ok, ev_canvas = self._validate_waypoint_evidence_locked(waypoint_evidence)
        if not ev_ok:
            self._drop_pending_locked(end_session=True)
            return {}
        if visible - {"waypoint"}:
            self._drop_pending_locked(end_session=True)
            return {}
        if ev_canvas is None and not ("waypoint" in visible or self._waypoint_layout_safe(frame)):
            self._drop_pending_locked(end_session=True)
            return {}
        if not current_zone or not _is_town_or_hideout(current_zone):
            self._drop_pending_locked(end_session=True)
            return {}

        if active_tick:
            self._last_town_activity_t = t

        quest_target = self._read_verified_quest_target_locked(current_zone, utc_ms)

        if self._pending_open is not None:
            if (
                self._pending_open.zone != current_zone
                or t - self._pending_open.t > MAX_WAYPOINT_OPEN_AGE_SECONDS
            ):
                self._pending_open = None

        left_now = "mouse_left" in actions
        fresh_left_click = left_now and ("mouse_left" not in prev_actions)

        if self._pending_open is None:
            if not left_now:
                self._pending_open = _WaypointOpenSnapshot(
                    frame=frame.copy(),
                    t=t,
                    utc_ms=utc_ms,
                    zone=current_zone,
                    cursor=cursor,
                    actions=list(actions),
                    quest_target=quest_target,
                )
            return {"zone": current_zone, "target": None, "quest_target": quest_target}

        if (
            fresh_left_click
            and t > self._pending_open.t
            and not self._pending_open.committed
            and self._pending_transition is None
        ):
            point = _cursor_to_map_point(cursor)
            if point is not None and cursor is not None and self._pending_ocr is None:
                snap = self._pending_open
                select_frame = frame.copy()
                menu_frame = ev_canvas.copy() if ev_canvas is not None else None
                gen = self._generation
                executor = self._ensure_executor_locked()
                fut = executor.submit(
                    _verify_waypoint_selection,
                    select_frame,
                    point,
                    current_zone,
                    menu_frame,
                )
                self._pending_ocr = _PendingOcrTask(
                    future=fut,
                    generation=gen,
                    open_snap=snap,
                    select_frame=select_frame,
                    select_t=t,
                    select_utc_ms=utc_ms,
                    select_cursor=list(cursor),
                    select_actions=list(actions),
                    select_quest_target=quest_target,
                    from_zone=current_zone,
                    select_log_offset=self._log.offset,
                    select_log_utc_ms=self._log.current_log_utc_ms,
                    select_log_seq=self._log.seq,
                )
                dest = self._harvest_pending_ocr_locked(wait_sec=OCR_INLINE_WAIT_SECONDS)
                if dest:
                    return {
                        "zone": current_zone,
                        "target": dest,
                        "quest_target": quest_target,
                    }

        return {"zone": current_zone, "target": None, "quest_target": quest_target}

    def _handle_field_locked(
        self,
        *,
        frame: np.ndarray,
        t: float,
        utc_ms: int,
        cursor: Optional[list[float]],
        visible: set[str],
        current_zone: Optional[str],
    ) -> dict[str, Any]:
        # Any open UI panel or waypoint layout disqualifies a live destination field frame.
        if visible or self._waypoint_layout_safe(frame):
            self._drop_pending_locked(end_session=True)
            return {}

        # Discard any unclicked buffered waypoint_open on field frames.
        self._pending_open = None

        # If an OCR task just finished in background, harvest before checking transition.
        if self._pending_ocr is not None:
            self._harvest_pending_ocr_locked(wait_sec=OCR_INLINE_WAIT_SECONDS)

        pending = self._pending_transition
        if pending is not None:
            status, log_utc_ms = self._check_log_transition_locked(pending, t, utc_ms)
            if status == "invalid":
                self._pending_transition = None
                self._session_id = None
                self._frame_seq = 0
            elif (
                status == "matched"
                and log_utc_ms is not None
                and current_zone == pending.target
                and not _is_town_or_hideout(pending.target)
            ):
                dest = pending.target
                quest_target = self._read_verified_quest_target_locked(dest, utc_ms)
                try:
                    self._write_row_locked(
                        frame=frame,
                        t=t,
                        utc_ms=utc_ms,
                        zone=dest,
                        kind="area_transition",
                        actions=[],
                        cursor=cursor,
                        target=dest,
                        quest_target=quest_target,
                        extra={
                            "from_zone": pending.from_zone,
                            "open_t": float(pending.open_t),
                            "select_t": float(pending.select_t),
                            "verified": True,
                            "log_utc_ms": int(log_utc_ms),
                        },
                    )
                except OSError:
                    pass
                self._pending_transition = None
                self._session_id = None
                self._frame_seq = 0
                return {"zone": dest, "target": dest, "quest_target": quest_target}

        if not current_zone:
            return {}
        quest_target = self._read_verified_quest_target_locked(current_zone, utc_ms)
        return {"zone": current_zone, "target": None, "quest_target": quest_target}
