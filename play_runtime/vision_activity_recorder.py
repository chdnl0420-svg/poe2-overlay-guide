"""Offline local demonstration activity recorder with strict privacy masking."""
from __future__ import annotations

from dataclasses import dataclass
import inspect
import json
import math
from pathlib import Path
import time
import uuid

import cv2
import numpy as np


SCHEMA_VERSION = 1
FRAME_HEIGHT = 576
FRAME_WIDTH = 960
FRAME_CHANNELS = 3

ALLOWED_KINDS = frozenset({
    "inventory",
    "stash",
    "vendor",
    "passive",
    "skill",
    "quest",
    "map",
    "death",
    "transition",
    "field",
    "town",
    "hideout",
    "waypoint",
    "observation",
})

ALLOWED_ACTIONS = frozenset({
    "move_up",
    "move_down",
    "move_left",
    "move_right",
    "skill_1",
    "skill_2",
    "skill_3",
    "skill_4",
    "skill_5",
    "skill_6",
    "skill_7",
    "skill_8",
    "dodge",
    "mouse_left",
    "mouse_right",
    "mouse_middle",
    "mouse_x1",
    "mouse_x2",
    "ctrl",
    "shift",
    "alt",
    "tab",
    "flask_1",
    "flask_2",
    "flask_3",
    "flask_4",
    "flask_5",
    "inventory_toggle",
    "portal",
})

FORBIDDEN_PANELS = frozenset({
    "options",
    "settings",
    "social",
    "trade",
    "chat",
    "account",
    "auth",
    "login",
    "guild",
    "guild_stash",
    "party",
    "friends",
    "whisper",
    "challenges",
    "shop",
    "mtx",
})

_ALLOWED_DETECTED_PANELS = {
    "field": frozenset(),
    "town": frozenset(),
    "hideout": frozenset(),
    "death": frozenset(),
    "transition": frozenset(),
    "observation": frozenset(),
    "inventory": frozenset({"inventory"}),
    "stash": frozenset({"stash", "inventory"}),
    "vendor": frozenset({"inventory"}),
    "passive": frozenset({"passive", "passive_refund"}),
    "skill": frozenset({
        "skills",
        "gem_cutting",
        "gem_cutting_skill",
        "gem_cutting_support",
        "gem_cutting_spirit",
        "inventory",
    }),
    "quest": frozenset({"world", "waypoint"}),
    "map": frozenset({"world", "waypoint"}),
    "waypoint": frozenset({"waypoint", "world"}),
}

_PAUSE_MENU_CHECK_KINDS = frozenset({
    "field",
    "town",
    "hideout",
    "observation",
    "inventory",
    "stash",
    "vendor",
})

_UI_KINDS = frozenset({
    "inventory",
    "stash",
    "vendor",
    "passive",
    "skill",
    "quest",
    "map",
    "waypoint",
})

_TOOLTIP_GUARD_KINDS = frozenset({
    "town",
    "hideout",
    "inventory",
    "stash",
    "vendor",
    "passive",
    "skill",
    "quest",
    "map",
    "waypoint",
})

_KIND_ALLOWLIST_ROIS = {
    "field": ((96, 240, 192, 800), (240, 576, 448, 960)),
    "town": ((96, 240, 192, 800), (240, 576, 448, 960)),
    "hideout": ((96, 240, 192, 800), (240, 576, 448, 960)),
    "observation": ((96, 240, 192, 800), (240, 576, 448, 960)),
    "death": ((96, 240, 192, 800), (240, 576, 448, 960)),
    "transition": ((96, 240, 192, 800), (240, 512, 448, 928)),
    "inventory": ((96, 240, 448, 800), (240, 560, 448, 960)),
    "stash": ((96, 240, 192, 800), (240, 560, 448, 960)),
    "vendor": ((96, 240, 192, 800), (240, 560, 448, 960)),
    "passive": ((96, 240, 192, 800), (240, 560, 448, 960)),
    "skill": ((96, 240, 192, 800), (240, 560, 448, 960)),
    "quest": ((96, 240, 192, 800), (240, 560, 448, 960)),
    "map": ((96, 240, 192, 800), (240, 560, 448, 960)),
    "waypoint": ((96, 240, 192, 800), (240, 560, 448, 960)),
}

_UNVERIFIED_META_TOKENS = frozenset({
    "unknown",
    "none",
    "null",
    "n/a",
    "na",
    "?",
    "unverified",
    "undefined",
})

_ACTIVITY_ORDER = ("action", "cursor", "scene", "context")
IDLE_SUPPRESS_SECONDS = 60.0
_PLAYFIELD_Y0 = 96
_PLAYFIELD_Y1 = 450
_PLAYFIELD_X0 = 192
_PLAYFIELD_X1 = 960
_THUMB_SIZE = (64, 30)
_JPEG_QUALITY = 82
_CURSOR_MOVE_THRESHOLD = 1e-4
_MICRO_DUPLICATE_SEC = 0.04
_BEFORE_CONTEXT_MAX_AGE_SEC = 0.50
_BEFORE_CONTEXT_MIN_GAP_SEC = 0.08
_SCENE_MEAN_DIFF = 4.0
_SCENE_CHANGED_FRAC = 0.015
_SCENE_PEAK_DIFF = 35
_SCENE_LOCAL_FRAC = 0.008
_HELD_VISUAL_FRAC = 0.004
_MAX_META_LEN = 120


@dataclass(slots=True)
class _BufferedCandidate:
    masked: np.ndarray
    t: float
    utc_ms: int
    kind: str
    actions: list[str]
    cursor: list[float] | None
    meta: tuple[str | None, str | None, str | None]
    thumb: np.ndarray


def _is_valid_frame(frame) -> bool:
    return (
        isinstance(frame, np.ndarray)
        and frame.ndim == 3
        and frame.shape == (FRAME_HEIGHT, FRAME_WIDTH, FRAME_CHANNELS)
        and frame.dtype == np.uint8
    )


def _validate_t(t) -> float | None:
    if type(t) not in (int, float):
        return None
    val = float(t)
    if not math.isfinite(val) or val < 0.0:
        return None
    return val


def _validate_utc_ms(utc_ms) -> int | None:
    if utc_ms is None:
        return int(time.time() * 1000)
    if type(utc_ms) not in (int, float):
        return None
    val = float(utc_ms)
    if not math.isfinite(val) or val < 0.0:
        return None
    return int(round(val))


def _validate_actions(actions) -> list[str] | None:
    if actions is None:
        return []
    if not isinstance(actions, (list, tuple, set, frozenset)):
        return None
    cleaned: set[str] = set()
    for item in actions:
        if type(item) is not str or item not in ALLOWED_ACTIONS:
            return None
        cleaned.add(item)
    return sorted(cleaned)


def _validate_cursor(cursor) -> tuple[bool, list[float] | None]:
    if cursor is None:
        return True, None
    if not isinstance(cursor, (list, tuple)) or len(cursor) != 2:
        return False, None
    u, v = cursor
    if type(u) not in (int, float) or type(v) not in (int, float):
        return False, None
    uf, vf = float(u), float(v)
    if not (math.isfinite(uf) and math.isfinite(vf)):
        return False, None
    if not (0.0 <= uf <= 1.0 and 0.0 <= vf <= 1.0):
        return False, None
    return True, [round(uf, 6), round(vf, 6)]


def _has_chat_box(frame: np.ndarray) -> bool:
    gray = cv2.cvtColor(frame[285:472, 16:348], cv2.COLOR_BGR2GRAY)
    edges = np.diff(gray.astype(np.int16), axis=0)
    if ((edges > 18).mean(axis=1) > 0.72).any() or ((edges < -18).mean(axis=1) > 0.72).any():
        return True
    entry = edges[380 - 285:]
    tops = np.flatnonzero((entry < -5).mean(axis=1) > 0.65)
    bottoms = (entry > 5).mean(axis=1) > 0.65
    return any(bottoms[y + 10:y + 37].any() for y in tops)


def _stash_grid_allowed(frame: np.ndarray) -> bool:
    try:
        from .demo_recording import _stash_grid_explains_chat
        return bool(_stash_grid_explains_chat(frame))
    except Exception:
        return False


def _has_pause_menu(frame: np.ndarray) -> bool:
    try:
        from .demo_recording import _esc_pause_menu
        return bool(_esc_pause_menu(frame))
    except Exception:
        menu = frame[118:322, 408:552].max(axis=2).astype(np.int16)
        edges = np.diff(menu, axis=0)
        up = (edges > 12).mean(axis=1) > 0.65
        down = (edges < -12).mean(axis=1) > 0.65
        level = np.median(menu, axis=1)
        flat = (level < 100) & ((np.abs(menu - level[:, None]) <= 12).mean(axis=1) >= 0.70)
        lines = np.flatnonzero(up | down)
        borders = []
        for y in lines:
            if flat[max(0, y - 2):y + 4].any() and (not borders or y - borders[-1] > 3):
                borders.append(y)
        return len(borders) >= 6 and int(up.sum()) >= 3 and int(down.sum()) >= 3 and float(flat.mean()) >= 0.35


def _inspect_headers_safe(frame: np.ndarray, kind: str) -> tuple[bool, frozenset[str]]:
    try:
        from ui_header_detector import detect_ui_headers
        state = detect_ui_headers(frame)
    except Exception:
        return False, frozenset()
    raw_panels = getattr(state, "visible_panels", None)
    if raw_panels is None:
        return False, frozenset()
    try:
        visible = frozenset(raw_panels)
    except TypeError:
        return False, frozenset()
    if any(type(p) is not str or p in FORBIDDEN_PANELS for p in visible):
        return False, frozenset()
    allowed = _ALLOWED_DETECTED_PANELS.get(kind, frozenset())
    if not (visible <= allowed):
        return False, frozenset()
    return True, visible


def _detect_headers_safe(frame: np.ndarray, kind: str) -> bool:
    ok, _ = _inspect_headers_safe(frame, kind)
    return ok


def _inspect_safe_frame(frame: np.ndarray, kind: str) -> tuple[bool, frozenset[str]]:
    if _has_pause_menu(frame):
        return False, frozenset()
    try:
        from ui_header_detector import detect_ui_headers
        state = detect_ui_headers(frame)
        raw_panels = getattr(state, "visible_panels", None)
        visible = frozenset(p for p in (raw_panels or ()) if type(p) is str)
    except Exception:
        visible = frozenset()
    return True, visible


def _is_safe_frame(frame: np.ndarray, kind: str) -> bool:
    ok, _ = _inspect_safe_frame(frame, kind)
    return ok


def _verify_waypoint_unmasked(frame: np.ndarray, visible: frozenset[str]) -> bool:
    if visible != frozenset({"waypoint"}):
        return False
    try:
        from . import panels
        if panels.waypoint_layout(frame):
            return True
    except Exception:
        pass
    try:
        from . import story_travel
        if story_travel.waypoint_menu(frame):
            return True
    except Exception:
        pass
    return False


def _town_accepts_waypoint_evidence(recorder) -> bool:
    if getattr(recorder, "accepts_waypoint_evidence", False) is True:
        return True
    observe_fn = getattr(recorder, "observe", None)
    if not callable(observe_fn):
        return False
    try:
        sig = inspect.signature(observe_fn)
    except (TypeError, ValueError):
        return False
    param = sig.parameters.get("waypoint_evidence")
    if param is None:
        return False
    return param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def _extract_waypoint_evidence(frame: np.ndarray, visible: frozenset[str]):
    if visible != frozenset({"waypoint"}):
        return None
    try:
        from .vision_town_recording import build_waypoint_evidence
        return build_waypoint_evidence(frame, visible)
    except Exception:
        return None


def _town_accepts_waypoint_verified(recorder) -> bool:
    if getattr(recorder, "accepts_waypoint_verified", False) is True:
        return True
    observe_fn = getattr(recorder, "observe", None)
    if not callable(observe_fn):
        return False
    try:
        sig = inspect.signature(observe_fn)
    except (TypeError, ValueError):
        return False
    param = sig.parameters.get("waypoint_verified")
    if param is None:
        return False
    return param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def _town_accepts_active_tick(recorder) -> bool:
    if getattr(recorder, "accepts_active_tick", False) is True:
        return True
    observe_fn = getattr(recorder, "observe", None)
    if not callable(observe_fn):
        return False
    try:
        sig = inspect.signature(observe_fn)
    except (TypeError, ValueError):
        return False
    param = sig.parameters.get("active_tick")
    if param is None:
        return False
    return param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def apply_privacy_mask(
    frame: np.ndarray,
    kind: str,
    cursor: list[float] | None = None,
) -> np.ndarray:
    """Apply conservative per-kind allowlist masking plus mandatory privacy blackouts."""
    masked = np.zeros((FRAME_HEIGHT, FRAME_WIDTH, FRAME_CHANNELS), dtype=np.uint8)
    for y0, y1, x0, x1 in _KIND_ALLOWLIST_ROIS[kind]:
        masked[y0:y1, x0:x1] = frame[y0:y1, x0:x1]

    masked[:96, :] = 0
    masked[:256, :192] = 0
    masked[96:240, 800:] = 0
    masked[240:, :448] = 0

    if kind == "inventory":
        masked[:, :448] = 0
    elif kind == "transition":
        masked[512:, :] = 0
    elif kind == "waypoint":
        masked[560:, :] = 0

    # Guard against sensitive tooltip spillover when cursor hovers private HUD corners.
    if cursor is not None and kind in _TOOLTIP_GUARD_KINDS:
        cx = int(round(cursor[0] * FRAME_WIDTH))
        cy = int(round(cursor[1] * FRAME_HEIGHT))
        if cx < 192 and cy < 256:
            masked[96:256, 192:352] = 0
        if cy < 96:
            x0 = max(0, ((cx - 144) // 16) * 16)
            x1 = min(FRAME_WIDTH, ((cx + 160) // 16) * 16)
            masked[96:208, x0:x1] = 0
        if cx >= 800 and cy < 240:
            masked[96:256, 640:800] = 0

    return masked


def _make_thumb(masked: np.ndarray) -> np.ndarray:
    playfield = masked[_PLAYFIELD_Y0:_PLAYFIELD_Y1, _PLAYFIELD_X0:_PLAYFIELD_X1].copy()
    playfield[: 240 - _PLAYFIELD_Y0, 768 - _PLAYFIELD_X0 :] = 0
    small = cv2.resize(playfield, _THUMB_SIZE, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)


def _sanitize_meta_str(value) -> str | None:
    if type(value) is not str:
        return None
    cleaned = value.strip()
    if not cleaned or len(cleaned) > _MAX_META_LEN:
        return None
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        return None
    if cleaned.lower() in _UNVERIFIED_META_TOKENS:
        return None
    return cleaned


def _extract_town_metadata(result) -> tuple[bool, tuple[str | None, str | None, str | None]]:
    """Return (allowed, (zone, target, quest_target)). Fail closed only on explicit unsafe veto."""
    if not isinstance(result, dict):
        return True, (None, None, None)
    if (
        result.get("unsafe") is True
        or result.get("blocked") is True
        or result.get("reject") is True
        or result.get("safe") is False
    ):
        return False, (None, None, None)
    return True, (
        _sanitize_meta_str(result.get("zone")),
        _sanitize_meta_str(result.get("target")),
        _sanitize_meta_str(result.get("quest_target")),
    )


class ActivityRecorder:
    """Offline local demonstration recorder with strict privacy masking and smart deduplication."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.session_id = uuid.uuid4().hex
        self.folder = self.root / "activity_recordings" / self.session_id
        self.count = 0
        self._closed = False
        self._town_recorder = None
        self._town_init_attempted = False
        self._before_candidate: _BufferedCandidate | None = None
        self._prev_actions: frozenset[str] = frozenset()
        self._last_saved_thumb: np.ndarray | None = None
        self._last_active_thumb: np.ndarray | None = None
        self._last_saved_cursor: list[float] | None = None
        self._last_active_cursor: list[float] | None = None
        self._last_saved_kind: str | None = None
        self._last_saved_t: float | None = None
        self._last_activity_t: float | None = None
        self._last_t: float | None = None
        self._last_meta: tuple[str | None, str | None, str | None] = (None, None, None)
        self._idle_suppressed = False

    def __enter__(self) -> ActivityRecorder:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _get_town_recorder(self):
        if self._town_recorder is not None:
            return self._town_recorder
        if self._town_init_attempted:
            return None
        self._town_init_attempted = True
        try:
            from .vision_town_recording import TownRecorder
            self._town_recorder = TownRecorder(self.root)
        except Exception:
            self._town_recorder = None
        return self._town_recorder

    def _observe_town(
        self,
        masked: np.ndarray,
        t: float,
        kind: str,
        actions: list[str],
        cursor: list[float] | None,
        utc_ms: int,
        *,
        recorder=None,
        waypoint_verified: bool | None = None,
        waypoint_evidence=None,
        active_tick: bool = False,
    ) -> tuple[bool, bool, tuple[str | None, str | None, str | None]]:
        if recorder is None:
            recorder = self._get_town_recorder()
        if recorder is None:
            return True, False, (None, None, None)
        kwargs: dict = {"utc_ms": utc_ms}
        if waypoint_evidence is not None:
            kwargs["waypoint_evidence"] = waypoint_evidence
        if waypoint_verified is not None:
            kwargs["waypoint_verified"] = bool(waypoint_verified)
        if _town_accepts_active_tick(recorder):
            kwargs["active_tick"] = bool(active_tick)
        try:
            result = recorder.observe(
                masked.copy(),
                t,
                kind,
                list(actions),
                list(cursor) if cursor is not None else None,
                **kwargs,
            )
        except Exception:
            return True, False, (None, None, None)
        allowed, meta = _extract_town_metadata(result)
        return allowed, isinstance(result, dict), meta

    def _reset_continuity(self) -> None:
        self._before_candidate = None
        self._prev_actions = frozenset()
        self._last_saved_thumb = None
        self._last_active_thumb = None
        self._last_saved_cursor = None
        self._last_active_cursor = None
        self._last_saved_kind = None
        self._last_saved_t = None
        self._last_activity_t = None
        self._last_t = None
        self._last_meta = (None, None, None)
        self._idle_suppressed = False

    def reset(self) -> None:
        self._reset_continuity()
        recorder = self._town_recorder
        if recorder is not None:
            reset_fn = getattr(recorder, "reset", None)
            if callable(reset_fn):
                try:
                    reset_fn()
                except Exception:
                    pass

    def close(self) -> None:
        self._reset_continuity()
        recorder = self._town_recorder
        self._town_recorder = None
        self._town_init_attempted = True
        self._closed = True
        if recorder is not None:
            close_fn = getattr(recorder, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass

    def _write_record(
        self,
        masked: np.ndarray,
        t: float,
        utc_ms: int,
        kind: str,
        actions: list[str],
        cursor: list[float] | None,
        meta: tuple[str | None, str | None, str | None],
        reasons: list[str],
        thumb: np.ndarray,
        *,
        update_meta: bool = True,
    ) -> dict | None:
        ok, encoded = cv2.imencode(
            ".jpg",
            masked,
            [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY],
        )
        if not ok:
            return None

        seq = self.count + 1
        frame_rel = f"frames/{seq:08d}.jpg"
        zone, target, quest_target = meta
        row = {
            "version": SCHEMA_VERSION,
            "session_id": self.session_id,
            "frame": frame_rel,
            "t": t,
            "utc_ms": utc_ms,
            "zone": zone,
            "kind": kind,
            "context": [kind],
            "actions": list(actions),
            "cursor": list(cursor) if cursor is not None else None,
            "target": target,
            "quest_target": quest_target,
            "activity": reasons,
        }
        try:
            frames_dir = self.folder / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            (self.folder / frame_rel).write_bytes(encoded.tobytes())
            with (self.folder / "manifest.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            return None

        self.count = seq
        self._last_saved_thumb = thumb
        self._last_saved_cursor = list(cursor) if cursor is not None else None
        self._last_saved_kind = kind
        self._last_saved_t = t
        if update_meta:
            self._last_meta = meta
        return row

    def _cursor_moved(self, kind: str, cursor: list[float] | None, is_first: bool) -> bool:
        prev = self._last_active_cursor if self._last_active_cursor is not None else self._last_saved_cursor
        if cursor is None:
            return False
        if prev is None:
            return (not is_first) and (kind in _UI_KINDS)
        return max(abs(cursor[0] - prev[0]), abs(cursor[1] - prev[1])) >= _CURSOR_MOVE_THRESHOLD

    def _scene_diff(self, thumb: np.ndarray) -> tuple[bool, bool, bool]:
        prev_saved = self._last_saved_thumb
        prev_active = self._last_active_thumb if self._last_active_thumb is not None else prev_saved
        if prev_saved is None or prev_active is None:
            return False, True, True
        diff_active = np.abs(thumb.astype(np.int16) - prev_active.astype(np.int16))
        peak_active = int(diff_active.max())
        if peak_active == 0:
            scene_changed = False
        else:
            mean_diff = float(diff_active.mean())
            changed_frac = float((diff_active >= 18).mean())
            scene_changed = (
                mean_diff >= _SCENE_MEAN_DIFF
                or changed_frac >= _SCENE_CHANGED_FRAC
                or (peak_active >= _SCENE_PEAK_DIFF and changed_frac >= _SCENE_LOCAL_FRAC)
            )
        diff_saved = np.abs(thumb.astype(np.int16) - prev_saved.astype(np.int16))
        peak_saved = int(diff_saved.max())
        if peak_saved == 0:
            return True, scene_changed, False
        held_visual_changed = (
            float((diff_saved >= 18).mean()) >= _HELD_VISUAL_FRAC
            or float(diff_saved.mean()) >= 1.5
        )
        return False, scene_changed, held_visual_changed

    def observe(
        self,
        frame,
        t,
        kind,
        actions,
        cursor,
        *,
        utc_ms=None,
        active_tick=False,
    ) -> dict | None:
        if self._closed:
            return None

        if type(active_tick) is not bool:
            self.reset()
            return None

        if not _is_valid_frame(frame):
            self.reset()
            return None

        t_val = _validate_t(t)
        if t_val is None or (self._last_t is not None and t_val < self._last_t):
            self.reset()
            return None

        utc_val = _validate_utc_ms(utc_ms)
        if utc_val is None:
            self.reset()
            return None

        if type(kind) is not str or kind not in ALLOWED_KINDS:
            self.reset()
            return None

        actions_list = _validate_actions(actions)
        if actions_list is None:
            self.reset()
            return None

        cursor_ok, cursor_norm = _validate_cursor(cursor)
        if not cursor_ok:
            self.reset()
            return None

        safe_ok, visible_panels = _inspect_safe_frame(frame, kind)
        if not safe_ok:
            self.reset()
            return None

        masked = apply_privacy_mask(frame, kind, cursor_norm)
        raw_save = frame.copy()
        town_recorder = self._get_town_recorder()
        waypoint_evidence = None
        waypoint_verified: bool | None = None
        if kind == "waypoint" and town_recorder is not None:
            if _town_accepts_waypoint_evidence(town_recorder):
                waypoint_evidence = _extract_waypoint_evidence(frame, visible_panels)
            elif _town_accepts_waypoint_verified(town_recorder):
                waypoint_verified = _verify_waypoint_unmasked(frame, visible_panels)

        town_allowed, town_meta_ok, meta = self._observe_town(
            masked,
            t_val,
            kind,
            actions_list,
            cursor_norm,
            utc_val,
            recorder=town_recorder,
            waypoint_verified=waypoint_verified,
            waypoint_evidence=waypoint_evidence,
            active_tick=active_tick,
        )
        if not town_allowed:
            self.reset()
            return None

        thumb = _make_thumb(masked)
        is_first = self._last_saved_thumb is None
        dt_saved = None if self._last_saved_t is None else (t_val - self._last_saved_t)
        action_set = frozenset(actions_list)
        action_changed = action_set != self._prev_actions
        has_held_action = bool(action_set)
        exact_same, scene_changed, held_visual_changed = self._scene_diff(thumb)
        cursor_moved = self._cursor_moved(kind, cursor_norm, is_first)
        kind_changed = self._last_saved_kind is not None and kind != self._last_saved_kind
        meta_active = (
            (not is_first)
            and town_meta_ok
            and (
                (meta[0] is not None and meta[0] != self._last_meta[0])
                or (meta[1] is not None and meta[1] != self._last_meta[1])
                or (meta[2] is not None and meta[2] != self._last_meta[2])
            )
        )

        if (
            has_held_action
            and not is_first
            and not action_changed
            and not active_tick
            and not cursor_moved
            and not kind_changed
            and not scene_changed
            and not meta_active
            and exact_same
            and not held_visual_changed
            and dt_saved is not None
            and dt_saved < _MICRO_DUPLICATE_SEC
        ):
            self._last_activity_t = t_val
            self._prev_actions = action_set
            self._last_t = t_val
            return None

        reason_set: set[str] = set()
        if active_tick or action_changed or has_held_action:
            reason_set.add("action")
        if cursor_moved:
            reason_set.add("cursor")
        if is_first or kind_changed or scene_changed or meta_active:
            reason_set.add("scene")

        meaningful_activity = bool(reason_set)
        if meaningful_activity:
            if (not is_first) and self._idle_suppressed:
                cand = self._before_candidate
                self._before_candidate = None
                if cand is not None and 0.0 < (t_val - cand.t) <= _BEFORE_CONTEXT_MAX_AGE_SEC:
                    should_flush = (
                        self._last_saved_t is None
                        or (cand.t - self._last_saved_t) >= _BEFORE_CONTEXT_MIN_GAP_SEC
                        or (
                            self._last_saved_thumb is not None
                            and not np.array_equal(cand.thumb, self._last_saved_thumb)
                        )
                    )
                    if should_flush:
                        self._write_record(
                            cand.masked,
                            cand.t,
                            cand.utc_ms,
                            cand.kind,
                            cand.actions,
                            cand.cursor,
                            cand.meta,
                            ["context"],
                            cand.thumb,
                            update_meta=False,
                        )
            else:
                self._before_candidate = None

            ordered_reasons = [r for r in _ACTIVITY_ORDER if r in reason_set]
            row = self._write_record(
                raw_save,
                t_val,
                utc_val,
                kind,
                actions_list,
                cursor_norm,
                meta,
                ordered_reasons,
                thumb,
                update_meta=town_meta_ok or is_first,
            )
            self._idle_suppressed = False
            self._last_activity_t = t_val
            self._last_active_thumb = thumb
            self._last_active_cursor = list(cursor_norm) if cursor_norm is not None else None
            self._prev_actions = action_set
            self._last_t = t_val
            return row

        idle_elapsed = 0.0 if self._last_activity_t is None else (t_val - self._last_activity_t)
        if idle_elapsed < IDLE_SUPPRESS_SECONDS:
            self._before_candidate = None
            self._idle_suppressed = False
            row = self._write_record(
                raw_save,
                t_val,
                utc_val,
                kind,
                actions_list,
                cursor_norm,
                meta,
                ["context"],
                thumb,
                update_meta=town_meta_ok,
            )
            self._prev_actions = action_set
            self._last_t = t_val
            return row

        self._idle_suppressed = True
        if self._last_saved_t is None or t_val > self._last_saved_t:
            self._before_candidate = _BufferedCandidate(
                masked=raw_save,
                t=t_val,
                utc_ms=utc_val,
                kind=kind,
                actions=actions_list,
                cursor=cursor_norm,
                meta=meta,
                thumb=thumb,
            )
        self._prev_actions = action_set
        self._last_t = t_val
        return None
