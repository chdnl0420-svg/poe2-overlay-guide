from __future__ import annotations

from collections import deque
import hashlib
import math
from typing import Any

import cv2
import numpy as np

from . import demo_recording as _demo
from . import inventory as _inventory
from . import panels as _panels
from . import poe2_boss_patterns as _boss_patterns
from . import poe2_monster_detector as _monster_detector
from . import scenery as _scenery
from . import vision_ranged as _vision_ranged


FRAME_SHAPE = (576, 960, 3)
PLAYER_POS = (480.0, 271.0)
OPPORTUNITY_KINDS = ("idle_evade", "idle_attack", "idle_move")
MIN_EPISODE_SECONDS = 1.5
MIN_INDEPENDENT_SAMPLES = 2
DEFAULT_SAMPLE_INTERVAL = 0.35
DEFAULT_MAX_SAMPLE_GAP = 3.5
DEFAULT_GLOBAL_INTERVAL = 15.0
DEFAULT_WINDOW_SECONDS = 300.0
DEFAULT_MAX_OFFERS_PER_WINDOW = 4
MAX_STATIONARY_SHIFT_PX = 2.5
MAX_IDLE_CAMERA_SHIFT_PX = 8.0
MIN_MAP_EVIDENCE_PIXELS = 40
MAX_EPISODE_DIGESTS = 32
_HAZARD_PLAYER_MARGIN = 14
_VALID_GOAL_KINDS = frozenset({"corridor", "label", "gold"})
_VALID_HAZARD_KINDS = frozenset({"aoe", "proj", "predicted"})


def _valid_frame(frame: Any) -> bool:
    return (
        isinstance(frame, np.ndarray)
        and frame.shape == FRAME_SHAPE
        and frame.dtype == np.uint8
    )


def _valid_time(t: Any) -> bool:
    return type(t) in (int, float) and math.isfinite(t) and t >= 0.0


def _frame_digests(frame: np.ndarray) -> tuple[bytes, bytes]:
    full = hashlib.blake2b(np.ascontiguousarray(frame).data, digest_size=16).digest()
    field = hashlib.blake2b(np.ascontiguousarray(frame[60:450, 80:880]).data, digest_size=16).digest()
    return full, field


_CLOSE_POINTS = ((938, 51), (327, 51), (475, 120), (612, 32))


def _fast_hud_ok(frame: np.ndarray, bot: Any) -> bool:
    try:
        hud_fn = getattr(bot, "is_active_ingame_hud_bgr", None)
        panel_fn = getattr(bot, "detect_any_ui_panel_open_bgr", None)
        if not (callable(hud_fn) and callable(panel_fn)):
            return False
        if hud_fn(frame) is not True:
            return False
        if panel_fn(frame) is not False:
            return False
        if _demo._chat(frame) is not False:
            return False
        if _demo._pause_menu(frame) is not False:
            return False
        if _panels.waypoint_layout(frame) is not False:
            return False
        for cx, cy in _CLOSE_POINTS:
            if _panels.close_point(frame, cx, cy) is not False:
                return False
        return True
    except Exception:
        return False


def _clean_hud_verified(frame: np.ndarray, bot: Any, *, panel_veto: Any = None) -> bool:
    try:
        ok, _ = _vision_ranged.check_screen_safe(frame, bot, panel_veto=panel_veto)
        if not ok:
            return False
        world_fn = getattr(bot, "detect_world_or_waypoint_ui_bgr", None)
        if callable(world_fn) and world_fn(frame) is not False:
            return False
        if _inventory.in_marsh_camp(frame) is not False:
            return False
        if _inventory.npc_point(frame, "identify", "모래에 휩쓸린 습지", True, allow_ocr=False) is not None:
            return False
        if _inventory.npc_point(frame, "open_vendor", "모래에 휩쓸린 습지", True, allow_ocr=False) is not None:
            return False
        return True
    except Exception:
        return False


def _get_zones(frame: np.ndarray, bot: Any) -> Any:
    try:
        zones_fn = getattr(bot, "build_interaction_zones_bgr", None)
        if not callable(zones_fn):
            return None
        zones = zones_fn(frame)
        forb = getattr(zones, "forbidden", None)
        wp = getattr(zones, "waypoint_mask", None)
        if not (isinstance(forb, np.ndarray) and forb.shape == FRAME_SHAPE[:2]):
            return None
        if not (isinstance(wp, np.ndarray) and wp.shape == FRAME_SHAPE[:2]):
            return None
        atk = getattr(zones, "attack_mask", None)
        if atk is not None and not (isinstance(atk, np.ndarray) and atk.shape == FRAME_SHAPE[:2]):
            return None
        return zones
    except Exception:
        return None


def _player_on_waypoint(frame: np.ndarray, bot: Any, zones: Any) -> bool:
    try:
        px, py = int(PLAYER_POS[0]), int(PLAYER_POS[1])
        if zones.waypoint_mask[py, px]:
            return True
        wp_fn = getattr(bot, "waypoint_destination", None)
        if not callable(wp_fn):
            return True
        return wp_fn(frame, (px, py)) is not False
    except Exception:
        return True


def _overlay_ignore_mask(bot: Any) -> np.ndarray:
    try:
        mask_fn = getattr(bot, "build_overlay_ignore_mask", None)
        if callable(mask_fn):
            mask = mask_fn(FRAME_SHAPE[0], FRAME_SHAPE[1], include_chrome=True)
            if isinstance(mask, np.ndarray) and mask.shape == FRAME_SHAPE[:2] and mask.dtype == np.uint8:
                return mask
    except Exception:
        pass
    mask = np.zeros(FRAME_SHAPE[:2], dtype=np.uint8)
    cv2.rectangle(mask, (0, 0), (FRAME_SHAPE[1] - 1, FRAME_SHAPE[0] - 1), 255, 10)
    cv2.rectangle(mask, (260, 0), (700, 62), 255, -1)
    return mask


def _to_int_point(point: Any) -> tuple[int, int] | None:
    if not isinstance(point, (tuple, list)) or len(point) != 2:
        return None
    x, y = point
    if type(x) not in (int, float) or type(y) not in (int, float):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return int(round(x)), int(round(y))


def _point_safe(
    frame: np.ndarray,
    bot: Any,
    zones: Any,
    point: Any,
    *,
    include_attack_mask: bool = False,
    patch_radius: int = 12,
) -> bool:
    pt = _to_int_point(point)
    if pt is None:
        return False
    x, y = pt
    h, w = FRAME_SHAPE[:2]
    if not (12 <= x <= w - 13 and 12 <= y <= h - 13):
        return False
    try:
        if _monster_detector._is_in_hud_mask(x / float(w), y / float(h)):
            return False
        masks = [zones.forbidden, zones.waypoint_mask]
        if include_attack_mask and getattr(zones, "attack_mask", None) is not None:
            masks.append(zones.attack_mask)
        r = max(0, int(patch_radius))
        for mask in masks:
            if r > 0:
                patch = mask[y - r:y + r + 1, x - r:x + r + 1]
                if patch.shape != (2 * r + 1, 2 * r + 1) or patch.any():
                    return False
            elif mask[y, x]:
                return False
        label_fn = getattr(bot, "ground_label_at", None)
        wp_fn = getattr(bot, "waypoint_destination", None)
        if not (callable(label_fn) and callable(wp_fn)):
            return False
        if label_fn(frame, (x, y)) is not False:
            return False
        if wp_fn(frame, (x, y)) is not False:
            return False
        return True
    except Exception:
        return False


def _estimate_shift(prev_frame: np.ndarray, frame: np.ndarray, bot: Any) -> tuple[float, float, float] | None:
    try:
        shift_fn = getattr(bot, "estimate_background_shift_vec", None)
        if not callable(shift_fn):
            return None
        res = shift_fn(prev_frame, frame)
        if not isinstance(res, (tuple, list)) or len(res) != 3:
            return None
        dx, dy, mag = res
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in (dx, dy, mag)):
            return None
        if mag < 0.0:
            return None
        return float(dx), float(dy), float(mag)
    except Exception:
        return None


def _roi_changed(
    prev_frame: np.ndarray,
    frame: np.ndarray,
    bbox: tuple[int, int, int, int],
    shift: tuple[float, float] = (0.0, 0.0),
) -> bool:
    h, w = FRAME_SHAPE[:2]
    x0, y0, x1, y1 = bbox
    x0 = max(0, min(w - 1, int(x0)))
    y0 = max(0, min(h - 1, int(y0)))
    x1 = max(x0 + 1, min(w, int(x1)))
    y1 = max(y0 + 1, min(h, int(y1)))
    dx = int(round(shift[0]))
    dy = int(round(shift[1]))
    px0 = max(0, x0 - dx)
    py0 = max(0, y0 - dy)
    px1 = min(w, x1 - dx)
    py1 = min(h, y1 - dy)
    cw = min(x1 - x0, px1 - px0)
    ch = min(y1 - y0, py1 - py0)
    if cw < 4 or ch < 4:
        return False
    old = prev_frame[py0:py0 + ch, px0:px0 + cw]
    cur = frame[y0:y0 + ch, x0:x0 + cw]
    diff = cv2.absdiff(old, cur)
    if float(diff.mean()) >= 4.0:
        return True
    max_diff = diff.max(axis=2)
    return float((max_diff >= 18).mean()) >= 0.04


def _hazard_hits_player(hz: dict[str, Any], bot: Any, margin: int = _HAZARD_PLAYER_MARGIN) -> bool:
    try:
        hit_fn = getattr(bot, "_point_hits_hazard", None)
        if callable(hit_fn):
            return bool(hit_fn(PLAYER_POS[0], PLAYER_POS[1], [hz], margin=margin))
    except Exception:
        return False
    px, py = PLAYER_POS
    if "outline" in hz and hz["outline"] is not None:
        return cv2.pointPolygonTest(hz["outline"], (float(px), float(py)), True) >= -margin
    if all(k in hz for k in ("x", "y", "w", "h")):
        x, y, bw, bh = hz["x"], hz["y"], hz["w"], hz["h"]
        return (x - margin <= px <= x + bw + margin) and (y - margin <= py <= y + bh + margin)
    return False


def _hazard_bbox(hz: dict[str, Any]) -> tuple[int, int, int, int] | None:
    if all(k in hz for k in ("x", "y", "w", "h")):
        try:
            x = int(hz["x"])
            y = int(hz["y"])
            bw = int(hz["w"])
            bh = int(hz["h"])
            if bw > 0 and bh > 0:
                return x, y, x + bw, y + bh
        except (TypeError, ValueError):
            return None
    outline = hz.get("outline")
    if isinstance(outline, np.ndarray) and outline.size > 0:
        x, y, bw, bh = cv2.boundingRect(outline)
        if bw > 0 and bh > 0:
            return int(x), int(y), int(x + bw), int(y + bh)
    return None


def _motion_overlaps_hp(m_box: dict[str, Any], hp_boxes: list[dict[str, Any]], bot: Any) -> dict[str, Any] | None:
    try:
        fn = getattr(bot, "_motion_overlaps_hp_body", None)
        if callable(fn):
            matched = fn(m_box, hp_boxes)
            return matched if isinstance(matched, dict) else None
    except Exception:
        return None
    mx0 = int(m_box.get("x", 0))
    my0 = int(m_box.get("y", 0))
    mw = max(1, int(m_box.get("w", 1)))
    mh = max(1, int(m_box.get("h", 1)))
    mx1, my1 = mx0 + mw, my0 + mh
    max_x = float(m_box.get("aimX", mx0 + mw * 0.5))
    max_y = float(m_box.get("aimY", my0 + mh * 0.5))
    for hb in hp_boxes:
        hx0 = int(hb.get("x", 0))
        hy0 = int(hb.get("y", 0))
        hw = max(1, int(hb.get("w", 1)))
        hh = max(1, int(hb.get("h", 1)))
        ix0, iy0 = max(mx0, hx0), max(my0, hy0)
        ix1, iy1 = min(mx1, hx0 + hw), min(my1, hy0 + hh)
        if ix1 > ix0 and iy1 > iy0:
            inter = float((ix1 - ix0) * (iy1 - iy0))
            if inter / max(1.0, float(min(mw * mh, hw * hh))) >= 0.35:
                return hb
        hax = float(hb.get("aimX", hx0 + hw * 0.5))
        hay = float(hb.get("aimY", hy0 + hh * 0.5))
        if abs(max_x - hax) <= max(14.0, hw * 0.40) and (hy0 - 8) <= max_y <= (hy0 + hh + 6):
            return hb
    return None


def _extract_safe_hp_boxes(
    frame: np.ndarray,
    bot: Any,
    zones: Any,
    ignore_mask: np.ndarray,
) -> tuple[int | None, list[dict[str, Any]]]:
    try:
        detect_fn = getattr(bot, "detect_monsters_with_boxes_bgr", None)
        if not callable(detect_fn):
            return None, []
        res = detect_fn(frame, ignore_mask=ignore_mask)
        if not isinstance(res, (tuple, list)) or len(res) != 2:
            return None, []
        _, boxes = res
        if not isinstance(boxes, (list, tuple)):
            return None, []
        safe: list[dict[str, Any]] = []
        for box in boxes:
            if not isinstance(box, dict):
                continue
            pt = _to_int_point((box.get("aimX"), box.get("aimY")))
            if pt is None:
                continue
            if _point_safe(frame, bot, zones, pt, include_attack_mask=True, patch_radius=12):
                safe.append(box)
        return len(boxes), safe
    except Exception:
        return None, []


def _confirm_moving_enemy(
    prev_frame: np.ndarray,
    frame: np.ndarray,
    bot: Any,
    zones: Any,
    ignore_mask: np.ndarray,
    safe_hp_boxes: list[dict[str, Any]],
    shift: tuple[float, float, float],
) -> bool:
    if not safe_hp_boxes:
        return False
    try:
        move_fn = getattr(bot, "detect_moving_monsters_with_boxes_bgr", None)
        if not callable(move_fn):
            return False
        res = move_fn(prev_frame, frame, ignore_mask=ignore_mask)
        if not isinstance(res, (tuple, list)) or len(res) != 2:
            return False
        _, motion_boxes = res
        if not isinstance(motion_boxes, (list, tuple)):
            return False
    except Exception:
        return False
    for m_box in motion_boxes:
        if not isinstance(m_box, dict):
            continue
        matched = _motion_overlaps_hp(m_box, safe_hp_boxes, bot)
        if matched is None:
            continue
        m_pt = _to_int_point((m_box.get("aimX"), m_box.get("aimY")))
        if m_pt is None or not _point_safe(frame, bot, zones, m_pt, include_attack_mask=True, patch_radius=12):
            continue
        try:
            if _scenery.anchored_scenery(prev_frame, frame, m_box, (shift[0], shift[1])):
                continue
        except Exception:
            continue
        bbox = _hazard_bbox(m_box) or _hazard_bbox(matched)
        if bbox is not None and not _roi_changed(prev_frame, frame, bbox, (shift[0], shift[1])):
            continue
        return True
    return False


def _extract_hazards(
    frame: np.ndarray,
    hsv: np.ndarray,
    bot: Any,
    zones: Any,
    ignore_mask: np.ndarray,
    prev_proj_centers: list[tuple[int, int]],
    prev_cues: list[Any],
    dt: float,
    shift: tuple[float, float],
) -> tuple[list[dict[str, Any]] | None, list[tuple[int, int]], list[Any]]:
    try:
        hz_fn = getattr(bot, "detect_danger_hazards_bgr", None)
        if not callable(hz_fn):
            return None, [], []
        raw_hazards = hz_fn(frame, prev_proj_centers=prev_proj_centers, ignore_mask=ignore_mask)
        if not isinstance(raw_hazards, (list, tuple)):
            return None, [], []
    except Exception:
        return None, [], []

    proj_centers: list[tuple[int, int]] = []
    hitting: list[dict[str, Any]] = []
    for hz in raw_hazards:
        if not isinstance(hz, dict):
            continue
        kind = hz.get("kind")
        if kind not in _VALID_HAZARD_KINDS:
            continue
        if kind == "predicted" and "fromX" not in hz:
            continue
        if kind == "proj":
            pt = _to_int_point((hz.get("cx"), hz.get("cy")))
            if pt is not None:
                proj_centers.append(pt)
        if not _hazard_hits_player(hz, bot):
            continue
        center = _to_int_point((hz.get("cx"), hz.get("cy")))
        if center is None:
            bbox = _hazard_bbox(hz)
            if bbox is None:
                continue
            center = ((bbox[0] + bbox[2]) // 2, (bbox[1] + bbox[3]) // 2)
        if not _point_safe(frame, bot, zones, center, include_attack_mask=False, patch_radius=6):
            continue
        bbox = _hazard_bbox(hz)
        if bbox is None:
            continue
        hitting.append({"bbox": bbox, "dynamic": kind == "predicted"})

    cues: list[Any] = []
    try:
        cues = _boss_patterns.detect_attack_cues(hsv, ignore=ignore_mask)
        if cues:
            predicted = _boss_patterns.predict_attacks(
                cues,
                prev_cues,
                dt if dt > 0 else 0.0,
                FRAME_SHAPE[1],
                FRAME_SHAPE[0],
                shift=shift,
            )
            for cue in cues:
                area = cue.area
                hits = (
                    cue.eta is not None
                    and cue.eta <= 0.45
                    and (
                        cue.eta == 0.0
                        or cue.velocity is not None
                        or cue.kind == "expanding"
                        or cue.forecast is not None
                    )
                )
                if not hits:
                    continue
                center = _to_int_point(cue.center)
                if center is None or not _point_safe(frame, bot, zones, center, include_attack_mask=False, patch_radius=6):
                    continue
                x, y, bw, bh = cv2.boundingRect(area)
                if bw <= 0 or bh <= 0:
                    continue
                dynamic = bool(
                    cue.velocity is not None
                    or cue.kind == "expanding"
                    or cue.forecast is not None
                    or (predicted is cue and cue.eta is not None and cue.eta > 0.0)
                )
                hitting.append({"bbox": (int(x), int(y), int(x + bw), int(y + bh)), "dynamic": dynamic})
    except Exception:
        cues = []

    return hitting, proj_centers, cues


def _extract_open_path(
    frame: np.ndarray,
    hsv: np.ndarray,
    t: float,
    bot: Any,
    zones: Any,
) -> tuple[float, float] | None:
    if float(frame[60:450, 80:880].std()) < 4.0:
        return None
    try:
        bfs_fn = getattr(bot, "choose_bfs_frontier_direction_from_map_bgr", None)
        if not callable(bfs_fn):
            return None
        res = bfs_fn(frame, 0, {}, t, return_debug=True, zones=zones, hsv=hsv)
    except Exception:
        return None
    if not isinstance(res, (tuple, list)) or len(res) != 5:
        return None
    _, dir_name, _, _, nav_debug = res
    if not isinstance(dir_name, str) or not dir_name or dir_name == "HOLD":
        return None
    if not isinstance(nav_debug, dict):
        return None
    goal_kind = nav_debug.get("goalKind")
    if goal_kind not in _VALID_GOAL_KINDS:
        return None
    path_img = nav_debug.get("pathImg")
    if not isinstance(path_img, (list, tuple)) or len(path_img) < 3:
        return None
    move_pt = _to_int_point(nav_debug.get("moveImg"))
    goal_pt = _to_int_point(nav_debug.get("goalImg"))
    origin_pt = _to_int_point(nav_debug.get("originImg")) or (int(PLAYER_POS[0]), int(PLAYER_POS[1]))
    if move_pt is None or goal_pt is None:
        return None
    if not (77 <= move_pt[0] <= 883 and 81 <= move_pt[1] <= 438):
        return None
    if not (77 <= goal_pt[0] <= 883 and 81 <= goal_pt[1] <= 438):
        return None
    move_dist = math.hypot(move_pt[0] - origin_pt[0], move_pt[1] - origin_pt[1])
    goal_dist = math.hypot(goal_pt[0] - origin_pt[0], goal_pt[1] - origin_pt[1])
    if move_dist < 20.0 or goal_dist < 36.0:
        return None
    render_info = nav_debug.get("renderInfo")
    if not isinstance(render_info, dict):
        return None
    used_ridge = render_info.get("usedTabRidge") is True
    wall_mask = render_info.get("wallMaskRoi")
    fog_mask = render_info.get("fogMaskRoi")
    wall_px = int(cv2.countNonZero(wall_mask)) if isinstance(wall_mask, np.ndarray) and wall_mask.ndim == 2 else None
    fog_px = int(cv2.countNonZero(fog_mask)) if isinstance(fog_mask, np.ndarray) and fog_mask.ndim == 2 else 0
    has_ridge = used_ridge and (wall_px is None or wall_px >= MIN_MAP_EVIDENCE_PIXELS)
    has_fog = fog_px >= MIN_MAP_EVIDENCE_PIXELS
    if not (has_ridge or has_fog):
        return None
    if not _point_safe(frame, bot, zones, move_pt, include_attack_mask=False, patch_radius=12):
        return None
    if not _point_safe(frame, bot, zones, goal_pt, include_attack_mask=False, patch_radius=0):
        return None
    return (move_pt[0] - origin_pt[0]) / move_dist, (move_pt[1] - origin_pt[1]) / move_dist


class OpportunityTracker:
    def __init__(
        self,
        *,
        min_duration: float = MIN_EPISODE_SECONDS,
        min_samples: int = MIN_INDEPENDENT_SAMPLES,
        min_sample_interval: float = DEFAULT_SAMPLE_INTERVAL,
        max_sample_gap: float = DEFAULT_MAX_SAMPLE_GAP,
        min_global_interval: float = DEFAULT_GLOBAL_INTERVAL,
        window_seconds: float = DEFAULT_WINDOW_SECONDS,
        max_offers_per_window: int = DEFAULT_MAX_OFFERS_PER_WINDOW,
        panel_veto: Any = None,
    ) -> None:
        self._min_duration = max(MIN_EPISODE_SECONDS, float(min_duration))
        self._min_samples = max(MIN_INDEPENDENT_SAMPLES, int(min_samples))
        self._min_sample_interval = max(0.05, float(min_sample_interval))
        self._max_sample_gap = max(self._min_duration, float(max_sample_gap))
        self._min_global_interval = max(0.0, float(min_global_interval))
        self._window_seconds = max(1.0, float(window_seconds))
        self._max_offers_per_window = max(1, int(max_offers_per_window))
        self._panel_veto = panel_veto
        self._offer_times: deque[float] = deque(maxlen=max(16, self._max_offers_per_window * 4))
        self.reset()

    def reset(self) -> None:
        self._last_t: float | None = None
        self._last_eval_t: float | None = None
        self._prev_frame: np.ndarray | None = None
        self._episode_emitted: bool = False
        self._full_digests: deque[bytes] = deque(maxlen=MAX_EPISODE_DIGESTS)
        self._field_digests: deque[bytes] = deque(maxlen=MAX_EPISODE_DIGESTS)
        self._prev_proj_centers: list[tuple[int, int]] = []
        self._prev_cues: list[Any] = []
        self._reset_attack()
        self._reset_evade()
        self._reset_move()

    def _reset_attack(self) -> None:
        self._attack_start: float | None = None
        self._attack_samples: int = 0

    def _reset_evade(self) -> None:
        self._evade_start: float | None = None
        self._evade_samples: int = 0
        self._evade_prev_bboxes: list[tuple[int, int, int, int]] = []

    def _reset_move(self) -> None:
        self._move_start: float | None = None
        self._move_samples: int = 0
        self._move_dir: tuple[float, float] | None = None

    def _prune_offers(self, t: float) -> None:
        cutoff = t - self._window_seconds
        while self._offer_times and (self._offer_times[0] <= cutoff or self._offer_times[0] > t):
            self._offer_times.popleft()

    def _next_allowed_time(self, t: float) -> float:
        self._prune_offers(t)
        if not self._offer_times:
            return -math.inf
        due = self._offer_times[-1] + self._min_global_interval
        if len(self._offer_times) >= self._max_offers_per_window:
            due = max(due, self._offer_times[0] + self._window_seconds)
        return due

    def _rate_limit_allows(self, t: float) -> bool:
        return t >= self._next_allowed_time(t)

    def _emit(self, feedback: Any, frame: np.ndarray, t: float, kind: str) -> str | None:
        if self._episode_emitted or kind not in OPPORTUNITY_KINDS:
            return None
        if not self._rate_limit_allows(t):
            return None
        offer_fn = getattr(feedback, "offer_opportunity", None)
        if not callable(offer_fn):
            self._episode_emitted = True
            return None
        try:
            accepted = offer_fn(frame, t, kind)
        except Exception:
            self._episode_emitted = True
            return None
        self._episode_emitted = True
        if accepted is False:
            return None
        self._offer_times.append(float(t))
        return kind

    def _update_evade(
        self,
        prev_frame: np.ndarray | None,
        frame: np.ndarray,
        t: float,
        hitting: list[dict[str, Any]] | None,
        shift: tuple[float, float, float] | None,
    ) -> bool:
        if not hitting:
            self._reset_evade()
            return False
        cur_bboxes = [item["bbox"] for item in hitting]
        if prev_frame is None or self._evade_start is None:
            self._evade_start = t
            self._evade_samples = 1
            self._evade_prev_bboxes = cur_bboxes
            return False
        svec = (shift[0], shift[1]) if shift is not None else (0.0, 0.0)
        dynamic = any(item["dynamic"] for item in hitting)
        if not dynamic:
            for bbox in cur_bboxes:
                if _roi_changed(prev_frame, frame, bbox, svec):
                    dynamic = True
                    break
        if not dynamic and self._evade_prev_bboxes:
            for cur in cur_bboxes:
                if all(sum(abs(a - b) for a, b in zip(cur, old)) >= 2 for old in self._evade_prev_bboxes):
                    dynamic = True
                    break
        self._evade_prev_bboxes = cur_bboxes
        if not dynamic:
            self._evade_start = t
            self._evade_samples = 1
            return False
        self._evade_samples += 1
        return self._evade_samples >= self._min_samples and (t - self._evade_start) >= self._min_duration

    def _update_attack(
        self,
        prev_frame: np.ndarray | None,
        frame: np.ndarray,
        t: float,
        bot: Any,
        zones: Any,
        ignore_mask: np.ndarray,
        safe_hp_boxes: list[dict[str, Any]],
        shift: tuple[float, float, float] | None,
    ) -> bool:
        if not safe_hp_boxes:
            self._reset_attack()
            return False
        if prev_frame is None:
            self._attack_start = t
            self._attack_samples = 1
            return False
        if shift is None:
            self._reset_attack()
            return False
        confirmed = _confirm_moving_enemy(prev_frame, frame, bot, zones, ignore_mask, safe_hp_boxes, shift)
        if not confirmed:
            self._attack_start = t
            self._attack_samples = 1
            return False
        if self._attack_start is None:
            self._attack_start = t
            self._attack_samples = 1
            return False
        self._attack_samples += 1
        return self._attack_samples >= self._min_samples and (t - self._attack_start) >= self._min_duration

    def _update_move(
        self,
        prev_frame: np.ndarray | None,
        frame: np.ndarray,
        hsv: np.ndarray,
        t: float,
        bot: Any,
        zones: Any,
        shift: tuple[float, float, float] | None,
        has_combat_or_hazard: bool,
    ) -> bool:
        if has_combat_or_hazard:
            self._reset_move()
            return False
        if prev_frame is not None:
            if shift is None or shift[2] > MAX_STATIONARY_SHIFT_PX:
                self._reset_move()
                return False
        direction = _extract_open_path(frame, hsv, t, bot, zones)
        if direction is None:
            self._reset_move()
            return False
        if self._move_start is None or prev_frame is None or self._move_dir is None:
            self._move_start = t
            self._move_samples = 1
            self._move_dir = direction
            return False
        dot = direction[0] * self._move_dir[0] + direction[1] * self._move_dir[1]
        if dot < 0.5:
            self._move_start = t
            self._move_samples = 1
            self._move_dir = direction
            return False
        self._move_samples += 1
        self._move_dir = direction
        return self._move_samples >= self._min_samples and (t - self._move_start) >= self._min_duration

    def observe(
        self,
        frame: Any,
        t: Any,
        *,
        bot: Any,
        feedback: Any,
        eligible: Any,
    ) -> str | None:
        if eligible is not True or bot is None or not _valid_frame(frame) or not _valid_time(t):
            self.reset()
            return None
        t = float(t)
        if self._last_t is not None:
            if t < self._last_t:
                self.reset()
                return None
            if t == self._last_t:
                return None
        self._last_t = t

        if self._episode_emitted:
            return None

        next_allowed = self._next_allowed_time(t)
        if t < next_allowed - self._min_duration:
            return None

        if self._last_eval_t is not None:
            gap = t - self._last_eval_t
            if gap > self._max_sample_gap:
                self.reset()
                self._last_t = t
            elif gap < self._min_sample_interval:
                if not _fast_hud_ok(frame, bot):
                    self.reset()
                return None

        if not _clean_hud_verified(frame, bot, panel_veto=self._panel_veto):
            self.reset()
            return None

        full_digest, field_digest = _frame_digests(frame)
        if full_digest in self._full_digests or field_digest in self._field_digests:
            return None

        zones = _get_zones(frame, bot)
        if zones is None or _player_on_waypoint(frame, bot, zones):
            self.reset()
            return None

        prev_frame = self._prev_frame
        dt = (t - self._last_eval_t) if self._last_eval_t is not None else 0.0
        shift: tuple[float, float, float] | None = None
        if prev_frame is not None:
            shift = _estimate_shift(prev_frame, frame, bot)
            if shift is not None and shift[2] > MAX_IDLE_CAMERA_SHIFT_PX:
                self.reset()
                return None

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        ignore_mask = _overlay_ignore_mask(bot)

        hitting, proj_centers, cues = _extract_hazards(
            frame,
            hsv,
            bot,
            zones,
            ignore_mask,
            self._prev_proj_centers,
            self._prev_cues,
            dt,
            (shift[0], shift[1]) if shift is not None else (0.0, 0.0),
        )
        hp_count, safe_hp_boxes = _extract_safe_hp_boxes(frame, bot, zones, ignore_mask)

        evade_ready = self._update_evade(prev_frame, frame, t, hitting, shift)
        attack_ready = self._update_attack(prev_frame, frame, t, bot, zones, ignore_mask, safe_hp_boxes, shift)
        has_combat_or_hazard = bool(hitting) or (hp_count is None) or (hp_count > 0) or bool(cues)
        move_ready = self._update_move(prev_frame, frame, hsv, t, bot, zones, shift, has_combat_or_hazard)

        self._last_eval_t = t
        self._prev_frame = frame.copy()
        self._full_digests.append(full_digest)
        self._field_digests.append(field_digest)
        self._prev_proj_centers = proj_centers
        self._prev_cues = cues

        if evade_ready:
            return self._emit(feedback, frame, t, "idle_evade")
        if attack_ready:
            return self._emit(feedback, frame, t, "idle_attack")
        if move_ready:
            return self._emit(feedback, frame, t, "idle_move")
        return None
