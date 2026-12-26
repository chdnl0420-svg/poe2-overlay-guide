"""Minimap/overlay-map alignment, occupancy graph, and fixed-goal routing (§6A)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import math
from typing import Any

import cv2
import numpy as np

_CELL_SIZE = 4
_GRID_SIZE = 96
_MIN_WALL_PIXELS = 18
_MIN_STITCHER_WALL_PIXELS = 12
_MAX_CAPTURE_GAP_MS = 600.0
_MAX_JUMP_PIXELS = 36.0
_MAX_ALIGN_RESIDUAL = 0.65
_ARRIVAL_COST_CELLS = 1.5
_MIN_BLOCKED_STREAK = 3
_MIN_FRONTIER_GOAL_CELLS = 4.0
_MIN_WALK_GOAL_CELLS = 6.0
_MAX_WALK_GOAL_CELLS = 12.0

# 8-way cell offsets mapped to PoE2 WASD action names
_DIRS_8 = (
    (1, 0, "move_right"),
    (-1, 0, "move_left"),
    (0, 1, "move_down"),
    (0, -1, "move_up"),
    (1, -1, "move_right+move_up"),
    (1, 1, "move_right+move_down"),
    (-1, -1, "move_left+move_up"),
    (-1, 1, "move_left+move_down"),
)


@dataclass(frozen=True)
class RouteMapObservation:
    goal_id: str
    position: tuple[int, int] | None
    goal: tuple[int, int] | None
    cost: float | None
    directions: tuple[str, ...]
    arrived: bool
    blocked: bool
    detour: bool
    confidence: float
    aligned: bool = True
    pause_reason: str = ""
    zone_id: str = ""
    frontier_new_cells: int = 0
    timestamp_ms: float = 0.0


def _as_bgr(frame: Any) -> np.ndarray | None:
    if not isinstance(frame, np.ndarray) or frame.ndim != 3:
        return None
    if frame.shape[2] == 4:
        return frame[:, :, :3]
    if frame.shape[2] != 3:
        return None
    return frame


def _extract_minimap_roi(frame: Any) -> np.ndarray | None:
    bgr = _as_bgr(frame)
    if bgr is None:
        return None
    h, w = bgr.shape[:2]
    if h < 120 or w < 200 or bgr.dtype != np.uint8:
        return None
    x0 = max(0, int(round(w * 826 / 960)))
    y1 = min(h, max(32, int(round(h * 145 / 576))))
    if w - x0 < 32 or y1 < 32:
        return None
    return bgr[0:y1, x0:w]


def _segment_from_stitcher(frame: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Use minimap_stitcher's PoE2 color-calibrated wall & fog masks (corner + Tab map)."""
    bgr = _as_bgr(frame)
    if bgr is None:
        return None
    try:
        import minimap_stitcher  # type: ignore

        extract_fn = getattr(minimap_stitcher, "extract_map_wall_and_fog_masks", None)
        if not callable(extract_fn):
            return None
        wall_u8, fog_u8, _is_tab = extract_fn(bgr)
    except Exception:
        return None

    if wall_u8 is None or fog_u8 is None:
        return None
    wall_raw_count = int((wall_u8 > 0).sum())
    fog_raw_count = int((fog_u8 > 0).sum())
    if wall_raw_count < _MIN_STITCHER_WALL_PIXELS and fog_raw_count < _MIN_WALL_PIXELS:
        return None

    # Resize to a uniform 96x96 grid for fast, consistent phase-correlation & BFS
    if wall_u8.shape[0] != _GRID_SIZE or wall_u8.shape[1] != _GRID_SIZE:
        wall_u8 = cv2.resize(wall_u8, (_GRID_SIZE, _GRID_SIZE), interpolation=cv2.INTER_AREA)
        fog_u8 = cv2.resize(fog_u8, (_GRID_SIZE, _GRID_SIZE), interpolation=cv2.INTER_AREA)

    h, w = wall_u8.shape[:2]
    cx, cy = w // 2, h // 2
    marker_mask = np.zeros((h, w), dtype=np.bool_)
    marker_mask[max(0, cy - 3) : min(h, cy + 4), max(0, cx - 3) : min(w, cx + 4)] = True

    walls = (wall_u8 > 0) & (~marker_mask)
    fog = (fog_u8 > 0) & (~walls) & (~marker_mask)

    # Walkable interior: non-wall pixels connected to player center, excluding fog exterior
    free_space = (~walls) & (~fog)
    free_space[cy, cx] = True
    walkable = np.zeros((h, w), dtype=np.bool_)
    num_labels, labels = cv2.connectedComponents(free_space.astype(np.uint8), connectivity=4)
    center_label = int(labels[cy, cx])
    if center_label > 0:
        walkable = labels == center_label

    kernel = np.ones((3, 3), dtype=np.uint8)
    if fog.any():
        near_fog = cv2.dilate(fog.astype(np.uint8), kernel, iterations=2).astype(np.bool_)
        frontier = walkable & near_fog
        # If fog is separated by a thin gap, pick walkable cells closest to fog
        if not frontier.any():
            near_fog_wide = cv2.dilate(fog.astype(np.uint8), kernel, iterations=5).astype(np.bool_)
            frontier = walkable & near_fog_wide
    else:
        frontier = np.zeros((h, w), dtype=np.bool_)

    conf = min(1.0, (wall_raw_count + fog_raw_count) / 120.0) if walkable.any() else 0.0
    if conf <= 0.0:
        return None
    return walls, walkable, frontier, float(conf)


def _center_component(mask: np.ndarray, cx: int, cy: int) -> np.ndarray:
    if not mask[cy, cx]:
        return np.zeros_like(mask, dtype=np.bool_)
    _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    center_label = int(labels[cy, cx])
    if center_label <= 0:
        return np.zeros_like(mask, dtype=np.bool_)
    return labels == center_label


def _enclosed_by_walls(walls: np.ndarray) -> np.ndarray:
    kernel = np.ones((3, 3), dtype=np.uint8)
    closed_walls = cv2.dilate(walls.astype(np.uint8), kernel, iterations=1) > 0
    free_mask = (~closed_walls).astype(np.uint8)
    _, labels = cv2.connectedComponents(free_mask, connectivity=4)
    border_labels = (
        set(labels[0, :].tolist())
        | set(labels[-1, :].tolist())
        | set(labels[:, 0].tolist())
        | set(labels[:, -1].tolist())
    )
    border_labels.discard(0)
    if not border_labels:
        return labels > 0
    return (labels > 0) & (~np.isin(labels, list(border_labels)))


def _segment_minimap(roi_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Separate walls, explored walkable interior, and fog boundary on a uniform 96x96 grid.

    Unbordered black void is NEVER marked walkable.
    """
    gray_raw = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    rh, rw = gray_raw.shape
    rcx, rcy = rw // 2, rh // 2

    raw_marker = np.zeros((rh, rw), dtype=np.bool_)
    raw_marker[max(0, rcy - 3) : min(rh, rcy + 4), max(0, rcx - 3) : min(rw, rcx + 4)] = True
    walls_raw = (gray_raw >= 155) & (~raw_marker)
    wall_count = int(walls_raw.sum())
    empty = np.zeros((_GRID_SIZE, _GRID_SIZE), dtype=np.bool_)
    if wall_count < _MIN_WALL_PIXELS:
        return empty, empty.copy(), empty.copy(), 0.0

    # Normalize fallback ROI to the same 96x96 grid as _segment_from_stitcher
    walls_u8 = cv2.resize(walls_raw.astype(np.uint8) * 255, (_GRID_SIZE, _GRID_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.resize(gray_raw, (_GRID_SIZE, _GRID_SIZE), interpolation=cv2.INTER_AREA)
    h = w = _GRID_SIZE
    cx = cy = _GRID_SIZE // 2

    marker_mask = np.zeros((h, w), dtype=np.bool_)
    marker_mask[cy - 3 : cy + 4, cx - 3 : cx + 4] = True
    walls = (walls_u8 > 32) & (~marker_mask)
    if int(walls.sum()) < 8:
        return empty, empty.copy(), empty.copy(), 0.0

    # Explored interior: dim non-black pixels (gray in [18, 154]) plus center marker area
    interior_cand = (((gray >= 18) & (gray < 155)) | marker_mask) & (~walls)
    walkable = _center_component(interior_cand, cx, cy)

    # When walls exist but dark floor (<18) traps flood-fill inside the center marker,
    # expand through wall-enclosed interior or dim real floor while still blocking pure black void (gray == 0).
    used_dark_floor = False
    if int((walkable & (~marker_mask)).sum()) < 48:
        enclosed = _enclosed_by_walls(walls)
        yy, xx = np.ogrid[:h, :w]
        center_bridge = (((xx - cx) ** 2 + (yy - cy) ** 2) <= 144) & (gray >= 1)
        dim_floor = (gray >= 2) & (~walls)
        has_dark_context = bool(enclosed[cy, cx] or gray[cy, cx] >= 1)
        if has_dark_context:
            used_dark_floor = True
            expanded = (interior_cand | enclosed | dim_floor | center_bridge) & (~walls)
            expanded[cy, cx] = True
            walkable = _center_component(expanded, cx, cy)
    if int((walkable & (~marker_mask)).sum()) == 0:
        walkable = np.zeros((h, w), dtype=np.bool_)

    # Fog / unexplored frontier: walkable pixels adjacent to unexplored void (not wall)
    void_thr = 4 if used_dark_floor else 18
    void_mask = (gray < void_thr) & (~walls) & (~marker_mask)
    kernel = np.ones((3, 3), dtype=np.uint8)
    near_void = cv2.dilate(void_mask.astype(np.uint8), kernel, iterations=1).astype(np.bool_)
    frontier = walkable & near_void

    conf = min(1.0, wall_count / 120.0) if walkable.any() else 0.0
    return walls, walkable, frontier, float(conf)


def _estimate_shift(prev_walls: np.ndarray, curr_walls: np.ndarray) -> tuple[float, float, float]:
    """Estimate world-space pixel displacement (dx, dy) via phase correlation on wall masks."""
    if prev_walls.shape != curr_walls.shape:
        return 0.0, 0.0, 1.0
    a = prev_walls.astype(np.float32)
    b = curr_walls.astype(np.float32)
    if a.sum() < _MIN_STITCHER_WALL_PIXELS or b.sum() < _MIN_STITCHER_WALL_PIXELS:
        return 0.0, 0.0, 1.0
    (shift_x, shift_y), response = cv2.phaseCorrelate(a, b)
    # Minimap shifts by (-dx, -dy) when player moves (+dx, +dy)
    dx = -float(shift_x)
    dy = -float(shift_y)
    residual = max(0.0, 1.0 - float(response))
    return dx, dy, residual


def _bfs_shortest_path(
    start: tuple[int, int],
    goal: tuple[int, int],
    walkable_cells: set[tuple[int, int]],
    wall_cells: set[tuple[int, int]],
) -> tuple[float | None, tuple[str, ...]]:
    """Compute shortest-path cost and ordered first-step directions on the fixed grid."""
    if start == goal:
        return 0.0, ()
    if goal in wall_cells:
        return None, ()

    # BFS from goal to compute exact distance-to-goal for start and all neighbors
    dist: dict[tuple[int, int], float] = {goal: 0.0}
    q = deque([goal])
    allowed = walkable_cells | {start, goal}
    while q:
        cx, cy = q.popleft()
        cd = dist[(cx, cy)]
        for ox, oy, _ in _DIRS_8:
            nx, ny = cx + ox, cy + oy
            nxt = (nx, ny)
            if nxt in wall_cells or nxt not in allowed:
                continue
            step = 1.4142 if (ox != 0 and oy != 0) else 1.0
            nd = cd + step
            if nd < dist.get(nxt, float("inf")):
                dist[nxt] = nd
                q.append(nxt)

    if start not in dist:
        return None, ()

    start_cost = dist[start]
    candidates: list[tuple[float, str]] = []
    sx, sy = start
    for ox, oy, name in _DIRS_8:
        nxt = (sx + ox, sy + oy)
        if nxt in dist and nxt not in wall_cells:
            step = 1.4142 if (ox != 0 and oy != 0) else 1.0
            score = dist[nxt] + step
            if dist[nxt] < start_cost + 0.5:
                candidates.append((score, name))
    candidates.sort(key=lambda item: item[0])
    ordered = tuple(name for _, name in candidates)
    return float(start_cost), ordered


class VisionRouteMapTracker:
    """Tracks aligned world position, persistent walkable graph, and fixed exploration goals."""

    def __init__(self, *, cell_size: int = _CELL_SIZE):
        self._cell_size = max(2, int(cell_size))
        self.reset("init")

    def reset(self, reason: str = "") -> None:
        self._context_key: tuple[str, int, str] | None = None
        self._goal_text: str = ""
        self._prev_walls: np.ndarray | None = None
        self._world_px: tuple[float, float] = (0.0, 0.0)
        self._walkable_cells: set[tuple[int, int]] = set()
        self._wall_cells: set[tuple[int, int]] = set()
        self._frontier_cells: set[tuple[int, int]] = set()
        self._goal_id: str = ""
        self._goal_cell: tuple[int, int] | None = None
        self._goal_seq: int = 0
        self._blocked_streak: int = 0
        self._align_lost_streak: int = 0
        self._last_cost: float | None = None
        self._best_cost_by_goal: dict[str, float] = {}
        self._last_reset_reason: str = reason

    def _issue_goal(self, pos: tuple[int, int], zone_id: str, instance_seed: str, goal_text: str) -> None:
        def dist(cell: tuple[int, int]) -> float:
            return math.hypot(cell[0] - pos[0], cell[1] - pos[1])

        def _pick_reachable(ordered_cands: list[tuple[int, int]]) -> tuple[int, int] | None:
            for cand in ordered_cands[:40]:
                cost, dirs = _bfs_shortest_path(pos, cand, self._walkable_cells, self._wall_cells)
                if cost is not None and dirs:
                    return cand
            return None

        chosen: tuple[int, int] | None = None
        frontier_cands = [c for c in self._frontier_cells if c in self._walkable_cells and c != pos]
        if frontier_cands:
            far = sorted([c for c in frontier_cands if dist(c) >= _MIN_FRONTIER_GOAL_CELLS], key=lambda c: (dist(c), c))
            near = sorted([c for c in frontier_cands if dist(c) < _MIN_FRONTIER_GOAL_CELLS], key=lambda c: (-dist(c), c))
            ordered_frontier = far + near
            chosen = _pick_reachable(ordered_frontier) or (ordered_frontier[0] if ordered_frontier else None)
        if chosen is None:
            walk_cands = [c for c in self._walkable_cells if c != pos]
            if not walk_cands:
                self._goal_cell = None
                self._goal_id = ""
                return
            mid = sorted([c for c in walk_cands if _MIN_WALK_GOAL_CELLS <= dist(c) <= _MAX_WALK_GOAL_CELLS], key=lambda c: (dist(c), c))
            rest = sorted([c for c in walk_cands if not (_MIN_WALK_GOAL_CELLS <= dist(c) <= _MAX_WALK_GOAL_CELLS)], key=lambda c: (-dist(c), c))
            ordered_walk = mid + rest
            chosen = _pick_reachable(ordered_walk) or ordered_walk[0]

        self._goal_seq += 1
        raw = f"{zone_id}|{instance_seed}|{goal_text}|{chosen[0]},{chosen[1]}|{self._goal_seq}"
        self._goal_id = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        self._goal_cell = chosen
        self._blocked_streak = 0

    def _stamp_roi(self, walls: np.ndarray, walkable: np.ndarray, frontier: np.ndarray) -> int:
        h, w = walls.shape
        cx, cy = w // 2, h // 2
        wx0, wy0 = self._world_px
        cs = self._cell_size
        before_frontier = len(self._walkable_cells)

        def _extract_cells(mask: np.ndarray) -> set[tuple[int, int]]:
            ys, xs = np.nonzero(mask)
            if ys.size == 0:
                return set()
            gx = np.floor((wx0 + (xs - cx)) / cs).astype(np.int32)
            gy = np.floor((wy0 + (ys - cy)) / cs).astype(np.int32)
            return set(zip(gx.tolist(), gy.tolist()))

        frame_walls = _extract_cells(walls)
        frame_walk = _extract_cells(walkable)
        frame_frontier = _extract_cells(frontier)

        # Clear stale wall cells that are now observed as clearly walkable (and not walls in this frame)
        newly_open = frame_walk - frame_walls
        if newly_open:
            self._wall_cells.difference_update(newly_open)

        self._wall_cells.update(frame_walls)
        self._walkable_cells.update(frame_walk)
        self._frontier_cells.update(frame_frontier)

        # Keep walkable and walls disjoint (current-frame walls win)
        self._walkable_cells.difference_update(self._wall_cells)
        self._frontier_cells.intersection_update(self._walkable_cells)
        return max(0, len(self._walkable_cells) - before_frontier)

    def observe(
        self,
        frame: Any,
        *,
        zone_id: str = "",
        pid: int = 0,
        instance_seed: str = "",
        goal_text: str = "",
        timestamp_ms: float = 0.0,
        capture_gap_ms: float = 0.0,
    ) -> RouteMapObservation | None:
        bgr = _as_bgr(frame)
        if bgr is None:
            return None
        seg = _segment_from_stitcher(bgr)
        if seg is not None:
            walls, walkable, frontier, conf = seg
        else:
            roi = _extract_minimap_roi(bgr)
            if roi is None:
                return None
            walls, walkable, frontier, conf = _segment_minimap(roi)
            if conf <= 0.0:
                return None

        ctx = (str(zone_id), int(pid), str(instance_seed))
        if self._context_key is not None and ctx != self._context_key:
            self.reset("instance_changed")
        self._context_key = ctx

        explicit_goal_changed = bool(self._goal_text and goal_text and goal_text != self._goal_text)
        if goal_text:
            self._goal_text = goal_text

        # Pause scoring on large capture gap
        if capture_gap_ms > _MAX_CAPTURE_GAP_MS:
            self._prev_walls = walls
            pos = (
                int(math.floor(self._world_px[0] / self._cell_size)),
                int(math.floor(self._world_px[1] / self._cell_size)),
            )
            return RouteMapObservation(
                goal_id=self._goal_id,
                position=pos,
                goal=self._goal_cell,
                cost=self._last_cost,
                directions=(),
                arrived=False,
                blocked=False,
                detour=False,
                confidence=conf,
                aligned=False,
                pause_reason="capture_gap",
                zone_id=zone_id,
                frontier_new_cells=0,
                timestamp_ms=timestamp_ms,
            )

        aligned = True
        pause_reason = ""
        if self._prev_walls is not None:
            if self._prev_walls.shape != walls.shape:
                aligned = False
                pause_reason = "resolution_changed"
            else:
                dx, dy, residual = _estimate_shift(self._prev_walls, walls)
                jump = math.hypot(dx, dy)
                if residual > _MAX_ALIGN_RESIDUAL:
                    aligned = False
                    pause_reason = "alignment_lost"
                elif jump > _MAX_JUMP_PIXELS:
                    aligned = False
                    pause_reason = "sudden_jump"
                else:
                    self._world_px = (self._world_px[0] + dx, self._world_px[1] + dy)
        self._prev_walls = walls

        pos = (
            int(math.floor(self._world_px[0] / self._cell_size)),
            int(math.floor(self._world_px[1] / self._cell_size)),
        )
        if not aligned:
            self._align_lost_streak += 1
            if self._align_lost_streak >= 3 and pause_reason in ("alignment_lost", "resolution_changed", "sudden_jump"):
                # Re-anchor on current extractor after repeated alignment failures to prevent permanent route freeze
                self._wall_cells.clear()
                self._align_lost_streak = 0
                aligned = True
                pause_reason = ""
            else:
                return RouteMapObservation(
                    goal_id=self._goal_id,
                    position=pos,
                    goal=self._goal_cell,
                    cost=self._last_cost,
                    directions=(),
                    arrived=False,
                    blocked=False,
                    detour=False,
                    confidence=conf,
                    aligned=False,
                    pause_reason=pause_reason,
                    zone_id=zone_id,
                    frontier_new_cells=0,
                    timestamp_ms=timestamp_ms,
                )
        else:
            self._align_lost_streak = 0

        new_cells = self._stamp_roi(walls, walkable, frontier)
        self._walkable_cells.add(pos)

        if explicit_goal_changed or self._goal_cell is None or not self._goal_id:
            self._issue_goal(pos, zone_id, instance_seed, self._goal_text)

        if self._goal_cell is None:
            return None

        cost, directions = _bfs_shortest_path(pos, self._goal_cell, self._walkable_cells, self._wall_cells)
        blocked = cost is None
        detour = False
        if blocked:
            self._blocked_streak += 1
            if self._blocked_streak >= _MIN_BLOCKED_STREAK:
                self._issue_goal(pos, zone_id, instance_seed, self._goal_text)
                if self._goal_cell is not None:
                    cost, directions = _bfs_shortest_path(pos, self._goal_cell, self._walkable_cells, self._wall_cells)
                    blocked = cost is None
                if blocked:
                    # Prune stale accumulated walls and re-stamp current frame so route never freezes with directions=()
                    self._wall_cells.clear()
                    self._stamp_roi(walls, walkable, frontier)
                    self._walkable_cells.add(pos)
                    self._issue_goal(pos, zone_id, instance_seed, self._goal_text)
                    if self._goal_cell is not None:
                        cost, directions = _bfs_shortest_path(pos, self._goal_cell, self._walkable_cells, self._wall_cells)
                        blocked = cost is None
        else:
            self._blocked_streak = 0
            if self._last_cost is not None and cost is not None and cost > self._last_cost + 0.5:
                detour = True

        arrived = bool(cost is not None and cost <= _ARRIVAL_COST_CELLS)
        if cost is not None:
            self._last_cost = cost
            prev_best = self._best_cost_by_goal.get(self._goal_id)
            if prev_best is None or cost < prev_best:
                self._best_cost_by_goal[self._goal_id] = cost

        return RouteMapObservation(
            goal_id=self._goal_id,
            position=pos,
            goal=self._goal_cell,
            cost=cost,
            directions=directions,
            arrived=arrived,
            blocked=blocked,
            detour=detour,
            confidence=conf,
            aligned=True,
            pause_reason="",
            zone_id=zone_id,
            frontier_new_cells=new_cells,
            timestamp_ms=timestamp_ms,
        )
