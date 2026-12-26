from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from play_runtime import vision_route_map as vrm
from play_runtime import vision_session as vs


def test_stamp_roi_new_walkable_clears_stale_wall() -> None:
    tracker = vrm.VisionRouteMapTracker(cell_size=4)
    h, w = 40, 40
    walls_1 = np.zeros((h, w), dtype=np.uint8)
    walk_1 = np.zeros((h, w), dtype=np.uint8)
    front_1 = np.zeros((h, w), dtype=np.uint8)
    # Mark center-right strip as wall on frame 1
    walls_1[18:22, 22:26] = 255
    walk_1[18:22, 16:22] = 255
    tracker._stamp_roi(walls_1, walk_1, front_1)
    assert (0, 0) in tracker._wall_cells or (1, 0) in tracker._wall_cells
    stale_wall = next(iter(tracker._wall_cells))

    # Frame 2 observes the exact same cells as walkable (no wall there)
    walls_2 = np.zeros((h, w), dtype=np.uint8)
    walk_2 = np.zeros((h, w), dtype=np.uint8)
    front_2 = np.zeros((h, w), dtype=np.uint8)
    walk_2[18:22, 22:26] = 255
    tracker._stamp_roi(walls_2, walk_2, front_2)
    assert stale_wall not in tracker._wall_cells
    assert stale_wall in tracker._walkable_cells


def test_issue_goal_prefers_bfs_reachable_over_closer_blocked_frontier() -> None:
    tracker = vrm.VisionRouteMapTracker(cell_size=4)
    pos = (0, 0)
    # Reachable corridor going east: (0,0) -> (1,0) -> ... -> (6,0)
    for x in range(0, 7):
        tracker._walkable_cells.add((x, 0))
    # Unreachable island to the west separated by a wall at (-1, 0)
    tracker._wall_cells.update({(-1, -1), (-1, 0), (-1, 1)})
    tracker._walkable_cells.add((-5, 0))
    tracker._frontier_cells.add((-5, 0))  # closer (dist=5 >= _MIN_FRONTIER_GOAL_CELLS), but UNREACHABLE!
    tracker._frontier_cells.add((6, 0))   # farther (dist=6), REACHABLE!

    tracker._issue_goal(pos, "zone_a", "seed1", "explore")
    assert tracker._goal_cell == (6, 0)
    cost, dirs = vrm._bfs_shortest_path(pos, tracker._goal_cell, tracker._walkable_cells, tracker._wall_cells)
    assert cost is not None and len(dirs) > 0


def test_healthy_supports_relaxed_overlay_max_age_while_keeping_default(tmp_path: Path) -> None:
    hb = tmp_path / "overlay_heartbeat.json"
    ts_2s_ago = time.time() - 2.0
    hb.write_text(json.dumps({"pid": os.getpid(), "running": True, "ts": ts_2s_ago}), encoding="utf-8")
    os.utime(hb, (ts_2s_ago, ts_2s_ago))
    read_fn = lambda p: json.loads(p.read_text(encoding="utf-8"))

    # Default (1.25s) remains False for backward compatibility
    assert vs._healthy(read_fn, hb, os.getpid()) is False
    # Relaxed overlay heartbeat (3.0s) accepts transient 2.0s stall
    assert vs._healthy(read_fn, hb, os.getpid(), max_age=3.0) is True


def test_refresh_hud_diag_clears_stale_failure_on_healthy_frame(tmp_path: Path) -> None:
    diag = vs._SessionDiag(tmp_path, preview=False, practice=True)
    # Simulate stale loading-screen failure recorded earlier
    diag.record_hud_diag({"hud": False, "mean": 16.6, "hp": 0.0, "detail": "HUD 미감지"})
    assert diag._hud_diag["hud"] is False

    class _FakeBot:
        @staticmethod
        def diagnose_ingame_hud_bgr(_frame):
            return {"hud": True, "mean": 62.4, "l_dom": 0.91}

        @staticmethod
        def estimate_hp_mp_ratio_bgr(_frame):
            return 0.94, 0.88

    frame = np.zeros((576, 960, 3), dtype=np.uint8)
    updated_at = vs._maybe_refresh_healthy_hud_diag(
        diag, _FakeBot, frame, zone_kind="combat", now_mono=10.0, last_refresh_mono=0.0
    )
    assert updated_at == 10.0
    assert diag._hud_diag["hud"] is True
    assert diag._hud_diag["hp"] == 0.94
    assert diag._hud_diag["detail"] == ""
    diag.close()
