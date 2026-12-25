import numpy as np

from play_runtime.vision_route_map import RouteMapObservation, VisionRouteMapTracker


def _make_minimap_frame(
    *,
    width: int = 960,
    height: int = 576,
    shift_x: int = 0,
    shift_y: int = 0,
    zoom: float = 1.0,
    corridor: str = "horizontal",
    block_corridor: bool = False,
    open_void_only: bool = False,
    blank: bool = False,
) -> np.ndarray:
    """Create a synthetic 960x576 BGR frame with a realistic PoE2-style top-right minimap."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    if blank:
        return frame

    # Minimap ROI on 960x576 is x:826..960 (134px), y:0..145 (145px)
    x0, x1 = int(round(width * 826 / 960)), width
    y0, y1 = 0, int(round(height * 145 / 576))
    roi_w, roi_h = x1 - x0, y1 - y0
    mini = np.zeros((roi_h, roi_w, 3), dtype=np.uint8)

    if open_void_only:
        # Pure black void with no wall outlines -> must NOT be treated as walkable
        frame[y0:y1, x0:x1] = mini
        return frame

    cx, cy = roi_w // 2, roi_h // 2
    half_h = max(4, int(round(12 * zoom)))
    corridor_len = max(16, int(round(48 * zoom)))

    # Draw explored interior (dim gray-blue) and bright cyan-white wall outlines
    # Shifted by (-shift_x, -shift_y) as player moves (+shift_x, +shift_y)
    left = max(2, cx - 18 - shift_x)
    right = min(roi_w - 3, cx + corridor_len - shift_x)
    top = max(2, cy - half_h - shift_y)
    bottom = min(roi_h - 3, cy + half_h - shift_y)

    if corridor == "horizontal" and right > left + 4 and bottom > top + 4:
        # Explored interior
        mini[top + 1 : bottom, left + 1 : right] = (42, 36, 30)
        # Top and bottom walls (bright PoE2 minimap outline)
        mini[top : top + 2, left:right] = (235, 215, 190)
        mini[bottom - 1 : bottom + 1, left:right] = (235, 215, 190)
        # Left wall (closed behind player); right end is open to fog frontier!
        mini[top : bottom + 1, left : left + 2] = (235, 215, 190)
        if block_corridor:
            wall_x = min(right - 2, cx + 6 - shift_x)
            if wall_x > left + 2:
                mini[top : bottom + 1, wall_x : wall_x + 2] = (235, 215, 190)

    # Static player cross marker at minimap center (must not be mistaken for world motion)
    mini[cy - 2 : cy + 3, cx] = (255, 255, 255)
    mini[cy, cx - 2 : cx + 3] = (255, 255, 255)

    frame[y0:y1, x0:x1] = mini
    return frame


def test_blank_or_unbordered_black_void_returns_none():
    tracker = VisionRouteMapTracker()
    assert tracker.observe(None) is None
    assert tracker.observe(_make_minimap_frame(blank=True), zone_id="z1", pid=1) is None
    # Unbordered black void must never be treated as walkable
    assert tracker.observe(_make_minimap_frame(open_void_only=True), zone_id="z1", pid=1) is None


def test_minimap_alignment_tracks_world_movement_and_keeps_goal_id():
    tracker = VisionRouteMapTracker()
    f0 = _make_minimap_frame(shift_x=0, shift_y=0)
    obs0 = tracker.observe(f0, zone_id="map_a", pid=100, instance_seed="s1", goal_text="사냥", timestamp_ms=1000.0)
    assert isinstance(obs0, RouteMapObservation)
    assert obs0.aligned is True
    assert obs0.goal_id != ""
    assert obs0.goal is not None
    assert obs0.cost is not None and obs0.cost > 0
    assert len(obs0.directions) >= 1
    assert "move_right" in obs0.directions[0]

    # Moving right shifts minimap left by 8px -> world position advances right, goal_id stays identical
    f1 = _make_minimap_frame(shift_x=8, shift_y=0)
    obs1 = tracker.observe(f1, zone_id="map_a", pid=100, instance_seed="s1", goal_text="사냥", timestamp_ms=1150.0)
    assert obs1 is not None
    assert obs1.aligned is True
    assert obs1.goal_id == obs0.goal_id
    assert obs1.goal == obs0.goal
    assert obs1.position != obs0.position
    assert obs1.cost is not None and obs1.cost < obs0.cost


def test_capture_gap_and_instance_change_pause_and_reset():
    tracker = VisionRouteMapTracker()
    f0 = _make_minimap_frame(shift_x=0)
    obs0 = tracker.observe(f0, zone_id="map_a", pid=100, instance_seed="s1", goal_text="사냥", timestamp_ms=1000.0)
    assert obs0 is not None and obs0.aligned is True

    # Large capture gap must pause scoring
    f1 = _make_minimap_frame(shift_x=6)
    obs_gap = tracker.observe(
        f1,
        zone_id="map_a",
        pid=100,
        instance_seed="s1",
        goal_text="사냥",
        timestamp_ms=2500.0,
        capture_gap_ms=1500.0,
    )
    assert obs_gap is not None
    assert obs_gap.aligned is False
    assert obs_gap.pause_reason == "capture_gap"

    # Instance seed change must reset graph and issue a new goal_id
    obs_new = tracker.observe(f0, zone_id="map_a", pid=100, instance_seed="s2", goal_text="사냥", timestamp_ms=2650.0)
    assert obs_new is not None
    assert obs_new.goal_id != obs0.goal_id


def test_explicit_goal_text_change_replaces_goal_id():
    tracker = VisionRouteMapTracker()
    f0 = _make_minimap_frame(shift_x=0)
    obs0 = tracker.observe(f0, zone_id="map_a", pid=100, instance_seed="s1", goal_text="사냥", timestamp_ms=1000.0)
    obs1 = tracker.observe(f0, zone_id="map_a", pid=100, instance_seed="s1", goal_text="보스 처치", timestamp_ms=1150.0)
    assert obs0 is not None and obs1 is not None
    assert obs1.goal_id != obs0.goal_id


def test_poe2_tab_map_colors_with_yellow_zone_text_produces_valid_route(monkeypatch):
    """PoE2 Tab map (lavender walls + cyan fog + top-right yellow zone text) yields cost > 1.5 & 2+ directions."""
    import numpy as np
    import minimap_stitcher

    # Provide a calibrated 96x96 PoE2 Tab map wall/fog mask pair (corridor with fog on the right)
    wall_u8 = np.zeros((96, 96), dtype=np.uint8)
    wall_u8[20:24, 15:85] = 255
    wall_u8[72:76, 15:85] = 255
    wall_u8[20:76, 15:19] = 255
    fog_u8 = np.zeros((96, 96), dtype=np.uint8)
    fog_u8[28:68, 76:82] = 255

    monkeypatch.setattr(
        minimap_stitcher,
        "extract_map_wall_and_fog_masks",
        lambda _frame: (wall_u8, fog_u8, True),
    )

    frame = np.zeros((576, 960, 3), dtype=np.uint8)
    frame[20:60, 760:940] = (40, 200, 230)  # Top-right yellow zone text

    tracker = VisionRouteMapTracker()
    obs = tracker.observe(frame, zone_id="tab_zone", pid=1, timestamp_ms=1000.0)
    assert obs is not None
    assert obs.aligned is True
    assert obs.arrived is False
    assert obs.cost is not None and obs.cost > 1.5
    assert len(obs.directions) >= 2
