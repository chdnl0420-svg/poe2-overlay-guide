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


def test_bgra_4channel_frame_produces_valid_route(monkeypatch):
    """Live Windows 4-channel BGRA capture frames must be converted to BGR and produce valid routes."""
    import numpy as np
    import minimap_stitcher

    wall_u8 = np.zeros((96, 96), dtype=np.uint8)
    wall_u8[20:24, 15:85] = 255
    wall_u8[72:76, 15:85] = 255
    wall_u8[20:76, 15:19] = 255
    fog_u8 = np.zeros((96, 96), dtype=np.uint8)
    fog_u8[28:68, 76:82] = 255

    seen_shapes = []

    def fake_extract(bgr):
        seen_shapes.append(bgr.shape)
        return wall_u8, fog_u8, True

    monkeypatch.setattr(minimap_stitcher, "extract_map_wall_and_fog_masks", fake_extract)

    bgra_frame = np.zeros((576, 960, 4), dtype=np.uint8)
    bgra_frame[:, :, 3] = 255  # Alpha channel

    tracker = VisionRouteMapTracker()
    obs = tracker.observe(bgra_frame, zone_id="bgra_zone", pid=1, timestamp_ms=1000.0)
    assert seen_shapes == [(576, 960, 3)]
    assert obs is not None
    assert obs.aligned is True
    assert obs.arrived is False
    assert obs.cost is not None and obs.cost > 1.5
    assert len(obs.directions) >= 2


def test_unified_96x96_grid_avoids_resolution_changed_between_stitcher_and_fallback(monkeypatch):
    """Switching between stitcher and fallback keeps a uniform 96x96 grid with no resolution_changed pause."""
    import minimap_stitcher

    wall_u8 = np.zeros((96, 96), dtype=np.uint8)
    wall_u8[20:24, 15:85] = 255
    wall_u8[72:76, 15:85] = 255
    fog_u8 = np.zeros((96, 96), dtype=np.uint8)

    use_stitcher = [True]

    def fake_extract(_frame):
        if use_stitcher[0]:
            return (wall_u8, fog_u8, False)
        return (np.zeros((96, 96), dtype=np.uint8), np.zeros((96, 96), dtype=np.uint8), False)

    monkeypatch.setattr(minimap_stitcher, "extract_map_wall_and_fog_masks", fake_extract)

    tracker = VisionRouteMapTracker()
    f = _make_minimap_frame(shift_x=0)
    obs0 = tracker.observe(f, zone_id="mix", pid=1, timestamp_ms=1000.0)
    assert obs0 is not None and obs0.aligned is True

    use_stitcher[0] = False
    obs1 = tracker.observe(f, zone_id="mix", pid=1, timestamp_ms=1100.0)
    assert obs1 is not None
    assert obs1.pause_reason != "resolution_changed"


def test_no_fog_goal_picks_6_to_12_cells_and_stitcher_accepts_12px_walls(monkeypatch):
    """When fog is absent, stitcher accepts >=12px walls and goal is >=6 cells away (not 1-step arrived)."""
    import minimap_stitcher

    wall_u8 = np.zeros((96, 96), dtype=np.uint8)
    # 14px wall strip far enough not to block interior
    wall_u8[16:18, 20:27] = 255  # 2*7 = 14px >= 12px
    fog_u8 = np.zeros((96, 96), dtype=np.uint8)

    monkeypatch.setattr(
        minimap_stitcher,
        "extract_map_wall_and_fog_masks",
        lambda _frame: (wall_u8, fog_u8, False),
    )

    tracker = VisionRouteMapTracker()
    obs = tracker.observe(np.zeros((576, 960, 3), dtype=np.uint8), zone_id="nofog", pid=1, timestamp_ms=1000.0)
    assert obs is not None
    assert obs.arrived is False
    assert obs.cost is not None and 6.0 <= obs.cost <= 13.0
    assert len(obs.directions) >= 2


def test_dark_floor_inside_walls_expands_while_unbordered_black_void_remains_blocked(monkeypatch):
    """Dark floor (<18) inside real walls expands past the 7x7 marker, while unbordered black void stays blocked."""
    import minimap_stitcher

    monkeypatch.setattr(
        minimap_stitcher,
        "extract_map_wall_and_fog_masks",
        lambda _frame: (np.zeros((96, 96), dtype=np.uint8), np.zeros((96, 96), dtype=np.uint8), False),
    )

    # 1) Real-like dark interior (gray ~8 inside walls, darker void outside)
    frame_dark = np.zeros((576, 960, 3), dtype=np.uint8)
    x0, y1 = int(round(960 * 826 / 960)), int(round(576 * 145 / 576))
    mini = np.zeros((y1, 960 - x0, 3), dtype=np.uint8)
    mini[20:120, 20:115] = (8, 8, 8)
    mini[20:22, 20:115] = (210, 210, 210)
    mini[118:120, 20:115] = (210, 210, 210)
    mini[20:120, 20:22] = (210, 210, 210)
    frame_dark[0:y1, x0:960] = mini

    tracker = VisionRouteMapTracker()
    obs_dark = tracker.observe(frame_dark, zone_id="dark_map", pid=1, timestamp_ms=1000.0)
    assert obs_dark is not None
    assert obs_dark.arrived is False
    assert obs_dark.cost is not None and obs_dark.cost > 1.5
    assert len(obs_dark.directions) >= 2

    # 2) Unbordered pure black void around center with stray edge wall -> must NOT mark void walkable
    frame_void = np.zeros((576, 960, 3), dtype=np.uint8)
    frame_void[0:2, x0 + 10 : x0 + 40] = (220, 220, 220)
    tracker2 = VisionRouteMapTracker()
    assert tracker2.observe(frame_void, zone_id="void_map", pid=1, timestamp_ms=1000.0) is None
