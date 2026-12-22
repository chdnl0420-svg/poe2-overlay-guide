from unittest.mock import patch

import numpy as np

from play_runtime.tab_atlas import TabAtlas


def step(shift, wall=False, global_match=False):
    atlas = TabAtlas()
    mask = np.zeros((96, 96), np.uint8)
    mask[:4] = 255
    assert atlas.observe(mask, (48, 48), None, 1)
    atlas.baked_walls[1024, 1034] = 255
    if wall:
        atlas.walls[1000:1050, 1033:1036] = 255
        atlas.trail[1024, 1034] = 255
    matches = [(0, 1, None, (32 + shift[0], 12))]
    if global_match:
        matches = [(0, 0, None, (0, 0)), (0, 1, None, (68, 48))]
    with patch("cv2.minMaxLoc", side_effect=matches), patch("play_runtime.tab_atlas.log_event"):
        assert atlas.observe(mask, (48, 48), shift, 3)
    assert atlas.position == (1044, 1024)
    return atlas


def test_continuous_step_clears_baked():
    atlas = step((-20, 0))
    assert atlas.trail[1024, 1034] and not atlas.baked_walls[1024, 1034]


def test_jump_global_and_wall_break_trail():
    for atlas in (step((-8, 0)), step((-20, 0), global_match=True), step((-20, 0), wall=True)):
        assert not atlas.trail[1024, 1034]
        assert atlas.baked_walls[1024, 1034]


def test_wall_wins_over_stale_trail_without_losing_bridge():
    atlas = TabAtlas()
    atlas.bounds = (900, 900, 1100, 1100)
    atlas.position = (1024, 1024)
    atlas.walls[950:970, 950:970] = 200
    atlas.trail[960, 940:980] = 255
    atlas.bridge_corridors[960, 960] = 255
    img = atlas.preview()
    assert not atlas.trail[960, 960]
    assert atlas.bridge_corridors[960, 960] and atlas.walls[960, 960] == 200
    assert tuple(img[60, 60]) == (215, 165, 90)
