import unittest

import numpy as np

from play_runtime.branch_stack import BranchStack


class TestBranchStack(unittest.TestCase):
    def setUp(self):
        self.branch = BranchStack()

    @staticmethod
    def make_grid(height=41, width=51):
        shape = (height, width)
        return (
            np.zeros(shape, dtype=np.bool_),
            np.zeros(shape, dtype=np.uint8),
            np.zeros(shape, dtype=np.float32),
            np.zeros(shape, dtype=np.uint8),
        )

    def visit_grid(self, *cells, left=0, top=0):
        for x, y in cells:
            self.branch.visit((left + x * 4, top + y * 4))

    def make_junction(self):
        valid, free, score, trail = self.make_grid()

        # A three-cell-wide T junction with a visited stem and east arm.
        free[9:12, 3:48] = 255
        free[9:37, 24:27] = 255

        trail[9:37, 24:27] = 255
        trail[9:12, 25:40] = 255

        self.visit_grid(
            (25, 34),
            (25, 31),
            (25, 28),
            (25, 25),
            (25, 22),
            (25, 19),
            (25, 16),
            (25, 13),
            (25, 10),
            (28, 10),
            (31, 10),
            (34, 10),
            (37, 10),
        )

        valid[10, 5] = True
        score[10, 5] = 1000000.0

        valid[10, 46] = True
        score[10, 46] = 1.0

        return valid, free, score, trail

    def test_current_branch_beats_higher_score_behind(self):
        arrays = self.make_junction()

        self.assertEqual(
            self.branch.select(*arrays, (37, 10), 0, 0),
            (46, 10),
        )

    def test_backtrack_after_current_branch_exhaustion(self):
        valid, free, score, trail = self.make_junction()
        trail[9:12, 40:48] = 255

        self.assertEqual(
            self.branch.select(
                valid, free, score, trail, (37, 10), 0, 0
            ),
            (5, 10),
        )

    def test_backtrack_when_branch_has_no_valid_frontier(self):
        valid, free, score, trail = self.make_junction()
        valid[10, 46] = False

        self.assertEqual(
            self.branch.select(
                valid, free, score, trail, (37, 10), 0, 0
            ),
            (5, 10),
        )

    def test_no_selection_through_wall(self):
        valid, free, score, trail = self.make_grid()

        free[10, 3:31] = 255
        free[12, 3:31] = 255
        trail[10, 3:31] = 255

        self.visit_grid((10, 10), (13, 10), (16, 10))
        valid[12, 16] = True
        score[12, 16] = 100.0

        self.assertIsNone(
            self.branch.select(
                valid, free, score, trail, (16, 10), 0, 0
            )
        )

    def test_no_local_jump_across_globally_connected_wall(self):
        valid, free, score, trail = self.make_grid()

        free[10, 3:31] = 255
        free[12, 3:31] = 255
        free[10:13, 3] = 255
        trail[10, 3:31] = 255
        trail[11, 3] = 255

        self.visit_grid((10, 10), (13, 10), (16, 10))
        valid[12, 16] = True
        score[12, 16] = 100.0

        self.assertIsNone(
            self.branch.select(
                valid, free, score, trail, (16, 10), 0, 0
            )
        )

    def test_unreachable_deep_breadcrumb_is_skipped(self):
        valid, free, score, trail = self.make_grid()

        free[10, 3:20] = 255
        free[10, 25:46] = 255
        trail[10, 9:14] = 255
        trail[10, 30:35] = 255

        self.visit_grid((10, 10), (13, 10), (31, 10), (34, 10))

        valid[10, 18] = True
        score[10, 18] = 1.0
        valid[10, 43] = True
        score[10, 43] = 10000.0

        self.assertEqual(
            self.branch.select(
                valid, free, score, trail, (13, 10), 0, 0
            ),
            (18, 10),
        )

    def test_diagonal_contact_does_not_connect_components(self):
        valid, free, score, trail = self.make_grid()

        free[10, 4:14] = 255
        free[11, 14:26] = 255
        trail[10, 4:11] = 255

        self.visit_grid((7, 10), (10, 10))
        valid[10, 13] = True
        score[10, 13] = 1.0
        valid[11, 24] = True
        score[11, 24] = 10000.0

        self.assertEqual(
            self.branch.select(
                valid, free, score, trail, (10, 10), 0, 0
            ),
            (13, 10),
        )

    def test_original_score_has_priority_within_branch(self):
        valid, free, score, trail = self.make_junction()
        valid[10, 41] = True
        score[10, 41] = 2.0

        self.assertEqual(
            self.branch.select(
                valid, free, score, trail, (37, 10), 0, 0
            ),
            (41, 10),
        )

    def test_equal_score_prefers_deeper_frontier(self):
        valid, free, score, trail = self.make_junction()
        valid[10, 41] = True
        score[10, 41] = score[10, 46]

        self.assertEqual(
            self.branch.select(
                valid, free, score, trail, (37, 10), 0, 0
            ),
            (46, 10),
        )

    def test_visited_and_impassable_candidates_are_ignored(self):
        valid, free, score, trail = self.make_junction()

        valid[10, 38] = True
        score[10, 38] = 10000000.0
        valid[8, 37] = True
        score[8, 37] = 20000000.0

        self.assertEqual(
            self.branch.select(
                valid, free, score, trail, (37, 10), 0, 0
            ),
            (46, 10),
        )

    def test_visited_threshold_is_strict(self):
        valid, free, score, trail = self.make_grid()

        free[10, 5:25] = 1
        trail[10, 5:14] = 255
        trail[10, 14] = 40
        self.visit_grid((10, 10), (13, 10))

        valid[10, 14] = True
        score[10, 14] = 10.0

        self.assertEqual(
            self.branch.select(
                valid, free, score, trail, (13, 10), 0, 0
            ),
            (14, 10),
        )

        trail[10, 14] = 41

        self.assertIsNone(
            self.branch.select(
                valid, free, score, trail, (13, 10), 0, 0
            )
        )

    def test_no_branch_touches_breadcrumbs(self):
        valid, free, score, trail = self.make_grid()

        free[10, 3:45] = 255
        trail[10, 3:30] = 255
        valid[10, 40] = True

        self.visit_grid((10, 10), (13, 10))

        self.assertIsNone(
            self.branch.select(
                valid, free, score, trail, (13, 10), 0, 0
            )
        )

    def test_short_stack_returns_none(self):
        arrays = self.make_grid()
        valid, free, score, trail = arrays
        free[:] = 255
        valid[10, 15] = True

        self.assertIsNone(self.branch.select(*arrays, (10, 10), 0, 0))

        self.visit_grid((10, 10))

        self.assertIsNone(self.branch.select(*arrays, (10, 10), 0, 0))

    def test_empty_frontiers_return_none(self):
        valid, free, score, trail = self.make_junction()
        valid[:] = False

        self.assertIsNone(
            self.branch.select(
                valid, free, score, trail, (37, 10), 0, 0
            )
        )

    def test_invalid_start_returns_none(self):
        arrays = self.make_junction()

        self.assertIsNone(self.branch.select(*arrays, (-1, 10), 0, 0))
        self.assertIsNone(self.branch.select(*arrays, (51, 10), 0, 0))
        self.assertIsNone(self.branch.select(*arrays, (0, 0), 0, 0))

    def test_visit_spacing_and_loop_erasure(self):
        self.branch.visit((0, 0))
        self.branch.visit((11, 0))
        self.assertEqual(self.branch.stack, [(0, 0)])

        self.branch.visit((12, 0))
        self.branch.visit((24, 0))
        self.branch.visit((24, 12))
        self.branch.visit((12, 12))

        self.assertEqual(len(self.branch.stack), 5)

        self.branch.visit((12, 4))

        self.assertEqual(self.branch.stack, [(0, 0), (12, 0)])

        self.branch.visit((0, 0))

        self.assertEqual(self.branch.stack, [(0, 0)])

    def test_loop_erasure_includes_eight_pixel_boundary(self):
        self.branch.visit((0, 0))
        self.branch.visit((12, 0))
        self.branch.visit((24, 0))
        self.branch.visit((12, 8))

        self.assertEqual(self.branch.stack, [(0, 0), (12, 0)])

    def test_stack_cap_and_clear(self):
        for i in range(350):
            self.branch.visit((i * 12, 0))

        self.assertEqual(len(self.branch.stack), 300)
        self.assertEqual(self.branch.stack[0], (50 * 12, 0))
        self.assertEqual(self.branch.stack[-1], (349 * 12, 0))

        self.branch.clear()
        self.assertEqual(self.branch.stack, [])

    def test_shift_rebases_world_breadcrumbs(self):
        arrays = self.make_junction()
        original = self.branch.stack.copy()

        self.branch.shift((103, -57))

        self.assertEqual(
            self.branch.stack,
            [(x + 103, y - 57) for x, y in original],
        )
        self.assertEqual(
            self.branch.select(*arrays, (37, 10), 103, -57),
            (46, 10),
        )

        self.branch.shift((-103, 57))
        self.assertEqual(self.branch.stack, original)

    def test_map_expansion_with_changed_grid_origin(self):
        arrays = self.make_junction()
        expanded = tuple(
            np.pad(array, ((7, 3), (11, 5)), mode="constant")
            for array in arrays
        )

        self.assertEqual(
            self.branch.select(*expanded, (48, 17), -44, -28),
            (57, 17),
        )

    def test_select_preserves_inputs_and_stack(self):
        arrays = self.make_junction()
        originals = tuple(array.copy() for array in arrays)
        original_stack = self.branch.stack.copy()

        for array in arrays:
            array.flags.writeable = False

        result = self.branch.select(*arrays, (37, 10), 0, 0)

        self.assertEqual(result, (46, 10))
        self.assertEqual(self.branch.stack, original_stack)

        for array, original in zip(arrays, originals):
            np.testing.assert_array_equal(array, original)


if __name__ == "__main__":
    unittest.main()


def test_nearest_fog_candidates():
    import numpy as np
    from play_runtime.tab_atlas import nearest_fog_candidates, walking_distance

    valid = np.ones((2, 4), dtype=bool)
    valid[1, 3] = False
    fog_band = np.ones_like(valid)
    fog_band[0, 2] = False
    cost = np.array([
        [np.inf, 1, 2, 4],
        [4, 7, np.nan, 0],
    ], dtype=float)
    trail = np.zeros_like(valid, dtype=np.uint8)
    trail[0, 1] = 41
    trail[1, 0] = 40

    expected = np.zeros_like(valid)
    expected[0, 3] = True
    expected[1, 0] = True
    result = nearest_fog_candidates(valid, fog_band, cost, trail)
    assert result.dtype == np.bool_
    np.testing.assert_array_equal(result, expected)

    np.testing.assert_array_equal(
        nearest_fog_candidates(valid, np.zeros_like(valid), cost, trail),
        valid,
    )
    np.testing.assert_array_equal(
        nearest_fog_candidates(valid, fog_band, cost, np.full_like(trail, 41)),
        valid,
    )
    np.testing.assert_array_equal(
        nearest_fog_candidates(valid, fog_band, np.full_like(cost, np.inf), trail),
        valid,
    )

    free = np.zeros((11, 11), dtype=np.uint8)
    free[1:10, 1:10] = 255
    free[1:9, 4] = 0
    start_xy = (3, 2)
    near_xy = (5, 2)
    far_xy = (3, 7)

    targets = np.zeros_like(free)
    targets[near_xy[1], near_xy[0]] = 255
    targets[far_xy[1], far_xy[0]] = 255
    cost = walking_distance(free, start_xy, targets)

    near_cost = cost[near_xy[1], near_xy[0]]
    far_cost = cost[far_xy[1], far_xy[0]]
    assert np.isfinite(near_cost) and np.isfinite(far_cost)
    assert np.linalg.norm(np.subtract(near_xy, start_xy)) < np.linalg.norm(
        np.subtract(far_xy, start_xy)
    )
    assert far_cost < near_cost

    valid = free.astype(bool)
    fog_band = targets.astype(bool)
    trail = np.zeros_like(free)
    expected = np.zeros_like(valid)
    expected[far_xy[1], far_xy[0]] = True
    np.testing.assert_array_equal(
        nearest_fog_candidates(valid, fog_band, cost, trail),
        expected,
    )


def test_recovery_step(monkeypatch):
    from types import SimpleNamespace

    import numpy as np
    from play_runtime import poe2_local_reflex_bot as b

    frame = np.zeros((600, 800, 3), dtype=np.uint8)
    origin = (400, 300)
    detour_pt = (450, 320)
    now = 100.0
    wall_mask = np.zeros((600, 800), dtype=np.uint8)

    nav = {
        "originImg": origin,
        "pathImg": [origin, (500, 300)],
        "goalImg": (600, 300),
        "frontierImg": [(550, 300)],
        "questExit": None,
        "renderInfo": {
            "usedTabRidge": True,
            "wallMaskRoi": wall_mask,
            "roiRect": (0, 0, 800, 600),
        },
    }
    analysis = SimpleNamespace(
        boxes=[],
        danger=False,
        navigation=nav,
    )
    detour_calls = []
    segment_calls = []

    def detour(current_analysis, current_time):
        detour_calls.append((current_analysis, current_time))
        return detour_pt

    vision = SimpleNamespace(
        no_path_streak=3,
        navigation_paused=False,
        blocked_until={},
        detour=detour,
    )

    def clear_segment(start, end, mask, offset):
        assert start == origin
        assert mask is wall_mask
        assert offset == (0, 0)
        segment_calls.append(end)
        return True

    monkeypatch.setattr(b, "safe_move_point", lambda a, pt: True)
    monkeypatch.setattr(b, "ground_label_at", lambda f, pt: False)
    monkeypatch.setattr(b, "_map_step", lambda n, start, pt: pt)
    monkeypatch.setattr(b, "_clear_segment", clear_segment)
    monkeypatch.setattr(b, "_nearest_explore_dir_idx", lambda dx, dy: 0)

    assert b.recovery_step(vision, analysis, frame, now) == detour_pt
    assert detour_calls == [(analysis, now)]
    assert segment_calls == [detour_pt]

    monkeypatch.setattr(
        b, "_clear_segment", lambda start, end, mask, offset: end != detour_pt
    )
    assert b.recovery_step(vision, analysis, frame, now) == (472, 300)

    monkeypatch.setattr(b, "_clear_segment", lambda *args: False)
    assert b.recovery_step(vision, analysis, frame, now) is None

    monkeypatch.setattr(b, "_clear_segment", clear_segment)
    monkeypatch.setattr(b, "safe_move_point", lambda a, pt: False)
    assert b.recovery_step(vision, analysis, frame, now) is None

    monkeypatch.setattr(b, "safe_move_point", lambda a, pt: True)
    monkeypatch.setattr(b, "ground_label_at", lambda f, pt: True)
    assert b.recovery_step(vision, analysis, frame, now) is None

    monkeypatch.setattr(b, "ground_label_at", lambda f, pt: False)
    vision.blocked_until[0] = now + 10
    assert b.recovery_step(vision, analysis, frame, now) is None
    vision.blocked_until.clear()

    detour_calls.clear()
    analysis.boxes = [(350, 250, 380, 280)]
    assert b.recovery_step(vision, analysis, frame, now) is None

    analysis.boxes = []
    analysis.danger = True
    assert b.recovery_step(vision, analysis, frame, now) is None

    analysis.danger = False
    vision.no_path_streak = 2
    assert b.recovery_step(vision, analysis, frame, now) is None

    vision.no_path_streak = 3
    vision.navigation_paused = True
    assert b.recovery_step(vision, analysis, frame, now) is None

    vision.navigation_paused = False
    nav["questExit"] = (500, 300)
    assert b.recovery_step(vision, analysis, frame, now) is None

    nav["questExit"] = None
    nav["renderInfo"]["usedTabRidge"] = False
    assert b.recovery_step(vision, analysis, frame, now) is None
    assert detour_calls == []


def test_origin_artifact():
    import cv2
    from play_runtime.tab_atlas import mask_origin_artifact

    origin = (335, 200)
    tile = np.zeros((400, 670), dtype=np.uint8)
    cv2.circle(tile, origin, 5, 100, -1)
    tile[150:250, 400] = 255
    tile[200, 341] = 120

    assert mask_origin_artifact(tile, origin) is True
    assert tile[200, 335] == 0
    assert tile[200, 340] == 0
    assert tile[200, 341] == 120
    assert np.all(tile[150:250, 400] == 255)
    assert mask_origin_artifact(tile, origin) is False

    tile.fill(0)
    tile[200, 300:370] = 100
    before = tile.copy()

    assert mask_origin_artifact(tile, origin) is False
    np.testing.assert_array_equal(tile, before)

    tile.fill(0)
    tile[199:202, 334:337] = [
        [55, 55, 55],
        [55, 255, 54],
        [0, 0, 0],
    ]
    before = tile.copy()

    assert mask_origin_artifact(tile, origin) is False
    np.testing.assert_array_equal(tile, before)

    tile[200, 336] = 55
    assert mask_origin_artifact(tile, origin) is True
    assert not np.any(tile)
