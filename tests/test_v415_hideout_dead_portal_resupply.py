from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import cv2
import numpy as np

from play_runtime.vision_expedition import Expedition
from play_runtime.vision_score_run import ScoreRun
from play_runtime.vision_score_scene import Option, Reader, Scene, Target, options

LIVE_V415_IMG = Path(r"C:\Users\NX3GAMES\.gemini\antigravity\brain\c941de0d-bf57-4d0a-8482-387436fff5c8\scratch\v415_live_now.jpg")


class TestV415HideoutDeadPortalResupply(unittest.TestCase):
    def _make_run(self, td: str) -> ScoreRun:
        enc = SimpleNamespace(encode=lambda frame: [0.02] * 96)
        run = ScoreRun(Path(td), enc, "v415_test")
        run.book.private_hub = "HideoutShrine:1"
        return run

    def test_atlas_bag_unmarked_twice_resets_supplied_for_stash_resupply(self) -> None:
        frame = np.full((576, 960, 3), 25, np.uint8)
        with tempfile.TemporaryDirectory() as td:
            run = self._make_run(td)
            try:
                run.book.supplied = True
                atlas_empty = Scene("atlas", (Target("close", (600, 18)), Target("node", (420, 220))), signals=("atlas", "bag_unmarked"))

                run.offer(
                    frame,
                    scene=atlas_empty,
                    captured=10.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=("move_right",),
                )
                self.assertTrue(run.book.supplied)

                run.offer(
                    frame,
                    scene=atlas_empty,
                    captured=11.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=("move_right",),
                )
                self.assertFalse(run.book.supplied)
            finally:
                run.close()

    def test_atlas_neutral_or_non_depleted_frame_resets_depleted_streak(self) -> None:
        frame = np.full((576, 960, 3), 25, np.uint8)
        with tempfile.TemporaryDirectory() as td:
            run = self._make_run(td)
            try:
                run.book.supplied = True
                atlas_empty = Scene("atlas", (Target("close", (600, 18)),), signals=("atlas", "bag_unmarked"))
                atlas_neutral = Scene("atlas", (Target("close", (600, 18)),), signals=("atlas",))
                atlas_occupied = Scene("atlas", (Target("close", (600, 18)),), signals=("atlas", "occupied"))

                run.offer(frame, scene=atlas_empty, captured=10.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=())
                self.assertEqual(run._depleted_streak, 1)

                # 중립 atlas 프레임은 streak를 0으로 리셋해 뒤이은 단일 프레임과 엮이지 않는다.
                run.offer(frame, scene=atlas_neutral, captured=11.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=())
                self.assertEqual(run._depleted_streak, 0)
                self.assertTrue(run.book.supplied)

                run.offer(frame, scene=atlas_empty, captured=12.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=())
                self.assertEqual(run._depleted_streak, 1)
                self.assertTrue(run.book.supplied)

                # occupied 프레임도 streak를 0으로 리셋한다.
                run.offer(frame, scene=atlas_occupied, captured=13.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=())
                self.assertEqual(run._depleted_streak, 0)

                run.offer(frame, scene=atlas_empty, captured=14.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=())
                self.assertTrue(run.book.supplied)
                run.offer(frame, scene=atlas_empty, captured=15.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=())
                self.assertFalse(run.book.supplied)

                # private_hub == "" 이고 zone == "" 일 때는 고갈 판정이 발동하지 않는다.
                run.book.supplied = True
                run.book.private_hub = ""
                run.offer(frame, scene=atlas_empty, captured=16.0, zone="", kind="hideout", atlas=False, deaths=0, bound=())
                run.offer(frame, scene=atlas_empty, captured=17.0, zone="", kind="hideout", atlas=False, deaths=0, bound=())
                self.assertTrue(run.book.supplied)
            finally:
                run.close()

    def test_mark_depleted_rolls_back_on_oserror(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            book = Expedition(Path(td) / "score_rl")
            book.supplied = True
            book.save()

            with mock.patch.object(book, "save", side_effect=OSError("disk full")):
                ok = book.mark_depleted()
            self.assertFalse(ok)
            self.assertTrue(book.supplied)
            reloaded = Expedition(Path(td) / "score_rl")
            self.assertTrue(reloaded.supplied)

            self.assertTrue(book.mark_depleted())
            self.assertFalse(book.supplied)
            self.assertFalse(Expedition(Path(td) / "score_rl").supplied)

    def test_failed_portal_transits_earn_delay_but_do_not_hide_visible_choices(self) -> None:
        frame = np.full((576, 960, 3), 25, np.uint8)
        with tempfile.TemporaryDirectory() as td:
            run = self._make_run(td)
            try:
                run.book.unfinished = "MapCaldera:99"
                hideout_scene = Scene(
                    "hideout",
                    (Target("ring", (510, 250)), Target("stash", (370, 175)), Target("device", (460, 220))),
                    signals=("bag_unmarked",),
                    supply_offset=(-80, -40),
                )

                def fail_ring(step_i: int) -> None:
                    t0 = 10.0 + step_i * 4.0
                    d = run.offer(
                        frame,
                        scene=hideout_scene,
                        captured=t0,
                        zone="HideoutShrine:1",
                        kind="hideout",
                        atlas=False,
                        deaths=0,
                        bound=("move_right",),
                    )
                    ring_offer = SimpleNamespace(
                        **{**d.__dict__, "action": Option("click", point=(510, 250), label="ring", duration=0.4)}
                    )
                    run.proposal = ring_offer
                    run.ack(ring_offer, True, t0 + 0.05)
                    run.offer(
                        frame,
                        scene=hideout_scene,
                        captured=t0 + 1.0,
                        zone="HideoutShrine:1",
                        kind="hideout",
                        atlas=False,
                        deaths=0,
                        bound=("move_right",),
                    )

                for i in range(6):
                    fail_ring(i)
                    available = run.verify_insertion(hideout_scene, "HideoutShrine:1", 12.0 + i * 4.0)
                    self.assertEqual(available.targets, hideout_scene.targets)
                    self.assertLess(run.last_rewards["delay"], 0)
                    self.assertEqual(run.book.cycles, 0)
                self.assertLess(run.totals["delay"], run.last_rewards["delay"])
                self.assertEqual(run.verify_insertion(hideout_scene, "", 40.).targets, hideout_scene.targets)
                self.assertEqual(run.verify_insertion(hideout_scene, "HideoutShrine:1", 90.).targets, hideout_scene.targets)
            finally:
                run.close()

    def test_failed_node_inspection_does_not_blacklist_screen_coordinates(self) -> None:
        frame = np.full((576, 960, 3), 25, np.uint8)
        with tempfile.TemporaryDirectory() as td:
            run = self._make_run(td)
            try:
                nodes_scene = Scene(
                    "atlas",
                    (Target("node", (420, 220)), Target("node", (540, 280)), Target("close", (600, 18))),
                    signals=("atlas",),
                )
                d = run.offer(
                    frame,
                    scene=nodes_scene,
                    captured=10.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=("move_right",),
                )
                node_offer = SimpleNamespace(
                    **{**d.__dict__, "action": Option("click", point=(420, 220), label="node", duration=0.4)}
                )
                run.proposal = node_offer
                run.ack(node_offer, True, 10.05)

                bad_panel = Scene("atlas", (Target("close", (600, 18)),), signals=("atlas", "selected", "tier_incompatible"))
                run.offer(
                    frame,
                    scene=bad_panel,
                    captured=11.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=("move_right",),
                )

                filtered = run.verify_insertion(nodes_scene, "HideoutShrine:1", 12.0)
                node_pts = [t.point for t in filtered.targets if t.name == "node"]
                self.assertEqual(node_pts, [(420, 220), (540, 280)])

                sole_scene = Scene("atlas", (Target("node", (420, 220)), Target("close", (600, 18))), signals=("atlas",))
                sole_filtered = run.verify_insertion(sole_scene, "HideoutShrine:1", 13.0)
                self.assertEqual([t.point for t in sole_filtered.targets if t.name == "node"], [(420, 220)])

                run.verify_insertion(Scene("hideout", (), signals=()), "HideoutShrine:1", 14.0)
                reopened = run.verify_insertion(nodes_scene, "HideoutShrine:1", 15.0)
                self.assertEqual([t.point for t in reopened.targets if t.name == "node"], [(420, 220), (540, 280)])

                # zone == "" 인 경우 빈 키로 쌓이지 않는다.
                d_empty = run.offer(frame, scene=nodes_scene, captured=16.0, zone="", kind="hideout", atlas=False, deaths=0, bound=())
                empty_node_offer = SimpleNamespace(
                    **{**d_empty.__dict__, "action": Option("click", point=(420, 220), label="node", duration=0.4)}
                )
                run.proposal = empty_node_offer
                run.ack(empty_node_offer, True, 16.05)
                run.offer(frame, scene=bad_panel, captured=17.0, zone="", kind="hideout", atlas=False, deaths=0, bound=())
                self.assertEqual(run.verify_insertion(nodes_scene, "", 18.).targets, nodes_scene.targets)
            finally:
                run.close()

    def test_new_activate_with_unfinished_map_preserves_new_ring_before_offer_and_empty_zone_never_matches(self) -> None:
        frame = np.full((576, 960, 3), 25, np.uint8)
        with tempfile.TemporaryDirectory() as td:
            run = self._make_run(td)
            try:
                hideout_scene = Scene(
                    "hideout",
                    (Target("ring", (510, 250)), Target("stash", (370, 175)), Target("device", (460, 220))),
                    signals=("bag_unmarked",),
                )
                empty_zone_filtered = run.verify_insertion(hideout_scene, "", 9.0)
                self.assertIn("ring", [t.name for t in empty_zone_filtered.targets])

                run.book.unfinished = "MapCaldera:1"
                run.book.stages.update(("atlas", "selected", "inserted"))
                act_offer = SimpleNamespace(
                    screen="atlas",
                    zone="HideoutShrine:1",
                    action=Option("click", point=(410, 429), label="activate", duration=0.4),
                    signals=("atlas", "selected", "occupied"),
                )
                run.arm_verification(act_offer, 10.0)
                first_filtered = run.verify_insertion(hideout_scene, "HideoutShrine:1", 11.0)
                self.assertIn("ring", [t.name for t in first_filtered.targets])
                run.offer(
                    frame,
                    scene=first_filtered,
                    captured=11.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=("move_right",),
                )
                second_filtered = run.verify_insertion(hideout_scene, "HideoutShrine:1", 12.0)
                self.assertIn("ring", [t.name for t in second_filtered.targets])
                run.offer(
                    frame,
                    scene=second_filtered,
                    captured=12.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=("move_right",),
                )
                self.assertIn("activated", run.book.stages)

                run.book.unfinished = ""
                after = run.verify_insertion(hideout_scene, "HideoutShrine:1", 13.0)
                self.assertEqual(after.targets, hideout_scene.targets)
                panel = Scene("atlas", (Target("stone",(470,238)), Target("activate",(410,429)), Target("close",(600,18))),
                              signals=("atlas","selected","occupied","slot_tier_1"))
                run.selection = ("HideoutShrine:1", 12., 2)
                verified = run.verify_insertion(panel, "HideoutShrine:1", 14.)
                self.assertEqual([t.name for t in verified.targets], ["stone", "activate", "close"])
            finally:
                run.close()

    def test_stash_accepts_inventory_typo_with_verified_stash_title_and_detects_top_horizontal_map_tab(self) -> None:
        from unittest import mock
        from play_runtime import vision_atlas_mapping as atlas
        from play_runtime.vision_score_scene import Reader

        frame = np.zeros((576, 960, 3), np.uint8)
        reader = Reader()

        def fake_region(_frame, box, _scale):
            x0, y0, x1, y1 = box
            if x0 >= 700:
                return [{"text": "-소지품상", "x": 30, "y": 11, "w": 37, "h": 12}]
            if (x0, y0, x1, y1) == (98, 18, 248, 53):
                return [{"text": "보관함", "x": 45, "y": 13, "w": 26, "h": 11}]
            if x0 >= 300:
                return []
            if y0 == 48 and x0 <= 70 < x1:
                return [{"text": "지도", "x": 5, "y": 4, "w": 14, "h": 8}]
            return []

        with mock.patch("play_runtime.vision_score_scene._stash_close", return_value=(294, 33)), \
             mock.patch("play_runtime.vision_score_scene._close_button", return_value=(943, 35)), \
             mock.patch.object(atlas, "_detect_inventory_panel_header", return_value=True), \
             mock.patch.object(reader, "region", side_effect=fake_region):
            scene = reader.stash(frame, None)
            self.assertIsNotNone(scene)
            self.assertEqual(scene.screen, "stash")
            self.assertIn("tab", [t.name for t in scene.targets])

    def test_top_horizontal_tab_bar_slices_have_wide_overlap_and_detect_boundary_labels(self) -> None:
        from play_runtime import vision_atlas_mapping as atlas

        frame = np.zeros((576, 960, 3), np.uint8)
        for label, span_start, span_w in (("지도", 65, 14), ("경로석", 115, 22)):
            reader = Reader()
            tab_boxes = []

            def fake_region(_frame, box, _scale, _start=span_start, _w=span_w, _lbl=label):
                x0, y0, x1, y1 = box
                if x0 >= 700:
                    return [{"text": "소지품창", "x": 30, "y": 11, "w": 37, "h": 12}]
                if (x0, y0, x1, y1) == (98, 18, 248, 53):
                    return [{"text": "보관함", "x": 45, "y": 13, "w": 26, "h": 11}]
                if x0 >= 300:
                    return []
                if y0 == 48:
                    tab_boxes.append((x0, x1))
                    # 글자 전체가 잘리지 않고 슬라이스 안에 온전히 포함될 때만 인식된다고 가정
                    if x0 <= _start and _start + _w <= x1:
                        return [{"text": _lbl, "x": _start - x0, "y": 4, "w": _w, "h": 8}]
                return []

            with mock.patch("play_runtime.vision_score_scene._stash_close", return_value=(294, 33)), \
                 mock.patch("play_runtime.vision_score_scene._close_button", return_value=(943, 35)), \
                 mock.patch.object(atlas, "_detect_inventory_panel_header", return_value=True), \
                 mock.patch.object(reader, "region", side_effect=fake_region):
                scene = reader.stash(frame, None)
                self.assertIsNotNone(scene)
                tabs = [t for t in scene.targets if t.name == "tab"]
                self.assertEqual(len(tabs), 1)
                self.assertEqual(tabs[0].point[0], span_start + round(span_w / 2))
                self.assertLessEqual(len(tab_boxes), 4)
                for a, b in zip(tab_boxes, tab_boxes[1:]):
                    self.assertGreaterEqual(a[1] - b[0], 24)

    @unittest.skipUnless(LIVE_V415_IMG.exists(), "v415_live_now.jpg not present")
    def test_live_v415_screenshot_detects_map_tab_in_top_bar(self) -> None:
        img = cv2.imread(str(LIVE_V415_IMG))
        self.assertIsNotNone(img)
        crop = img[31:1392, :]
        frame = cv2.resize(crop, (960, 576), interpolation=cv2.INTER_AREA)
        reader = Reader()
        try:
            reader.original = crop
            reader.frame = frame
            scene = reader.stash(frame, None)
            self.assertIsNotNone(scene)
            self.assertEqual(scene.screen, "stash")
            self.assertIn("bag_unmarked", scene.signals)
            tabs = [t for t in scene.targets if t.name == "tab"]
            self.assertTrue(tabs)
            self.assertLess(tabs[0].point[0], 100)
        finally:
            reader.close()

    def test_stash_preserves_tab_close_and_wait_without_requiring_transfer(self) -> None:
        from play_runtime.vision_score_scene import options

        frame = np.full((576, 960, 3), 25, np.uint8)
        with tempfile.TemporaryDirectory() as td:
            run = self._make_run(td)
            try:
                probs_log = []
                orig_probs = run.policy.probabilities

                def wrapped(state, actions, advantage=None, context_weight=0.0):
                    p = orig_probs(state, actions, advantage, context_weight)
                    probs_log.append(p.copy())
                    return p

                run.policy.probabilities = wrapped
                stash_unmarked = Scene(
                    "stash",
                    (Target("close", (294, 33)), Target("tab", (77, 56))),
                    signals=("personal", "bag_unmarked"),
                )
                raw = options(stash_unmarked, ())
                d1 = run.offer(
                    frame,
                    scene=stash_unmarked,
                    captured=10.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=(),
                )
                self.assertIsNotNone(d1)
                self.assertEqual(d1.offered, len(raw))
                self.assertTrue({"tab","close",""} <= {c.label for c in raw})
                self.assertTrue(np.all(probs_log[-1] > 0))

                stash_marked = Scene(
                    "stash",
                    (Target("close", (294, 33)),),
                    signals=("personal", "bag_marked"),
                )
                raw_marked = options(stash_marked, ())
                d2 = run.offer(
                    frame,
                    scene=stash_marked,
                    captured=11.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=(),
                )
                self.assertIsNotNone(d2)
                p2 = probs_log[-1]
                close_indices = [i for i, c in enumerate(raw_marked) if c.label == "close"]
                self.assertTrue(all(float(p2[i]) > 0.0 for i in close_indices))
            finally:
                run.close()

    def test_stash_allows_closing_regardless_of_time_reentry_and_stock(self) -> None:
        frame = np.full((576, 960, 3), 25, np.uint8)
        with tempfile.TemporaryDirectory() as td:
            run = self._make_run(td)
            try:
                probs_log = []
                orig_probs = run.policy.probabilities

                def wrapped(state, actions, advantage=None, context_weight=0.0):
                    p = orig_probs(state, actions, advantage, context_weight)
                    probs_log.append(p.copy())
                    return p

                run.policy.probabilities = wrapped
                stash_unmarked = Scene(
                    "stash",
                    (Target("close", (294, 33)), Target("tab", (77, 56))),
                    signals=("personal", "bag_unmarked"),
                )
                raw = options(stash_unmarked, ())
                close_indices = [i for i, c in enumerate(raw) if c.label == "close"]


                for step in range(10):
                    d = run.offer(
                        frame,
                        scene=stash_unmarked,
                        captured=10.0 + step,
                        zone="HideoutShrine:1",
                        kind="hideout",
                        atlas=False,
                        deaths=0,
                        bound=(),
                    )
                    self.assertIsNotNone(d)
                    self.assertEqual(d.offered, len(raw))
                    p = probs_log[-1]
                    self.assertTrue(all(float(p[i]) > 0.0 for i in close_indices))


                d11 = run.offer(
                    frame,
                    scene=stash_unmarked,
                    captured=20.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=(),
                )
                self.assertIsNotNone(d11)
                p11 = probs_log[-1]
                self.assertTrue(all(float(p11[i]) > 0.0 for i in close_indices))


                run.offer(
                    frame,
                    scene=Scene("hideout", (Target("stash", (370, 175)),), signals=("bag_unmarked",)),
                    captured=21.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=(),
                )
                self.assertTrue(np.all(probs_log[-1] > 0))
                d_reenter = run.offer(
                    frame,
                    scene=stash_unmarked,
                    captured=22.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=(),
                )
                self.assertEqual(d_reenter.offered, len(raw))
                self.assertTrue(all(float(probs_log[-1][i]) > 0.0 for i in close_indices))


                run.offer(
                    frame,
                    scene=Scene("stash", (Target("close", (294, 33)),), signals=("personal", "bag_marked")),
                    captured=23.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=(),
                )
                self.assertTrue(np.all(probs_log[-1] > 0))
            finally:
                run.close()


if __name__ == "__main__":
    unittest.main()
