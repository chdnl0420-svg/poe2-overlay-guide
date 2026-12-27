from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from play_runtime.vision_score_run import ScoreRun
from play_runtime.vision_score_scene import Option, Scene, Target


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

    def test_dead_ring_in_hideout_pruned_after_two_failed_entries_and_unblocks_stash_supply(self) -> None:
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

                for step_i in range(2):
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

                filtered = run.verify_insertion(hideout_scene, "HideoutShrine:1", 20.0)
                names = [t.name for t in filtered.targets]
                self.assertNotIn("ring", names)
                self.assertIn("stash", names)
                self.assertIn("device", names)

                d_supply = run.offer(
                    frame,
                    scene=filtered,
                    captured=21.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=("move_right",),
                )
                self.assertIsNotNone(d_supply)
                self.assertEqual(run.landmark_key, "HideoutShrine:1/supply")

                run.book.unfinished = ""
                run.book.stages.add("activated")
                run.activation = ("HideoutShrine:1", 21.5, 1)
                self.assertTrue(run.activation_confirmed(hideout_scene, "HideoutShrine:1", 22.0))
                live_filtered = run.verify_insertion(hideout_scene, "HideoutShrine:1", 22.5)
                self.assertEqual([t.name for t in live_filtered.targets], ["ring"])
            finally:
                run.close()

    def test_atlas_bad_node_after_travel_only_or_tier_incompatible_is_filtered_when_other_node_exists(self) -> None:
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
                self.assertEqual(node_pts, [(540, 280)])

                sole_scene = Scene("atlas", (Target("node", (420, 220)), Target("close", (600, 18))), signals=("atlas",))
                sole_filtered = run.verify_insertion(sole_scene, "HideoutShrine:1", 13.0)
                self.assertEqual([t.point for t in sole_filtered.targets if t.name == "node"], [(420, 220)])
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
                run._dead_ring_zone = "HideoutShrine:1"
                run._ring_fail_streak = 2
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
                run._dead_ring_zone = "HideoutShrine:1"
                dead_after_act = run.verify_insertion(hideout_scene, "HideoutShrine:1", 13.0)
                self.assertNotIn("ring", [t.name for t in dead_after_act.targets])
                self.assertIn("stash", [t.name for t in dead_after_act.targets])
            finally:
                run.close()


if __name__ == "__main__":
    unittest.main()
