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

    def test_dead_ring_in_hideout_requires_four_failures_and_expires_after_ttl_or_reset(self) -> None:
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

                # 2~3회 로딩 지연 후에는 ring이 차단되지 않아야 한다.
                for i in range(3):
                    fail_ring(i)
                    still_open = run.verify_insertion(hideout_scene, "HideoutShrine:1", 12.0 + i * 4.0)
                    self.assertIn("ring", [t.name for t in still_open.targets])
                    self.assertEqual(run._dead_ring_zone, "")

                # 4회 연속 실패 시에만 차단되고 stash 보급이 열린다.
                fail_ring(3)
                t_dead = 23.0
                self.assertEqual(run._dead_ring_zone, "HideoutShrine:1")
                filtered = run.verify_insertion(hideout_scene, "HideoutShrine:1", t_dead + 1.0)
                names = [t.name for t in filtered.targets]
                self.assertNotIn("ring", names)
                self.assertIn("stash", names)
                self.assertIn("device", names)

                d_supply = run.offer(
                    frame,
                    scene=filtered,
                    captured=t_dead + 2.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=("move_right",),
                )
                self.assertIsNotNone(d_supply)
                self.assertEqual(run.landmark_key, "HideoutShrine:1/supply")

                # 45초 미만에는 유지, 45초 이상 경과 시 TTL 만료로 ring 복원
                self.assertNotIn("ring", [t.name for t in run.verify_insertion(hideout_scene, "HideoutShrine:1", t_dead + 44.0).targets])
                expired = run.verify_insertion(hideout_scene, "HideoutShrine:1", t_dead + 45.0)
                self.assertIn("ring", [t.name for t in expired.targets])
                self.assertEqual(run._dead_ring_zone, "")

                # 실전 흐름 검증: dead_ring 상태 -> stash 보급 완료 후에도 dead_ring 유지 ->
                # device 클릭 시점에도 dead_ring 유지(device 숨김 없음) -> atlas -> activate 시점에만 해제
                run._dead_ring_zone = "HideoutShrine:1"
                run._dead_ring_at = 70.0
                run.book.unfinished = ""
                run.book.stages.add("activated")

                stash_supplied = Scene("stash", (Target("close", (294, 33)),), signals=("personal", "bag_marked", "supplied"))
                run.offer(frame, scene=stash_supplied, captured=71.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=())
                self.assertEqual(run._dead_ring_zone, "HideoutShrine:1")

                # 1프레임 빈 zone("")에서는 _dead_ring_zone이 초기화되지 않아야 한다.
                run.offer(frame, scene=hideout_scene, captured=71.5, zone="", kind="hideout", atlas=False, deaths=0, bound=())
                self.assertEqual(run._dead_ring_zone, "HideoutShrine:1")

                # device 클릭 직후에도 dead_ring은 계속 차단되고, device 타깃은 숨겨지지 않아야 한다.
                device_offer = SimpleNamespace(
                    screen="hideout",
                    zone="HideoutShrine:1",
                    action=Option("click", point=(460, 220), label="device", duration=0.4),
                    signals=(),
                )
                run.arm_verification(device_offer, 72.0)
                self.assertEqual(run._dead_ring_zone, "HideoutShrine:1")
                after_device = run.verify_insertion(hideout_scene, "HideoutShrine:1", 72.5)
                self.assertNotIn("ring", [t.name for t in after_device.targets])
                self.assertIn("device", [t.name for t in after_device.targets])

                # atlas에서 click/activate 시점에만 _clear_dead_ring()이 동작한다.
                act_offer = SimpleNamespace(
                    screen="atlas",
                    zone="HideoutShrine:1",
                    action=Option("click", point=(410, 429), label="activate", duration=0.4),
                    signals=("atlas", "selected", "occupied"),
                )
                run.arm_verification(act_offer, 73.0)
                self.assertEqual(run._dead_ring_zone, "")
                self.assertIn("ring", [t.name for t in run.verify_insertion(hideout_scene, "HideoutShrine:1", 73.5).targets])

                run.activation = ("HideoutShrine:1", 74.0, 1)
                self.assertTrue(run.activation_confirmed(hideout_scene, "HideoutShrine:1", 75.0))
                live_filtered = run.verify_insertion(hideout_scene, "HideoutShrine:1", 75.5)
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

                # atlas 화면을 벗어나면 _bad_atlas_nodes가 비워져 팬/스크롤 후 구좌표를 오차단하지 않는다.
                run.verify_insertion(Scene("hideout", (), signals=()), "HideoutShrine:1", 14.0)
                self.assertEqual(run._bad_atlas_nodes, {})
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
                self.assertEqual(run._bad_atlas_nodes, {})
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
                run._dead_ring_at = 9.0
                run._ring_fail_streak = 4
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
                run._dead_ring_at = 13.0
                dead_after_act = run.verify_insertion(hideout_scene, "HideoutShrine:1", 13.0)
                self.assertNotIn("ring", [t.name for t in dead_after_act.targets])
                self.assertIn("stash", [t.name for t in dead_after_act.targets])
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

    def test_stash_unmarked_masks_close_and_wait_until_bag_marked(self) -> None:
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
                self.assertEqual(d1.action.label, "tab")
                p1 = probs_log[-1]
                for i, c in enumerate(raw):
                    if c.kind == "wait" or c.label == "close":
                        self.assertEqual(float(p1[i]), 0.0)
                    elif c.label == "tab":
                        self.assertGreater(float(p1[i]), 0.0)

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

    def test_stash_unmarked_mask_releases_close_after_ten_steps_and_resets_on_exit_or_marked(self) -> None:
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

                # 1~10스텝: close/wait 마스킹(0.0)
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
                    self.assertEqual(d.action.label, "tab")
                    p = probs_log[-1]
                    self.assertTrue(all(float(p[i]) == 0.0 for i in close_indices))

                # 11스텝째: 마스킹 해제되어 close 확률 > 0.0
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

                # stash 화면을 벗어나면 카운터가 0으로 리셋되어 재진입 시 다시 마스킹됨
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
                self.assertEqual(run._stash_resupply_streak, 0)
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
                self.assertEqual(d_reenter.action.label, "tab")
                self.assertTrue(all(float(probs_log[-1][i]) == 0.0 for i in close_indices))

                # bag_marked 전환 시에도 카운터가 0으로 리셋됨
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
                self.assertEqual(run._stash_resupply_streak, 0)
            finally:
                run.close()


if __name__ == "__main__":
    unittest.main()
