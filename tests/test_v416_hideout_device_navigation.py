from __future__ import annotations

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from play_runtime.vision_io_core import TabOverlayMapGuard
from play_runtime.vision_score_run import ScoreRun
from play_runtime.vision_score_scene import Scene, Target, options


class TestV416HideoutDeviceNavigation(unittest.TestCase):
    def _make_run(self, td: str) -> ScoreRun:
        enc = SimpleNamespace(encode=lambda frame: [0.02] * 96)
        run = ScoreRun(Path(td), enc, "v416_test")
        run.book.private_hub = "HideoutShrine:1"
        return run

    def test_private_hub_hideout_drops_waypoint_and_supplied_drops_stash_with_depletion_revival(self) -> None:
        frame = np.full((576, 960, 3), 25, np.uint8)
        with tempfile.TemporaryDirectory() as td:
            run = self._make_run(td)
            try:
                run.book.unfinished = "MapCaldera:10"
                run.book.supplied = True
                hideout_scene = Scene(
                    "hideout",
                    (
                        Target("device", (460, 220)),
                        Target("stash", (370, 175)),
                        Target("waypoint", (540, 340)),
                        Target("ring", (510, 250)),
                    ),
                    signals=("bag_unmarked",),
                    supply_offset=(-80, -40),
                    offset=(10, -20),
                    inventory_closed=True,
                )

                # 개인 은신처 + supplied=True: waypoint와 stash가 제거되고 device/ring만 남는다.
                filtered = run.verify_insertion(hideout_scene, "HideoutShrine:1", 10.0)
                names = [t.name for t in filtered.targets]
                self.assertNotIn("waypoint", names)
                self.assertNotIn("stash", names)
                self.assertIn("device", names)
                self.assertIn("ring", names)

                # supplied=True 상태에서는 bag_unmarked가 있더라도 supply_offset(/supply)으로 전환하지 않고 device 경로 유지
                run.offer(
                    frame,
                    scene=filtered,
                    captured=11.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=("move_up",),
                )
                self.assertEqual(run.landmark_key, "HideoutShrine:1")

                # 실제 인벤토리가 비어 있었다면 atlas에서 bag_unmarked 2회 감지 -> supplied=False -> hideout 복귀 시 stash 즉시 부활
                atlas_empty = Scene("atlas", (Target("close", (600, 18)),), signals=("atlas", "bag_unmarked"))
                run.offer(frame, scene=atlas_empty, captured=12.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=())
                self.assertTrue(run.book.supplied)
                run.offer(frame, scene=atlas_empty, captured=13.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=())
                self.assertFalse(run.book.supplied)

                revived = run.verify_insertion(hideout_scene, "HideoutShrine:1", 14.0)
                revived_names = [t.name for t in revived.targets]
                self.assertNotIn("waypoint", revived_names)
                self.assertIn("stash", revived_names)
                self.assertIn("device", revived_names)

                # 타인 은신처(not private_hub, personal 없음)에서는 waypoint와 stash가 그대로 보존된다.
                other_filtered = run.verify_insertion(hideout_scene, "HideoutOther:99", 15.0)
                other_names = [t.name for t in other_filtered.targets]
                self.assertIn("waypoint", other_names)
                self.assertIn("stash", other_names)
            finally:
                run.close()

    def test_private_hub_waypoint_screen_masks_to_close_only_while_other_hub_allows_travel(self) -> None:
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
                wp_scene = Scene(
                    "waypoint",
                    (Target("close", (600, 16)), Target("hideout", (940, 210)), Target("unread", (940, 250))),
                )
                raw = options(wp_scene, ())

                # 개인 은신처 안에서 waypoint 창이 열리면 click/close만 허용하고 나머지(wait/hideout/unread)는 0.0 마스킹
                d_priv = run.offer(
                    frame,
                    scene=wp_scene,
                    captured=10.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=(),
                )
                self.assertIsNotNone(d_priv)
                self.assertEqual(d_priv.action.label, "close")
                p_priv = probs_log[-1]
                for i, c in enumerate(raw):
                    if c.kind == "click" and c.label == "close":
                        self.assertGreater(float(p_priv[i]), 0.0)
                    else:
                        self.assertEqual(float(p_priv[i]), 0.0)

                # 타인 은신처/마을에서 waypoint 창이 열리면 hideout 이동을 막지 않아야 한다.
                d_other = run.offer(
                    frame,
                    scene=wp_scene,
                    captured=11.0,
                    zone="HideoutFelled:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=(),
                )
                self.assertIsNotNone(d_other)
                p_other = probs_log[-1]
                hideout_indices = [i for i, c in enumerate(raw) if c.label == "hideout"]
                self.assertTrue(all(float(p_other[i]) > 0.0 for i in hideout_indices))

                # 개인 은신처 안에서 waypoint 창의 close 가 일시적으로 안 잡히면 wait 만 허용해 오이동을 막는다.
                wp_no_close = Scene("waypoint", (Target("hideout", (940, 210)), Target("unread", (940, 250))))
                raw_no_close = options(wp_no_close, ())
                d_no_close = run.offer(
                    frame,
                    scene=wp_no_close,
                    captured=12.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=(),
                )
                self.assertIsNotNone(d_no_close)
                self.assertEqual(d_no_close.action.kind, "wait")
                p_no_close = probs_log[-1]
                for i, c in enumerate(raw_no_close):
                    if c.kind == "wait":
                        self.assertGreater(float(p_no_close[i]), 0.0)
                    else:
                        self.assertEqual(float(p_no_close[i]), 0.0)
            finally:
                run.close()

    def test_empty_bag_hides_unusable_device_only_on_observed_resupply_route(self) -> None:
        from dataclasses import replace

        with tempfile.TemporaryDirectory() as td:
            run = self._make_run(td)
            try:
                zone = "HideoutShrine:1"
                run.book.supplied = False
                device = Target("device", (460, 220))
                scene = Scene("hideout", (device,), inventory_closed=True, signals=("bag_unmarked",),
                              supply_offset=(-75, 90))
                def names(view):
                    return {target.name for target in run.verify_insertion(view, zone, 20.).targets}

                self.assertIn("device", names(scene))
                atlas = Scene("atlas", (), signals=("atlas", "selected", "bag_unmarked"))
                run.selection = (zone, 17., 0)
                run.verify_insertion(atlas, zone, 18.)
                run.verify_insertion(atlas, zone, 19.)
                self.assertNotIn("device", names(scene))
                self.assertIn("device", names(replace(scene, inventory_closed=False)))
                visible_stash = replace(scene, supply_offset=None, targets=(device, Target("stash", (370, 175))))
                self.assertEqual({"stash"}, names(visible_stash))
                self.assertIn("device", names(replace(scene, signals=())))
                self.assertIn("device", names(replace(scene, supply_offset=None)))
                self.assertIn("device", names(replace(scene, targets=(device, Target("ring", (510, 250))))))
                run.book.stages.add("inserted")
                self.assertIn("device", names(scene))
                run.book.stages.clear()
                run.verify_insertion(replace(atlas, signals=("atlas", "selected", "occupied")), zone, 21.)
                self.assertIn("device", names(scene))
                for flag in ("occupied", "bag_marked", "supplied"):
                    run.selection = (zone, 20., 1)
                    run.verify_insertion(atlas, zone, 21.)
                    self.assertNotIn("device", names(scene))
                    self.assertIn("device", names(replace(scene, signals=("bag_unmarked", flag))))
            finally:
                run.close()

    def test_hideout_floor_masks_wait_when_valid_click_or_move_exists(self) -> None:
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

                move_only = Scene("hideout", (), inventory_closed=True)
                raw_move = options(move_only, ("move_up", "move_right"))
                d1 = run.offer(
                    frame,
                    scene=move_only,
                    captured=10.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=("move_up", "move_right"),
                )
                self.assertNotEqual(d1.action.kind, "wait")
                p1 = probs_log[-1]
                for i, c in enumerate(raw_move):
                    if c.kind == "wait":
                        self.assertEqual(float(p1[i]), 0.0)
                    else:
                        self.assertGreater(float(p1[i]), 0.0)

                click_scene = Scene("hideout", (Target("device", (460, 220)),), inventory_closed=True)
                raw_click = options(click_scene, ())
                d2 = run.offer(
                    frame,
                    scene=click_scene,
                    captured=11.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=(),
                )
                self.assertEqual(d2.action.label, "device")
                p2 = probs_log[-1]
                wait_indices = [i for i, c in enumerate(raw_click) if c.kind == "wait"]
                self.assertTrue(all(float(p2[i]) == 0.0 for i in wait_indices))

                # 유효한 클릭·이동 선택지가 하나도 없으면 wait 폴백 허용
                empty_scene = Scene("hideout", (), inventory_closed=True)
                d3 = run.offer(
                    frame,
                    scene=empty_scene,
                    captured=12.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=(),
                )
                self.assertEqual(d3.action.kind, "wait")

                # 포탈 활성화 직후 대기 중(self.activation is not None) 또는 inventory_closed=False 면 wait 를 마스킹하지 않는다.
                run.activation = ("HideoutShrine:1", 12.5, 0)
                run.offer(
                    frame,
                    scene=move_only,
                    captured=13.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=("move_up", "move_right"),
                )
                wait_indices_act = [i for i, c in enumerate(raw_move) if c.kind == "wait"]
                self.assertTrue(all(float(probs_log[-1][i]) > 0.0 for i in wait_indices_act))

                run.activation = None
                inv_open = Scene("hideout", (), inventory_closed=False)
                run.offer(
                    frame,
                    scene=inv_open,
                    captured=14.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=("move_up", "move_right"),
                )
                self.assertTrue(all(float(probs_log[-1][i]) > 0.0 for i in wait_indices_act))
            finally:
                run.close()

    def test_hideout_tab_overlay_map_guard_opens_only_on_clean_floor_without_targets_or_overlay(self) -> None:
        from play_runtime.vision_session import _maybe_toggle_tab_overlay_map

        frame = np.zeros((576, 960, 3), np.uint8)
        raw_frame = np.zeros((1351, 2560, 3), np.uint8)
        calls = []
        gates = []

        class FakeBot:
            def count_tab_overlay_wall_pixels_bgr(self, _f):
                return 0

            def call_worker(self, cmd, params):
                calls.append((cmd, params))
                return {"ok": True}

        diag = SimpleNamespace(
            record_input=lambda *a, **kw: None,
            record_gate=lambda g: gates.append(g),
        )
        guard = TabOverlayMapGuard(min_wall_pixels=500, required_closed_frames=5, cooldown_sec=45.0, restore_cooldown_sec=60.0)
        bot = FakeBot()

        # 1. UI 패널(stash/atlas/waypoint)이나 inventory_closed=False 또는 panel_veto=True면 절대 Tab을 누르지 않음
        for ui_scene in (
            Scene("stash", (Target("close", (294, 34)),)),
            Scene("atlas", (Target("close", (600, 16)),)),
            Scene("waypoint", (Target("close", (600, 16)),)),
            Scene("hideout", (), inventory_closed=False),
        ):
            for step in range(6):
                _maybe_toggle_tab_overlay_map(
                    pure_vision_ai=True,
                    zone_kind="hideout",
                    screen_check_exc=None,
                    panel_veto=lambda _f: False,
                    frame=frame,
                    after=10.0 + step,
                    tab_map_guard=guard,
                    bot=bot,
                    diag=diag,
                    score_scene=ui_scene,
                    raw_frame=raw_frame,
                    private_hub=True,
                    need_supply=False,
                    overlay_open_fn=lambda _r: False,
                )
        self.assertEqual(calls, [])

        # panel_veto=True 일 때도 차단 및 연속 카운터 초기화
        floor_empty = Scene("hideout", (), inventory_closed=True)
        for step in range(4):
            _maybe_toggle_tab_overlay_map(
                pure_vision_ai=True,
                zone_kind="hideout",
                screen_check_exc=None,
                panel_veto=lambda _f: False,
                frame=frame,
                after=18.0 + step * 0.2,
                tab_map_guard=guard,
                bot=bot,
                diag=diag,
                score_scene=floor_empty,
                raw_frame=raw_frame,
                private_hub=True,
                need_supply=False,
                overlay_open_fn=lambda _r: False,
            )
        self.assertEqual(guard._closed_streak, 4)

        for step in range(6):
            _maybe_toggle_tab_overlay_map(
                pure_vision_ai=True,
                zone_kind="hideout",
                screen_check_exc=None,
                panel_veto=lambda _f: True,
                frame=frame,
                after=20.0 + step,
                tab_map_guard=guard,
                bot=bot,
                diag=diag,
                score_scene=floor_empty,
                raw_frame=raw_frame,
                private_hub=True,
                need_supply=False,
                overlay_open_fn=lambda _r: False,
            )
        self.assertEqual(calls, [])
        self.assertEqual(guard._closed_streak, 0)

        # raw_frame is None 또는 score_scene is None 이면 차단 및 연속 카운터 초기화
        for step in range(3):
            _maybe_toggle_tab_overlay_map(
                pure_vision_ai=True,
                zone_kind="hideout",
                screen_check_exc=None,
                panel_veto=lambda _f: False,
                frame=frame,
                after=27.0 + step * 0.2,
                tab_map_guard=guard,
                bot=bot,
                diag=diag,
                score_scene=floor_empty,
                raw_frame=raw_frame,
                private_hub=True,
                need_supply=False,
                overlay_open_fn=lambda _r: False,
            )
        self.assertEqual(guard._closed_streak, 3)
        _maybe_toggle_tab_overlay_map(
            pure_vision_ai=True,
            zone_kind="hideout",
            screen_check_exc=None,
            panel_veto=lambda _f: False,
            frame=frame,
            after=28.0,
            tab_map_guard=guard,
            bot=bot,
            diag=diag,
            score_scene=floor_empty,
            raw_frame=None,
            private_hub=True,
            need_supply=False,
            overlay_open_fn=lambda _r: False,
        )
        self.assertEqual(guard._closed_streak, 0)
        _maybe_toggle_tab_overlay_map(
            pure_vision_ai=True,
            zone_kind="hideout",
            screen_check_exc=None,
            panel_veto=lambda _f: False,
            frame=frame,
            after=28.5,
            tab_map_guard=guard,
            bot=bot,
            diag=diag,
            score_scene=None,
            raw_frame=raw_frame,
            private_hub=True,
            need_supply=False,
            overlay_open_fn=lambda _r: False,
        )
        self.assertEqual(guard._closed_streak, 0)
        self.assertEqual(calls, [])

        # field/combat 에서 score_scene.screen == "death" 면 카운터를 0으로 초기화하고 누르지 않음
        guard._closed_streak = 4
        _maybe_toggle_tab_overlay_map(
            pure_vision_ai=True,
            zone_kind="field",
            screen_check_exc=None,
            panel_veto=lambda _f: False,
            frame=frame,
            after=29.0,
            tab_map_guard=guard,
            bot=bot,
            diag=diag,
            score_scene=Scene("death", ()),
        )
        self.assertEqual(guard._closed_streak, 0)
        self.assertEqual(calls, [])

        # 2. 이미 device 또는 ring 또는 (보급 필요 시) stash 가 보이면 Tab을 누르지 않고 streak 도 0 리셋
        for visible_scene, need_sup in (
            (Scene("hideout", (Target("device", (460, 220)),), inventory_closed=True), False),
            (Scene("hideout", (Target("ring", (510, 250)),), inventory_closed=True), False),
            (Scene("hideout", (Target("stash", (370, 175)),), inventory_closed=True), True),
        ):
            guard._closed_streak = 3
            for step in range(6):
                _maybe_toggle_tab_overlay_map(
                    pure_vision_ai=True,
                    zone_kind="hideout",
                    screen_check_exc=None,
                    panel_veto=lambda _f: False,
                    frame=frame,
                    after=30.0 + step,
                    tab_map_guard=guard,
                    bot=bot,
                    diag=diag,
                    score_scene=visible_scene,
                    raw_frame=raw_frame,
                    private_hub=True,
                    need_supply=need_sup,
                    overlay_open_fn=lambda _r: False,
                )
            self.assertEqual(guard._closed_streak, 0)
        self.assertEqual(calls, [])

        # 3. _overlay_crop 이 이미 열려 있으면(True) Tab을 누르지 않고 streak 초기화
        guard._closed_streak = 4
        for step in range(6):
            _maybe_toggle_tab_overlay_map(
                pure_vision_ai=True,
                zone_kind="hideout",
                screen_check_exc=None,
                panel_veto=lambda _f: False,
                frame=frame,
                after=40.0 + step,
                tab_map_guard=guard,
                bot=bot,
                diag=diag,
                score_scene=floor_empty,
                raw_frame=raw_frame,
                private_hub=True,
                need_supply=False,
                overlay_open_fn=lambda _r: True,
            )
        self.assertEqual(guard._closed_streak, 0)
        self.assertEqual(calls, [])

        # 4. 순수 은신처 바닥 + 목표 미검출 + _overlay_crop 없음 연속 5프레임 -> Tab 1회 개방 + 쿨다운 준수
        for step in range(10):
            _maybe_toggle_tab_overlay_map(
                pure_vision_ai=True,
                zone_kind="hideout",
                screen_check_exc=None,
                panel_veto=lambda _f: False,
                frame=frame,
                after=50.0 + step * 0.2,
                tab_map_guard=guard,
                bot=bot,
                diag=diag,
                score_scene=floor_empty,
                raw_frame=raw_frame,
                private_hub=True,
                need_supply=False,
                overlay_open_fn=lambda _r: False,
            )
        self.assertEqual(calls, [("press_key", {"keys": "tab", "holdMs": 45})])
        self.assertEqual(gates, ["tab_overlay_map_open"])

    def test_v416_public_helpers_and_trusted_zone_reset_wiring(self) -> None:
        from play_runtime.vision_score_scene import has_tab_overlay_map

        blank = np.zeros((1351, 2560, 3), np.uint8)
        self.assertFalse(has_tab_overlay_map(blank))

        with tempfile.TemporaryDirectory() as td:
            run = self._make_run(td)
            try:
                self.assertTrue(run.needs_supply)
                run.book.supplied = True
                self.assertFalse(run.needs_supply)
                self.assertIsNone(run.raw_frame)
                self.assertFalse(run.is_private_hub(SimpleNamespace(signals=None), ""))
                self.assertTrue(run.is_private_hub(SimpleNamespace(signals=("personal",)), ""))
            finally:
                run.close()

        src = (Path(__file__).resolve().parent.parent / "play_runtime" / "vision_session.py").read_text(encoding="utf-8")
        self.assertIn("if _trusted_pre_changed and tab_map_guard is not None:", src)
        self.assertNotIn("score_run.reader.original", src)
        self.assertNotIn("score_run.book.supplied", src)
        self.assertNotIn("_overlay_crop", src)


if __name__ == "__main__":
    unittest.main()
