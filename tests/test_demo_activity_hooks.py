"""Synthetic and mocked tests for DemoRecorder activity sidecar hooks and main idle filtering."""
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from play_runtime import demo_recording as demo


class RecordingStub:
    def __init__(self, root):
        self.root = Path(root)
        self.observed = []
        self.resets = 0
        self.closed = 0

    def observe(self, frame, t, kind, actions, cursor, *, utc_ms):
        self.observed.append(
            dict(
                shape=frame.shape,
                dtype=frame.dtype,
                mean=float(frame.mean()),
                t=t,
                kind=kind,
                actions=list(actions),
                cursor=cursor,
                utc_ms=utc_ms,
            )
        )

    def reset(self):
        self.resets += 1

    def close(self):
        self.closed += 1


class ScriptedSource:
    def __init__(self, steps):
        self.steps = list(steps)
        self.idx = 0
        self.closed = False
        self.focus = True

    def start(self):
        pass

    def close(self):
        self.closed = True

    def read(self, **kwargs):
        if self.idx >= len(self.steps):
            self.focus = False
            return dict(ok=False, error="NO_FRESH_FRAME"), None
        step = self.steps[self.idx]
        self.idx += 1
        if step.get("focus") is False:
            self.focus = False
        shot = dict(
            ok=step.get("ok", True),
            gameHwnd=step.get("gameHwnd", 7),
            cropFallback=step.get("cropFallback", False),
            cropX=0,
            cropY=0,
            cropWidth=960,
            cropHeight=576,
            cursorX=step.get("cursorX", 480),
            cursorY=step.get("cursorY", 288),
            captureStart=step.get("captureStart", float(self.idx) * 0.1),
            capturedAt=step.get("capturedAt", 1700000000.0 + float(self.idx) * 0.1),
        )
        if "error" in step:
            shot["error"] = step["error"]
        return shot, step.get("frame")


def _solid_frame(val=140):
    return np.full((576, 960, 3), val, dtype=np.uint8)


def _draw_close_x(frame, x, y):
    frame[y - 6:y + 7, x - 6:x + 7] = (10, 20, 210)


class DemoActivityHookTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "training"
        self.flag = Path(tmp.name) / "stop.flag"
        self.flag.write_text("ok", encoding="utf-8")
        self.baseline = demo._flags([self.flag])

    def _run_script(
        self,
        steps,
        *,
        keys=None,
        bot=None,
        human_screen_fn=None,
        headers_fn=None,
        waypoint_layout_fn=None,
        down_fn=None,
        guard_fn=None,
        zone_log_path=None,
        stop_on_end=True,
        recorder_cls=None,
    ):
        rec = demo.DemoRecorder(self.root)
        source = ScriptedSource(steps)
        created = []

        def make_activity(root):
            if recorder_cls is not None:
                inst = recorder_cls(root)
            else:
                inst = RecordingStub(root)
            created.append(inst)
            return inst

        publish = rec._publish
        pauses = []

        def observe_publish(stage, reason="", *args, **kwargs):
            publish(stage, reason, *args, **kwargs)
            if stage == "paused" and kwargs.get("running"):
                pauses.append(reason)
                if stop_on_end and (source.idx >= len(steps) or reason == "menu_or_edit"):
                    rec._stop.set()

        if keys is None:
            keys = {
                1: "mouse_left",
                2: "mouse_right",
                32: "dodge",
                81: "skill_1",
                87: "move_up",
            }
        if bot is None:
            bot = Mock()
            bot.detect_any_ui_panel_open_bgr.return_value = False
            bot.is_active_ingame_hud_bgr.return_value = True
            bot.estimate_hp_mp_ratio_bgr.return_value = (0.9, 0.7)
            bot.detect_ground_loot_label_candidates_bgr.return_value = []

        if human_screen_fn is None:
            human_screen_fn = lambda _bot, _frame: []
        if headers_fn is None:
            headers_fn = lambda _frame: Mock(visible_panels=set())
        if waypoint_layout_fn is None:
            waypoint_layout_fn = lambda _frame: False
        if down_fn is None:
            down_fn = lambda code: False
        if guard_fn is None:
            guard_fn = lambda *, defer_ctrl=False: False

        def current_step():
            return steps[min(max(source.idx - 1, 0), len(steps) - 1)] if steps else {}

        def target_fn(target):
            if source.idx >= len(steps) and not source.focus:
                return None
            return target if source.focus else None

        patches = [
            patch.object(rec, "_publish", side_effect=observe_publish),
            patch.object(demo, "_verify"),
            patch.object(demo, "GameFrames", return_value=source),
            patch.object(demo, "_target", side_effect=target_fn),
            patch.object(demo, "_client", return_value=(0, 0, 960, 576)),
            patch.object(demo, "_human_screen", side_effect=lambda b, f: human_screen_fn(b, f)),
            patch.object(demo, "_down", side_effect=lambda code: down_fn(code)),
            patch.object(demo, "_guard", side_effect=guard_fn),
            patch.object(demo, "EconomyEvidenceCollector", return_value=Mock()),
            patch.object(demo, "ActivityRecorder", side_effect=make_activity),
            patch("ui_header_detector.detect_ui_headers", side_effect=lambda f: headers_fn(f)),
            patch("play_runtime.panels.waypoint_layout", side_effect=lambda f: waypoint_layout_fn(f)),
            patch(
                "play_runtime.poe2_quest_goal_matcher.find_poe2_log_path",
                return_value=zone_log_path,
            ),
        ]

        # Fast-forward sleep/wait so tests finish immediately without wall-clock delays.
        rec._stop.wait = lambda timeout=None: rec._stop.is_set()

        entered = []
        try:
            for p in patches:
                entered.append(p.__enter__())
            rec._run(bot, [self.flag], self.baseline, keys, (7, 1, 2))
        finally:
            for p in reversed(patches):
                p.__exit__(None, None, None)

        return rec, (created[0] if created else None), pauses, source

    def test_interface_timestamps_actions_cursor_and_close_finally(self):
        steps = [
            dict(frame=_solid_frame(140), cursorX=240, cursorY=144, captureStart=101.25, capturedAt=1700000010.5),
            dict(frame=_solid_frame(141), cursorX=720, cursorY=432, captureStart=101.50, capturedAt=1700000010.75),
        ]
        # Include an illegal text action name and out-of-range skill_9 to prove strict action filtering.
        keys = {
            2: "mouse_right",
            32: "dodge",
            81: "skill_1",
            65: "secret_password_text",
            66: "skill_9",
        }
        calls = {"n": 0}

        def down(code):
            if code == 2:
                calls["n"] += 1
                return calls["n"] == 1
            if code == 32:
                return calls["n"] == 2
            if code in (65, 66):
                return True
            return False

        rec, stub, _, _ = self._run_script(steps, keys=keys, down_fn=down)
        self.assertIsNotNone(stub)
        self.assertEqual(stub.closed, 1)
        self.assertEqual(len(stub.observed), 2)

        first, second = stub.observed
        self.assertEqual(first["shape"], (576, 960, 3))
        self.assertEqual(first["dtype"], np.uint8)
        self.assertAlmostEqual(first["t"], 101.25)
        self.assertEqual(first["utc_ms"], 1700000010500)
        self.assertEqual(first["kind"], "field")
        self.assertEqual(first["actions"], ["mouse_right"])
        self.assertEqual(first["cursor"], [0.25, 0.25])

        self.assertAlmostEqual(second["t"], 101.50)
        self.assertEqual(second["utc_ms"], 1700000010750)
        self.assertEqual(second["kind"], "field")
        self.assertEqual(second["actions"], ["dodge"])
        self.assertEqual(second["cursor"], [0.75, 0.75])
        for row in stub.observed:
            self.assertNotIn("secret_password_text", row["actions"])
            self.assertNotIn("skill_9", row["actions"])

    def test_recorded_frames_bind_actual_panels_and_capture_utc_without_ai_telemetry(self):
        import hashlib
        from play_runtime.demo_observation import policy_context, PROGRESS_FIELDS
        steps = [dict(frame=_solid_frame(), captureStart=20.5, capturedAt=1700000020.5)]
        rec, _, _, _ = self._run_script(steps, human_screen_fn=lambda _bot, _frame: ["inventory", "stash"])
        folder = self.root / "sessions" / rec.status()["session"]
        row = json.loads((folder / "manifest.jsonl").read_text(encoding="utf-8"))
        captured = row["capture_context"]
        self.assertEqual(captured["utc_ms"], 1700000020500)
        self.assertEqual(captured["panels"], ["inventory", "stash"])
        self.assertTrue(all(captured[field] is None for field in PROGRESS_FIELDS))
        digest = hashlib.sha256((folder / row["frame"]).read_bytes()).digest()
        self.assertEqual(policy_context(row, folder.name, digest), ("stash", {}))

    def test_zone_metadata_distinguishes_field_town_hideout_and_combat_village(self):
        log_file = self.root.parent / "KakaoClient.txt"

        # 1. Combat village ('오검 마을') is is_town=False -> field
        log_file.write_text(
            "2026/12/23 12:00:00 [INFO Client 1] : 오검 마을에 진입했습니다.\n",
            encoding="utf-8",
        )
        _, stub_field, _, _ = self._run_script(
            [dict(frame=_solid_frame(140), captureStart=1.0)],
            zone_log_path=log_file,
        )
        self.assertEqual([r["kind"] for r in stub_field.observed], ["field"])

        # 2. Town ('클리어펠 야영지') -> town
        log_file.write_text(
            "2026/12/23 12:01:00 [INFO Client 1] : 클리어펠 야영지에 진입했습니다.\n",
            encoding="utf-8",
        )
        _, stub_town, _, _ = self._run_script(
            [dict(frame=_solid_frame(140), captureStart=2.0)],
            zone_log_path=log_file,
        )
        self.assertEqual([r["kind"] for r in stub_town.observed], ["town"])

        # 3. Hideout ('해안가 은신처') -> hideout
        log_file.write_text(
            "2026/12/23 12:02:00 [INFO Client 1] : 해안가 은신처에 진입했습니다.\n",
            encoding="utf-8",
        )
        _, stub_hideout, _, _ = self._run_script(
            [dict(frame=_solid_frame(140), captureStart=3.0)],
            zone_log_path=log_file,
        )
        self.assertEqual([r["kind"] for r in stub_hideout.observed], ["hideout"])

        # 4. Missing/unavailable metadata -> safe field fallback
        _, stub_missing, _, _ = self._run_script(
            [dict(frame=_solid_frame(140), captureStart=4.0)],
            zone_log_path=self.root.parent / "nonexistent.txt",
        )
        self.assertEqual([r["kind"] for r in stub_missing.observed], ["field"])

    def test_verified_sidecar_only_panels_reach_sidecar_while_ordinary_demo_blocks(self):
        # Waypoint, passive, skill, quest, map, death all blocked by _human_screen
        # but positively verified for sidecar!
        scenarios = [
            ("panel_waypoint", {"waypoint"}, "waypoint"),
            ("panel_passive", {"passive"}, "passive"),
            ("panel_passive_refund", {"passive", "passive_refund"}, "passive"),
            ("panel_skills", {"skills"}, "skill"),
            ("panel_gem_cutting", {"gem_cutting", "gem_cutting_skill"}, "skill"),
            ("panel_quest", {"quest"}, "quest"),
            ("panel_world", {"world"}, "map"),
            ("death", set(), "death"),
        ]
        for risk_code, visible, expected_kind in scenarios:
            with self.subTest(risk_code=risk_code):
                steps = [dict(frame=_solid_frame(135), captureStart=5.0, capturedAt=1700000005.0)]

                def screen(_bot, _frame, rc=risk_code):
                    raise demo._End("unsafe_screen", rc, rc)

                rec, stub, pauses, _ = self._run_script(
                    steps,
                    human_screen_fn=screen,
                    headers_fn=lambda _f, v=visible: Mock(visible_panels=set(v)),
                    down_fn=lambda code: code in (1, 87),  # mouse_left + keyboard key
                )
                # Ordinary demo MUST stay blocked (no sessions written, paused recorded).
                self.assertEqual(rec.status()["frames"], 0)
                self.assertIn("unsafe_screen", pauses)
                # Sidecar receives strictly verified kind with mouse buttons ONLY (never keyboard).
                self.assertEqual(len(stub.observed), 1)
                self.assertEqual(stub.observed[0]["kind"], expected_kind)
                self.assertEqual(stub.observed[0]["actions"], ["mouse_left"])
                self.assertEqual(stub.closed, 1)

    def test_waypoint_layout_fallback_reaches_sidecar_without_header(self):
        steps = [dict(frame=_solid_frame(130), captureStart=6.0)]

        def screen(_bot, _frame):
            raise demo._End("unsafe_screen", "UI 패널 감지", "ui_panel")

        rec, stub, _, _ = self._run_script(
            steps,
            human_screen_fn=screen,
            headers_fn=lambda _f: Mock(visible_panels=set()),
            waypoint_layout_fn=lambda _f: True,
            down_fn=lambda code: code == 1,
        )
        self.assertEqual(rec.status()["frames"], 0)
        self.assertEqual(len(stub.observed), 1)
        self.assertEqual(stub.observed[0]["kind"], "waypoint")
        self.assertEqual(stub.observed[0]["actions"], ["mouse_left"])

    def test_inventory_stash_vendor_observation_and_unverified_left_panel_block(self):
        # 1. inventory, stash, vendor, observation all reach sidecar while preserving ui_recordings
        for panels, expected_kind, expect_mouse in (
            (["inventory"], "inventory", ["mouse_left"]),
            (["inventory", "stash"], "stash", ["mouse_left"]),
            (["inventory", "vendor"], "vendor", ["mouse_left"]),
            (["observation"], "observation", []),
        ):
            with self.subTest(panels=panels):
                self.root = Path(tempfile.mkdtemp()) / "training"
                steps = [dict(frame=_solid_frame(140), cursorX=720, cursorY=300, captureStart=7.0)]
                rec, stub, _, _ = self._run_script(
                    steps,
                    human_screen_fn=lambda _b, _f, p=panels: list(p),
                    down_fn=lambda code: code in (1, 87),
                )
                self.assertEqual(len(stub.observed), 1)
                self.assertEqual(stub.observed[0]["kind"], expected_kind)
                self.assertEqual(stub.observed[0]["actions"], sorted(["mouse_left", "move_up"]))
                self.assertTrue(list((self.root / "ui_recordings").glob("*/manifest.jsonl")))

        self.root = Path(tempfile.mkdtemp()) / "training"
        trade_frame = _solid_frame(140)
        _draw_close_x(trade_frame, 327, 51)
        steps = [dict(frame=trade_frame, cursorX=720, cursorY=300, captureStart=8.0)]
        _, stub_trade, _, _ = self._run_script(
            steps,
            human_screen_fn=lambda _b, _f: ["inventory"],
            down_fn=lambda code: code == 1,
        )
        self.assertEqual([r["kind"] for r in stub_trade.observed], ["inventory"])

    def test_unsafe_private_unverified_screens_never_reach_sidecar_and_reset(self):
        forbidden_cases = [
            ("chat", set()),
            ("pause_menu", set()),
            ("panel_options", {"options"}),
            ("panel_social", {"social"}),
            ("panel_challenges", {"challenges"}),
            ("panel_waypoint_options", {"waypoint", "options"}),
            ("panel_passive_social", {"passive", "social"}),
            ("panel_unknown", {"unknown_panel"}),
            ("ui_panel", set()),
            ("checkpoint_button", set()),
            ("hud_missing", set()),
            ("panel_hud", {"inventory"}),
            ("panel_cursor", {"inventory"}),
        ]
        for risk_code, visible in forbidden_cases:
            with self.subTest(risk_code=risk_code):
                steps = [dict(frame=_solid_frame(130), captureStart=9.0)]

                def screen(_bot, _frame, rc=risk_code):
                    raise demo._End("unsafe_screen", rc, rc)

                _, stub, _, _ = self._run_script(
                    steps,
                    human_screen_fn=screen,
                    headers_fn=lambda _f, v=visible: Mock(visible_panels=set(v)),
                    down_fn=lambda code: True,
                )
                self.assertEqual(stub.observed, [])
                self.assertGreaterEqual(stub.resets, 1)
                self.assertEqual(stub.closed, 1)

    def test_chat_or_pause_menu_pixels_veto_even_with_whitelisted_header(self):
        chat_frame = _solid_frame(152)
        chat_frame[420:440, :390] = 0  # triggers _chat(frame)
        steps = [dict(frame=chat_frame, captureStart=10.0)]

        def screen(_bot, _frame):
            raise demo._End("unsafe_screen", "패널 waypoint", "panel_waypoint")

        _, stub, _, _ = self._run_script(
            steps,
            human_screen_fn=screen,
            headers_fn=lambda _f: Mock(visible_panels={"waypoint"}),
        )
        self.assertEqual(stub.observed, [])
        self.assertGreaterEqual(stub.resets, 1)

    def test_transition_requires_verified_zone_change_and_rejects_login_session_end(self):
        log_file = self.root.parent / "KakaoClient.txt"
        log_file.write_text(
            '2026/12/23 12:00:00 [INFO Client 1] Generating level 10 area "AreaA" with seed 111\n'
            "2026/12/23 12:00:01 [INFO Client 1] : 오검 마을에 진입했습니다.\n",
            encoding="utf-8",
        )
        steps = [
            dict(frame=_solid_frame(140), captureStart=1.0),
            dict(frame=_solid_frame(40), captureStart=1.5),  # loading after zone change
            dict(frame=_solid_frame(145), captureStart=2.0),  # rearm 1 in town
            dict(frame=_solid_frame(145), captureStart=2.1),  # rearm 2 in town
            dict(frame=_solid_frame(145), captureStart=2.2),  # rearm 3 -> recorded as town
            dict(frame=_solid_frame(30), captureStart=2.5),  # login/character select -> MUST NOT record!
        ]
        call_n = {"n": 0}

        def screen(_bot, _frame):
            call_n["n"] += 1
            if call_n["n"] == 1:
                return []
            if call_n["n"] == 2:
                # Write a genuine zone transition to the log before hud_missing check.
                with log_file.open("a", encoding="utf-8") as fp:
                    fp.write(
                        '2026/12/23 12:00:05 [INFO Client 1] Generating level 1 area "Town1" with seed 222\n'
                        "2026/12/23 12:00:05 [INFO Client 1] [SCENE] Set Source [클리어펠 야영지]\n"
                    )
                raise demo._End("unsafe_screen", "HUD 미감지", "hud_missing")
            if call_n["n"] in (3, 4, 5):
                return []
            # Session ended -> login screen!
            with log_file.open("a", encoding="utf-8") as fp:
                fp.write("2026/12/23 12:00:10 [INFO Client 1] [SCENE] Set Source [login]\n")
            raise demo._End("unsafe_screen", "HUD 미감지", "hud_missing")

        _, stub, _, _ = self._run_script(
            steps,
            human_screen_fn=screen,
            zone_log_path=log_file,
        )
        self.assertEqual([r["kind"] for r in stub.observed], ["field", "transition", "town", "town", "town"])
        self.assertEqual(stub.observed[1]["actions"], [])
        self.assertGreaterEqual(stub.resets, 1)

    def test_focus_loss_and_veto_keys_reset_sidecar_and_never_observe(self):
        steps = [
            dict(frame=_solid_frame(140), captureStart=1.0),
            dict(frame=_solid_frame(140), captureStart=2.0),
        ]
        guard_calls = {"n": 0}

        def guard(*, defer_ctrl=False):
            guard_calls["n"] += 1
            if guard_calls["n"] >= 6:
                raise demo._End("menu_or_edit")
            return False

        _, stub, pauses, _ = self._run_script(steps, guard_fn=guard)
        self.assertEqual(len(stub.observed), 1)
        self.assertIn("menu_or_edit", pauses)
        self.assertGreaterEqual(stub.resets, 1)
        self.assertEqual(stub.closed, 1)

        # Explicit focus loss resets sidecar and never observes unfocused frame.
        self.root = Path(tempfile.mkdtemp()) / "training"
        focus_steps = [
            dict(frame=_solid_frame(140), captureStart=1.0),
            dict(frame=_solid_frame(140), captureStart=2.0, focus=False),
        ]
        _, stub2, pauses2, _ = self._run_script(focus_steps)
        self.assertEqual(len(stub2.observed), 1)
        self.assertIn("focus_lost", pauses2)
        self.assertGreaterEqual(stub2.resets, 1)
        self.assertEqual(stub2.closed, 1)

    def test_sidecar_failures_never_break_main_capture_or_ui_recordings(self):
        class BrokenActivity:
            def __init__(self, root):
                pass

            def observe(self, *args, **kwargs):
                raise RuntimeError("observe boom")

            def reset(self):
                raise RuntimeError("reset boom")

            def close(self):
                raise RuntimeError("close boom")

        steps = [
            dict(frame=_solid_frame(140), captureStart=1.0),
            dict(frame=_solid_frame(145), captureStart=1.1),
        ]
        rec, _, _, _ = self._run_script(
            steps,
            down_fn=lambda code: code == 2,
            recorder_cls=BrokenActivity,
        )
        self.assertEqual(rec.status()["frames"], 2)

        # Also verify __init__ failure doesn't break capture
        def failing_init(root):
            raise OSError("init boom")

        self.root = Path(tempfile.mkdtemp()) / "training"
        rec2, _, _, _ = self._run_script(
            steps,
            down_fn=lambda code: code == 2,
            recorder_cls=failing_init,
        )
        self.assertEqual(rec2.status()["frames"], 2)

    def test_main_recording_excludes_long_idle_duplicates_but_keeps_context_actions_cursor_camera(self):
        # 25 identical idle frames, then 2 stationary firing frames (same image!),
        # then 10 identical idle frames, then 1 cursor-move frame, then 1 camera-change frame.
        base = _solid_frame(140)
        cam_changed = _solid_frame(140)
        cam_changed[100:240, 450:800] = 210

        steps = []
        # Frames 0..24: identical idle (25 frames)
        for i in range(25):
            steps.append(dict(frame=base.copy(), cursorX=480, cursorY=288, captureStart=10.0 + i * 0.08))
        # Frames 25..26: stationary firing/charge (same image, RMB held!)
        for i in range(25, 27):
            steps.append(dict(frame=base.copy(), cursorX=480, cursorY=288, captureStart=10.0 + i * 0.08))
        # Frames 27..38: post-action idle (12 frames; first several kept as post-context, tail suppressed)
        for i in range(27, 39):
            steps.append(dict(frame=base.copy(), cursorX=480, cursorY=288, captureStart=10.0 + i * 0.08))
        # Frame 39: aim hover (cursor moved, no buttons, same image)
        steps.append(dict(frame=base.copy(), cursorX=600, cursorY=200, captureStart=10.0 + 39 * 0.08))
        # Frame 40: camera change (visual changed, no buttons, same cursor)
        steps.append(dict(frame=cam_changed.copy(), cursorX=600, cursorY=200, captureStart=10.0 + 40 * 0.08))

        frame_num = {"i": -1}

        def screen(_bot, _frame):
            frame_num["i"] += 1
            return []

        def down(code):
            return code == 2 and frame_num["i"] in (25, 26)

        rec, stub, _, _ = self._run_script(steps, human_screen_fn=screen, down_fn=down)
        state = rec.status()

        self.assertEqual(len(stub.observed), 41)

        self.assertEqual(state["frames"], 41)

        folder = self.root / "sessions" / state["session"]
        rows = [json.loads(line) for line in (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
        events = [json.loads(line) for line in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines()]

        # Stationary firing/charge frames MUST be preserved!
        firing_indices = [idx for idx, r in enumerate(rows) if r["actions"] == ["mouse_right"]]
        self.assertEqual(len(firing_indices), 2)

        # Before key context MUST be present immediately before firing in the SAME segment!
        first_fire = firing_indices[0]
        self.assertGreater(first_fire, 0)
        self.assertEqual(rows[first_fire - 1]["actions"], [])
        self.assertEqual(rows[first_fire - 1]["segment"], rows[first_fire]["segment"])

        # After key context MUST be present immediately after firing (release + follow-up frames)!
        last_fire = firing_indices[-1]
        self.assertLess(last_fire + 2, len(rows))
        self.assertEqual(rows[last_fire + 1]["actions"], [])
        self.assertEqual(rows[last_fire + 1]["segment"], rows[last_fire]["segment"])

        # Events down/up match firing segment!
        self.assertEqual([e["event"] for e in events], ["down", "up"])
        self.assertEqual(events[0]["segment"], rows[first_fire]["segment"])
        self.assertEqual(events[1]["segment"], rows[last_fire + 1]["segment"])

        # Cursor movement (aim hover) and camera change MUST be kept at the end!
        self.assertEqual(rows[-2]["cursor"], [600 / 960, 200 / 576])
        self.assertEqual(rows[-1]["cursor"], [600 / 960, 200 / 576])
        last_img = cv2.imread(str(folder / rows[-1]["frame"]))
        self.assertGreater(float(last_img[120:220, 500:750].mean()), 190.0)

        # Primary recording format preserved: every manifest row has exact expected keys and jpg exists.
        for row in rows:
            self.assertTrue({"segment", "frame", "t", "actions", "cursor"}.issubset(row.keys()))
            self.assertTrue((folder / row["frame"]).is_file())

    def test_real_activity_recorder_integration_end_to_end(self):
        from play_runtime.vision_activity_recorder import ActivityRecorder

        log_file = self.root.parent / "KakaoClient.txt"
        log_file.write_text(
            "2026/12/23 12:00:00 [INFO Client 1] : 클리어펠 야영지에 진입했습니다.\n",
            encoding="utf-8",
        )
        town_frame = _solid_frame(140)
        waypoint_frame = _solid_frame(155)
        passive_frame = _solid_frame(165)
        chat_frame = _solid_frame(152)
        chat_frame[420:440, :390] = 0

        steps = [
            dict(frame=town_frame, cursorX=480, cursorY=288, captureStart=10.0, capturedAt=1700000100.0),
            dict(frame=waypoint_frame, cursorX=520, cursorY=260, captureStart=10.3, capturedAt=1700000100.3),
            dict(frame=passive_frame, cursorX=600, cursorY=300, captureStart=10.6, capturedAt=1700000100.6),
            dict(frame=chat_frame, cursorX=400, cursorY=400, captureStart=10.9, capturedAt=1700000100.9),
        ]
        idx = {"n": 0}

        def screen(_bot, frame):
            idx["n"] += 1
            if idx["n"] == 1:
                return []
            if idx["n"] == 2:
                raise demo._End("unsafe_screen", "패널 waypoint", "panel_waypoint")
            if idx["n"] == 3:
                raise demo._End("unsafe_screen", "패널 passive", "panel_passive")
            raise demo._End("unsafe_screen", "채팅 입력창", "chat")

        def headers(frame):
            m = float(frame.mean())
            if abs(m - 155.0) < 1.0:
                return Mock(visible_panels={"waypoint"})
            if abs(m - 165.0) < 1.0:
                return Mock(visible_panels={"passive"})
            return Mock(visible_panels=set())

        rec, real_activity, _, _ = self._run_script(
            steps,
            human_screen_fn=screen,
            headers_fn=headers,
            down_fn=lambda code: code == 1,
            zone_log_path=log_file,
            recorder_cls=ActivityRecorder,
        )
        self.assertIsNotNone(real_activity)
        self.assertTrue(real_activity._closed)
        manifest = real_activity.folder / "manifest.jsonl"
        self.assertTrue(manifest.is_file())
        rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([r["kind"] for r in rows], ["town", "waypoint", "passive"])
        self.assertEqual(rows[0]["utc_ms"], 1700000100000)
        self.assertEqual(rows[1]["actions"], ["mouse_left"])
        self.assertEqual(rows[2]["actions"], ["mouse_left"])

    def test_existing_check_screen_and_human_screen_guards_not_weakened(self):
        bot = Mock()
        bot.detect_any_ui_panel_open_bgr.return_value = False
        bot.is_active_ingame_hud_bgr.return_value = True
        bot.estimate_hp_mp_ratio_bgr.return_value = (0.9, 0.8)
        frame = _solid_frame(140)
        with patch("play_runtime.vision_io_core.death_banner", return_value=False), \
                patch("ui_header_detector.detect_ui_headers") as headers:
            for panel in ("waypoint", "passive", "skills", "world", "options", "social"):
                headers.return_value.visible_panels = {panel}
                with self.assertRaises(demo._End):
                    demo._check_screen(bot, frame)
                self.assertEqual(demo._human_screen(bot, frame), [panel])


if __name__ == "__main__":
    unittest.main()
