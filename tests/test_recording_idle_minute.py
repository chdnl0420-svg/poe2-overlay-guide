import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from play_runtime import demo_recording as demo
from play_runtime import learning_history


class ActiveTickStub:
    def __init__(self, root):
        self.root = Path(root)
        self.observed = []
        self.resets = 0
        self.closed = 0

    def observe(self, frame, t, kind, actions, cursor, *, utc_ms, active_tick=False):
        self.observed.append(
            dict(
                t=t,
                kind=kind,
                actions=list(actions),
                cursor=cursor,
                utc_ms=utc_ms,
                active_tick=active_tick,
            )
        )

    def reset(self):
        self.resets += 1

    def close(self):
        self.closed += 1


class LegacyStub:
    def __init__(self, root):
        self.root = Path(root)
        self.observed = []
        self.resets = 0
        self.closed = 0

    def observe(self, frame, t, kind, actions, cursor, *, utc_ms):
        self.observed.append(
            dict(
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
    def __init__(self, steps, *, width=960, height=576):
        self.steps = list(steps)
        self.width = width
        self.height = height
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
        self.focus = step.get("focus", True)
        frame = step.get("frame")
        if frame is None:
            frame = np.full((self.height, self.width, 3), 140, dtype=np.uint8)
        shot = dict(
            ok=step.get("ok", True),
            gameHwnd=step.get("gameHwnd", 7),
            cropFallback=step.get("cropFallback", False),
            cropX=0,
            cropY=0,
            cropWidth=self.width,
            cropHeight=self.height,
            cursorX=step.get("cursorX", self.width // 2),
            cursorY=step.get("cursorY", self.height // 2),
            captureStart=step["captureStart"],
            capturedAt=step.get("capturedAt", 1700000000.0 + float(step["captureStart"])),
        )
        if "error" in step:
            shot["error"] = step["error"]
        return shot, frame


def _base_frame(val=140, *, width=960, height=576):
    return np.full((height, width, 3), val, dtype=np.uint8)


def _moved_world_frame(shift=0):
    frame = _base_frame(140)
    x0 = 240 + shift
    frame[120:230, x0:x0 + 220] = 215
    frame[260:420, 460:720] = 90 + (shift % 60)
    return frame


def _draw_close_x(frame, x, y):
    frame[y - 6:y + 7, x - 6:x + 7] = (10, 20, 210)


class RecordingIdleMinuteTests(unittest.TestCase):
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
        width=960,
        height=576,
        keys=None,
        human_screen_fn=None,
        headers_fn=None,
        down_fn=None,
        guard_fn=None,
        hw_tick_fn=None,
        recorder_cls=ActiveTickStub,
        stop_on_step=None,
        touch_flag_on_step=None,
    ):
        rec = demo.DemoRecorder(self.root)
        source = ScriptedSource(steps, width=width, height=height)
        created = []
        transitions = []

        def make_activity(root):
            if recorder_cls is None:
                return None
            inst = recorder_cls(root)
            created.append(inst)
            return inst

        publish = rec._publish

        def observe_publish(stage, reason="", *args, **kwargs):
            publish(stage, reason, *args, **kwargs)
            transitions.append(
                dict(
                    step=source.idx,
                    stage=stage,
                    reason=reason,
                    running=bool(kwargs.get("running", False)),
                    frames=rec._state.get("frames", 0),
                    ui_frames=rec._state.get("ui_frames", 0),
                    recorded_seconds=rec._state.get("recorded_seconds", 0.0),
                )
            )
            if stage == "paused" and kwargs.get("running"):
                if source.idx >= len(steps):
                    rec._stop.set()
                elif reason == "focus_lost" and source.idx < len(steps):
                    source.focus = True

        if keys is None:
            keys = {
                1: "mouse_left",
                2: "mouse_right",
                32: "dodge",
                81: "skill_1",
                87: "move_up",
            }
        bot = Mock()
        bot.detect_any_ui_panel_open_bgr.return_value = False
        bot.is_active_ingame_hud_bgr.return_value = True
        bot.estimate_hp_mp_ratio_bgr.return_value = (0.9, 0.7)
        bot.detect_ground_loot_label_candidates_bgr.return_value = []

        if human_screen_fn is None:
            human_screen_fn = lambda _b, _f, _idx: []
        if headers_fn is None:
            headers_fn = lambda _f: Mock(visible_panels=set())
        if down_fn is None:
            down_fn = lambda _code, _idx: False
        if guard_fn is None:
            guard_fn = lambda _idx, *, defer_ctrl=False: False
        if hw_tick_fn is None:
            hw_tick_fn = lambda _idx: 1000

        def target_fn(target):
            if stop_on_step is not None and source.idx == stop_on_step:
                rec._stop.set()
            if touch_flag_on_step is not None and source.idx == touch_flag_on_step:
                self.flag.write_text("stopped", encoding="utf-8")
            if source.idx >= len(steps) and not source.focus:
                return None
            return target if source.focus else None

        patches = [
            patch.object(rec, "_publish", side_effect=observe_publish),
            patch.object(demo, "_verify"),
            patch.object(demo, "GameFrames", return_value=source),
            patch.object(demo, "_target", side_effect=target_fn),
            patch.object(demo, "_client", return_value=(0, 0, width, height)),
            patch.object(
                demo,
                "_human_screen",
                side_effect=lambda b, f: human_screen_fn(b, f, source.idx - 1),
            ),
            patch.object(demo, "_down", side_effect=lambda code: down_fn(code, source.idx - 1)),
            patch.object(
                demo,
                "_guard",
                side_effect=lambda *, defer_ctrl=False: guard_fn(
                    source.idx - 1, defer_ctrl=defer_ctrl
                ),
            ),
            patch.object(demo, "_last_input_tick", side_effect=lambda: hw_tick_fn(source.idx - 1)),
            patch.object(demo, "EconomyEvidenceCollector", return_value=Mock()),
            patch.object(
                demo,
                "ActivityRecorder",
                None if recorder_cls is None else Mock(side_effect=make_activity),
            ),
            patch("ui_header_detector.detect_ui_headers", side_effect=lambda f: headers_fn(f)),
            patch("play_runtime.panels.waypoint_layout", return_value=False),
            patch("play_runtime.poe2_quest_goal_matcher.find_poe2_log_path", return_value=None),
        ]

        rec._stop.wait = lambda timeout=None: rec._stop.is_set()
        for p in patches:
            p.__enter__()
        try:
            rec._run(bot, [self.flag], self.baseline, keys, (7, 1, 2))
        finally:
            for p in reversed(patches):
                p.__exit__(None, None, None)

        return rec, (created[0] if created else None), transitions

    def test_59_9s_keeps_all_eligible_field_frames_and_60_0s_pauses_idle(self):
        base = _base_frame(140)
        times = [10.0 + i * 3.0 for i in range(20)] + [69.9, 70.0, 75.0]
        steps = [dict(frame=base.copy(), captureStart=t) for t in times]

        rec, stub, transitions = self._run_script(steps)
        state = rec.status()

        self.assertEqual(state["frames"], 21)
        self.assertAlmostEqual(state["recorded_seconds"], 59.9, places=3)
        self.assertEqual(len(stub.observed), 21)
        self.assertGreaterEqual(stub.resets, 1)

        idle_pauses = [
            tr for tr in transitions if tr["running"] and tr["stage"] == "paused" and tr["reason"] == "idle"
        ]
        self.assertEqual(len(idle_pauses), 1)
        self.assertEqual(idle_pauses[0]["step"], 22)
        self.assertEqual(idle_pauses[0]["frames"], 21)
        self.assertAlmostEqual(idle_pauses[0]["recorded_seconds"], 59.9, places=3)

        before_60_pauses = [
            tr for tr in transitions if tr["running"] and tr["stage"] == "paused" and tr["step"] <= 21
        ]
        self.assertEqual(before_60_pauses, [])

    def test_timer_resets_on_1px_cursor_movement_wasd_dodge_stationary_shot_world_and_wheel(self):
        scenarios = ("cursor_1px_1080p", "wasd", "dodge", "stationary_shot", "world_move", "wheel")
        for name in scenarios:
            with self.subTest(scenario=name):
                self.root = Path(tempfile.mkdtemp()) / "training"
                width, height = (1920, 1080) if name == "cursor_1px_1080p" else (960, 576)
                base = _base_frame(140, width=width, height=height)
                moved = _moved_world_frame(20)
                has_release = name in ("wasd", "dodge", "stationary_shot")
                if has_release:
                    times = [0.0, 20.0, 40.0, 50.0, 50.1, 110.0, 110.1]
                else:
                    times = [0.0, 20.0, 40.0, 50.0, 70.0, 109.9, 110.0]
                steps = []
                for idx, t in enumerate(times):
                    frame = moved.copy() if (name == "world_move" and idx >= 3) else base.copy()
                    cx = (width // 2) + (1 if name == "cursor_1px_1080p" and idx >= 3 else 0)
                    steps.append(dict(frame=frame, cursorX=cx, cursorY=height // 2, captureStart=t))

                def down(code, idx, sc=name):
                    if idx != 3:
                        return False
                    if sc == "wasd":
                        return code == 87
                    if sc == "dodge":
                        return code == 32
                    if sc == "stationary_shot":
                        return code == 2
                    return False

                def hw_tick(idx, sc=name):
                    return 2000 if (sc == "wheel" and idx >= 3) else 1000

                rec, stub, transitions = self._run_script(
                    steps,
                    width=width,
                    height=height,
                    down_fn=down,
                    hw_tick_fn=hw_tick,
                )
                self.assertEqual(rec.status()["frames"], 6)
                idle_pauses = [
                    tr for tr in transitions
                    if tr["running"] and tr["stage"] == "paused" and tr["reason"] == "idle"
                ]
                self.assertEqual(len(idle_pauses), 1)
                self.assertEqual(idle_pauses[0]["step"], 7)
                if name == "wheel":
                    self.assertTrue(stub.observed[3]["active_tick"])
                    self.assertFalse(stub.observed[2]["active_tick"])

    def test_held_stationary_charge_never_pauses_until_60s_after_release(self):
        base = _base_frame(140)
        times = [0.0, 25.0, 50.0, 75.0, 75.5, 135.4, 135.5]
        steps = [dict(frame=base.copy(), captureStart=t) for t in times]

        def down(code, idx):
            return code == 2 and idx <= 3

        rec, _, transitions = self._run_script(steps, down_fn=down)
        self.assertEqual(rec.status()["frames"], 6)
        idle_pauses = [
            tr for tr in transitions if tr["running"] and tr["stage"] == "paused" and tr["reason"] == "idle"
        ]
        self.assertEqual(len(idle_pauses), 1)
        self.assertEqual(idle_pauses[0]["step"], 7)

    def test_passive_hud_animation_only_still_pauses_at_60s(self):
        steps = []
        times = [0.0, 15.0, 30.0, 45.0, 59.9, 60.0]
        for idx, t in enumerate(times):
            frame = _base_frame(140)
            val = 20 if idx % 2 == 0 else 235
            frame[0:95, :] = val
            frame[0:244, 0:191] = val
            frame[0:239, 769:960] = val
            frame[246:576, 0:434] = val
            frame[451:576, :] = val
            steps.append(dict(frame=frame, captureStart=t))

        rec, _, transitions = self._run_script(steps)
        self.assertEqual(rec.status()["frames"], 5)
        idle_pauses = [
            tr for tr in transitions if tr["running"] and tr["stage"] == "paused" and tr["reason"] == "idle"
        ]
        self.assertEqual(len(idle_pauses), 1)
        self.assertEqual(idle_pauses[0]["step"], 6)

    def test_idle_wake_resumes_immediately_breaks_continuity_and_excludes_paused_span(self):
        for wake_kind in ("cursor_1px", "stationary_shot", "world_move", "wheel"):
            with self.subTest(wake_kind=wake_kind):
                self.root = Path(tempfile.mkdtemp()) / "training"
                base = _base_frame(140)
                moved = _moved_world_frame(25)
                steps = [
                    dict(frame=base.copy(), cursorX=480, cursorY=288, captureStart=10.0),
                    dict(frame=base.copy(), cursorX=480, cursorY=288, captureStart=40.0),
                    dict(frame=base.copy(), cursorX=480, cursorY=288, captureStart=69.9),
                    dict(frame=base.copy(), cursorX=480, cursorY=288, captureStart=70.0),
                    dict(frame=base.copy(), cursorX=480, cursorY=288, captureStart=130.0),
                    dict(
                        frame=moved.copy() if wake_kind == "world_move" else base.copy(),
                        cursorX=481 if wake_kind == "cursor_1px" else 480,
                        cursorY=288,
                        captureStart=130.5,
                    ),
                    dict(
                        frame=moved.copy() if wake_kind == "world_move" else base.copy(),
                        cursorX=481 if wake_kind == "cursor_1px" else 480,
                        cursorY=288,
                        captureStart=131.5,
                    ),
                ]

                def down(code, idx, wk=wake_kind):
                    return wk == "stationary_shot" and idx == 5 and code == 2

                def hw_tick(idx, wk=wake_kind):
                    return 3000 if (wk == "wheel" and idx >= 5) else 1000

                rec, stub, transitions = self._run_script(steps, down_fn=down, hw_tick_fn=hw_tick)
                state = rec.status()

                self.assertEqual(state["frames"], 5)
                self.assertAlmostEqual(state["recorded_seconds"], 60.9, places=3)
                self.assertEqual(len(state["recording_folders"]), 2)

                folder0 = self.root / "sessions" / state["recording_folders"][0]
                folder1 = self.root / "sessions" / state["recording_folders"][1]
                rows0 = [json.loads(line) for line in (folder0 / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
                rows1 = [json.loads(line) for line in (folder1 / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
                self.assertEqual([r["segment"] for r in rows0], [0, 0, 0])
                self.assertEqual([r["t"] for r in rows0], [10.0, 40.0, 69.9])
                self.assertEqual([r["segment"] for r in rows1], [1, 1])
                self.assertEqual([r["t"] for r in rows1], [130.5, 131.5])
                if wake_kind == "stationary_shot":
                    self.assertEqual(rows1[0]["actions"], ["mouse_right"])

                sec0, _ = learning_history._segment(folder0)
                sec1, _ = learning_history._segment(folder1)
                self.assertAlmostEqual(sec0 + sec1, 60.9, places=3)

                self.assertEqual(len(stub.observed), 5)
                self.assertEqual([r["t"] for r in stub.observed], [10.0, 40.0, 69.9, 130.5, 131.5])

                rec_after_pause = [
                    tr for tr in transitions if tr["running"] and tr["stage"] == "recording" and tr["step"] == 6
                ]
                self.assertTrue(rec_after_pause)

    def test_shared_timer_across_field_and_ui_with_drag_cursor_wheel_and_verified_panel(self):
        base = _base_frame(140)
        steps = [
            dict(frame=base.copy(), cursorX=700, cursorY=300, captureStart=0.0),
            dict(frame=base.copy(), cursorX=700, cursorY=300, captureStart=30.0),
            dict(frame=base.copy(), cursorX=701, cursorY=300, captureStart=50.0),
            dict(frame=base.copy(), cursorX=701, cursorY=300, captureStart=90.0),
            dict(frame=base.copy(), cursorX=705, cursorY=300, captureStart=95.0),
            dict(frame=base.copy(), cursorX=705, cursorY=300, captureStart=135.0),
            dict(frame=base.copy(), cursorX=705, cursorY=300, captureStart=194.9),
            dict(frame=base.copy(), cursorX=705, cursorY=300, captureStart=195.0),
            dict(frame=base.copy(), cursorX=705, cursorY=300, captureStart=210.0),
        ]

        def screen(_b, _f, idx):
            if idx == 0:
                return []
            if idx in (1, 2, 3, 4):
                return ["inventory", "stash"]
            raise demo._End("unsafe_screen", "패널 passive", "panel_passive")

        def headers(_f):
            return Mock(visible_panels={"passive"})

        def down(code, idx):
            return code == 1 and idx in (3, 4)

        def hw_tick(idx):
            if idx >= 8:
                return 3000
            if idx >= 5:
                return 2000
            return 1000

        rec, stub, transitions = self._run_script(
            steps,
            human_screen_fn=screen,
            headers_fn=headers,
            down_fn=down,
            hw_tick_fn=hw_tick,
        )

        self.assertEqual([r["t"] for r in stub.observed], [0.0, 30.0, 50.0, 90.0, 95.0, 135.0, 194.9, 210.0])
        self.assertEqual(stub.observed[5]["kind"], "passive")
        self.assertTrue(stub.observed[5]["active_tick"])
        self.assertEqual(stub.observed[-1]["kind"], "passive")
        self.assertTrue(stub.observed[-1]["active_tick"])

        idle_pauses = [
            tr for tr in transitions if tr["running"] and tr["stage"] == "paused" and tr["reason"] == "idle"
        ]
        self.assertEqual(len(idle_pauses), 1)
        self.assertEqual(idle_pauses[0]["step"], 8)

    def test_shared_timer_pauses_at_60s_across_idle_field_to_idle_inventory(self):
        base = _base_frame(140)
        steps = [
            dict(frame=base.copy(), cursorX=700, cursorY=300, captureStart=0.0),
            dict(frame=base.copy(), cursorX=700, cursorY=300, captureStart=30.0),
            dict(frame=base.copy(), cursorX=700, cursorY=300, captureStart=59.9),
            dict(frame=base.copy(), cursorX=700, cursorY=300, captureStart=60.0),
            dict(frame=base.copy(), cursorX=701, cursorY=300, captureStart=80.0),
        ]

        def screen(_b, _f, idx):
            return [] if idx == 0 else ["inventory"]

        rec, stub, transitions = self._run_script(steps, human_screen_fn=screen)
        self.assertEqual([r["t"] for r in stub.observed], [0.0, 30.0, 59.9, 80.0])
        self.assertEqual(rec.status()["ui_frames"], 3)
        idle_pauses = [
            tr for tr in transitions if tr["running"] and tr["stage"] == "paused" and tr["reason"] == "idle"
        ]
        self.assertEqual(len(idle_pauses), 1)
        self.assertEqual(idle_pauses[0]["step"], 4)

    def test_legacy_recorder_mock_and_absent_recorder_preserved_with_wheel_input(self):
        base = _base_frame(140)
        steps = [
            dict(frame=base.copy(), captureStart=0.0),
            dict(frame=base.copy(), captureStart=50.0),
            dict(frame=base.copy(), captureStart=109.9),
        ]

        def hw_tick(idx):
            return 2000 if idx >= 1 else 1000

        rec_legacy, legacy_stub, _ = self._run_script(steps, hw_tick_fn=hw_tick, recorder_cls=LegacyStub)
        self.assertEqual(rec_legacy.status()["frames"], 3)
        self.assertEqual(len(legacy_stub.observed), 3)

        self.root = Path(tempfile.mkdtemp()) / "training"
        rec_none, none_stub, _ = self._run_script(steps, hw_tick_fn=hw_tick, recorder_cls=None)
        self.assertIsNone(none_stub)
        self.assertEqual(rec_none.status()["frames"], 3)

    def test_stale_focus_and_other_app_input_reset_idle_continuity_and_never_leak(self):
        base = _base_frame(140)
        steps = [
            dict(frame=base.copy(), captureStart=0.0),
            dict(frame=base.copy(), captureStart=55.0),
            dict(frame=base.copy(), captureStart=56.0, focus=False),
            dict(frame=base.copy(), captureStart=70.0),
            dict(frame=base.copy(), captureStart=70.1),
            dict(frame=base.copy(), captureStart=70.2),
            dict(frame=base.copy(), captureStart=130.1),
            dict(frame=base.copy(), captureStart=130.2),
        ]

        def hw_tick(idx):
            return 9000 if idx >= 2 else 1000

        rec, stub, transitions = self._run_script(steps, hw_tick_fn=hw_tick)

        self.assertEqual([r["t"] for r in stub.observed], [0.0, 55.0, 70.0, 70.1, 70.2])
        self.assertFalse(any(r["active_tick"] for r in stub.observed))

        focus_pauses = [
            tr for tr in transitions if tr["running"] and tr["stage"] == "paused" and tr["reason"] == "focus_lost"
        ]
        self.assertTrue(focus_pauses)

        idle_after_return = [
            tr for tr in transitions
            if tr["running"] and tr["stage"] == "paused" and tr["reason"] == "idle" and tr["step"] >= 6
        ]
        self.assertEqual(len(idle_after_return), 1)
        self.assertEqual(idle_after_return[0]["step"], 7)

    def test_protected_privacy_screens_are_separate_reasons_reset_stale_idle_and_emit_no_raw_data(self):
        base = _base_frame(140)
        trade_frame = _base_frame(140)
        _draw_close_x(trade_frame, 327, 51)
        steps = [
            dict(frame=base.copy(), cursorX=720, cursorY=300, captureStart=0.0),
            dict(frame=base.copy(), cursorX=720, cursorY=300, captureStart=55.0),
            dict(frame=base.copy(), cursorX=720, cursorY=300, captureStart=56.0),
            dict(frame=trade_frame.copy(), cursorX=720, cursorY=300, captureStart=57.0),
            dict(frame=base.copy(), cursorX=720, cursorY=300, captureStart=70.0),
            dict(frame=base.copy(), cursorX=720, cursorY=300, captureStart=70.1),
            dict(frame=base.copy(), cursorX=720, cursorY=300, captureStart=70.2),
            dict(frame=base.copy(), cursorX=720, cursorY=300, captureStart=130.1),
            dict(frame=base.copy(), cursorX=720, cursorY=300, captureStart=130.2),
        ]

        def screen(_b, _f, idx):
            if idx == 2:
                raise demo._End("unsafe_screen", "일시정지 메뉴", "pause_menu")
            if idx == 3:
                return ["inventory"]
            return []

        def hw_tick(idx):
            return 5000 if idx >= 2 else 1000

        rec, stub, transitions = self._run_script(steps, human_screen_fn=screen, hw_tick_fn=hw_tick)

        self.assertEqual([r["t"] for r in stub.observed], [0.0, 55.0, 57.0, 70.0, 70.1, 70.2])
        self.assertFalse(any(r["active_tick"] for r in stub.observed))
        unsafe_pauses = [
            tr for tr in transitions if tr["running"] and tr["stage"] == "paused" and tr["reason"] == "unsafe_screen"
        ]
        self.assertTrue(unsafe_pauses)

        idle_after_recovery = [
            tr for tr in transitions
            if tr["running"] and tr["stage"] == "paused" and tr["reason"] == "idle" and tr["step"] >= 7
        ]
        self.assertEqual(len(idle_after_recovery), 1)
        self.assertEqual(idle_after_recovery[0]["step"], 8)

    def test_stop_flag_and_stop_honored_while_idle_paused(self):
        base = _base_frame(140)
        steps = [
            dict(frame=base.copy(), captureStart=0.0),
            dict(frame=base.copy(), captureStart=60.0),
            dict(frame=base.copy(), captureStart=70.0),
            dict(frame=base.copy(), captureStart=80.0),
        ]
        rec_flag, _, _ = self._run_script(steps, touch_flag_on_step=2)
        self.assertFalse(rec_flag.status()["running"])
        self.assertEqual(rec_flag.status()["reason"], "stop_flag")

        self.flag.write_text("ok", encoding="utf-8")
        self.baseline = demo._flags([self.flag])
        self.root = Path(tempfile.mkdtemp()) / "training"
        rec_stop, _, _ = self._run_script(steps, stop_on_step=2)
        self.assertFalse(rec_stop.status()["running"])
        self.assertEqual(rec_stop.status()["reason"], "stopped")

    def test_monotonic_capture_t_never_mixes_utc_captured_at(self):
        base = _base_frame(140)
        steps = [
            dict(frame=base.copy(), captureStart=100.0, capturedAt=1700000000.0),
            dict(frame=base.copy(), captureStart=159.9, capturedAt=1700009999.0),
            dict(frame=base.copy(), captureStart=160.0, capturedAt=1700000001.0),
        ]
        rec, _, transitions = self._run_script(steps)
        state = rec.status()
        self.assertEqual(state["frames"], 2)
        self.assertAlmostEqual(state["recorded_seconds"], 59.9, places=3)
        idle_pauses = [
            tr for tr in transitions if tr["running"] and tr["stage"] == "paused" and tr["reason"] == "idle"
        ]
        self.assertEqual(len(idle_pauses), 1)
        self.assertEqual(idle_pauses[0]["step"], 3)


if __name__ == "__main__":
    unittest.main()
