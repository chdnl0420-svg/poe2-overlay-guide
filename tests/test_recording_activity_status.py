"""Synthetic and mocked TDD tests for DemoRecorder activity metrics and status hooks."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from play_runtime import demo_recording as demo
from play_runtime.vision_activity_recorder import ActivityRecorder


class FakeClock:
    def __init__(self, start=100.0):
        self.now = float(start)

    def monotonic(self):
        return self.now

    def set(self, value):
        val = float(value)
        if val > self.now:
            self.now = val


class PersistingStub:
    """Stub ActivityRecorder supporting saved rows, ignored None, and multi-row flushes."""

    def __init__(self, root, *, plan=None, track_count=True):
        self.root = Path(root)
        self.observed = []
        self.resets = 0
        self.closed = 0
        self._plan = list(plan) if plan is not None else None
        self._idx = 0
        if track_count:
            self.count = 0

    def observe(self, frame, t, kind, actions, cursor, *, utc_ms):
        self.observed.append(dict(t=t, kind=kind, actions=list(actions), cursor=cursor, utc_ms=utc_ms))
        if self._plan is not None:
            saved = self._plan[self._idx] if self._idx < len(self._plan) else 0
            self._idx += 1
        else:
            saved = 1
        if saved <= 0:
            return None
        if hasattr(self, "count"):
            self.count += int(saved)
        return {"kind": kind, "t": t, "frame": f"frames/{self._idx:08d}.jpg"}

    def reset(self):
        self.resets += 1

    def close(self):
        self.closed += 1


class ScriptedSource:
    def __init__(self, steps, clock):
        self.steps = list(steps)
        self.clock = clock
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
        if "captureStart" in step:
            self.clock.set(step["captureStart"])
        if step.get("focus") is False:
            self.focus = False
        if step.get("ok") is False:
            return dict(ok=False, error=step.get("error", "NO_FRESH_FRAME")), None
        shot = dict(
            ok=True,
            gameHwnd=step.get("gameHwnd", 7),
            cropFallback=step.get("cropFallback", False),
            cropX=0,
            cropY=0,
            cropWidth=960,
            cropHeight=576,
            cursorX=step.get("cursorX", 480),
            cursorY=step.get("cursorY", 288),
            captureStart=step.get("captureStart", self.clock.now),
            capturedAt=step.get("capturedAt", 1700000000.0 + self.clock.now),
        )
        return shot, step.get("frame")


def _solid_frame(val=140):
    return np.full((576, 960, 3), val, dtype=np.uint8)


class RecordingActivityStatusTests(unittest.TestCase):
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
        recorder_factory=None,
        clock=None,
        stop_on_exhausted_focus=True,
    ):
        clock = clock or FakeClock(100.0)
        rec = demo.DemoRecorder(self.root)
        source = ScriptedSource(steps, clock)
        created = []
        published = []

        def make_activity(root):
            inst = recorder_factory(root) if recorder_factory is not None else PersistingStub(root)
            created.append(inst)
            return inst

        orig_publish = rec._publish

        def observe_publish(stage, reason="", *args, **kwargs):
            orig_publish(stage, reason, *args, **kwargs)
            snap = rec._state.copy()
            status_path = self.root / "recorder_status.json"
            disk = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else None
            published.append((snap, disk))
            if (
                stop_on_exhausted_focus
                and stage == "paused"
                and kwargs.get("running")
                and (
                    (source.idx >= len(steps) and not source.focus)
                    or reason == "menu_or_edit"
                )
            ):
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

        def target_fn(target):
            if source.idx >= len(steps) and not source.focus:
                return None
            return target if source.focus else None

        wait_calls = {"n": 0}

        def fake_wait(timeout=None):
            wait_calls["n"] += 1
            if wait_calls["n"] > 500:
                rec._stop.set()
            if timeout and timeout > 0:
                clock.now += float(timeout)
            return rec._stop.is_set()

        rec._stop.wait = fake_wait

        patches = [
            patch.object(rec, "_publish", side_effect=observe_publish),
            patch.object(demo.time, "monotonic", side_effect=clock.monotonic),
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

        try:
            for p in patches:
                p.__enter__()
            rec._run(bot, [self.flag], self.baseline, keys, (7, 1, 2))
        finally:
            for p in reversed(patches):
                p.__exit__(None, None, None)

        return rec, (created[0] if created else None), published, source

    def test_initial_status_and_fresh_start_reset_all_metrics(self):
        rec = demo.DemoRecorder(self.root)
        init = rec.status()
        self.assertEqual(init["activity_frames"], 0)
        self.assertEqual(init["activity_ui_frames"], 0)
        self.assertEqual(init["active_seconds"], 0.0)
        self.assertEqual(init["recorded_seconds"], 0.0)

        rec._state.update(
            frames=15,
            ui_frames=4,
            observation_frames=2,
            activity_frames=19,
            activity_ui_frames=7,
            events=5,
            recorded_seconds=12.5,
            active_seconds=18.25,
        )
        rec._publish("recording", running=False)
        disk_before = json.loads((self.root / "recorder_status.json").read_text(encoding="utf-8"))
        self.assertEqual(disk_before["activity_frames"], 19)
        self.assertEqual(disk_before["activity_ui_frames"], 7)
        self.assertAlmostEqual(disk_before["active_seconds"], 18.25)
        self.assertAlmostEqual(disk_before["recorded_seconds"], 12.5)

        fake_bot = Mock(STOP_FLAG=self.flag, OVERLAY_STOP_FLAG=self.flag, STREAM_STOP_FLAG=self.flag)
        fake_ctrl = Mock()
        started = {}

        def fake_run(bot, paths, baseline, keys, target):
            started["state"] = rec.status()
            started["disk"] = json.loads((self.root / "recorder_status.json").read_text(encoding="utf-8"))
            rec._publish("focus", "stopped", running=False)

        with patch.object(demo, "_flags", return_value=self.baseline), \
                patch.object(demo, "_load_bindings", return_value={2: "mouse_right"}), \
                patch.object(demo, "_activate", return_value=(7, 1, 2)), \
                patch.object(rec, "_run", side_effect=fake_run), \
                patch.dict("sys.modules", {
                    "play_runtime.controller": fake_ctrl,
                    "play_runtime.poe2_local_reflex_bot": fake_bot,
                }):
            rec.start()
            rec.shutdown()

        self.assertEqual(started["state"]["activity_frames"], 0)
        self.assertEqual(started["state"]["activity_ui_frames"], 0)
        self.assertEqual(started["state"]["active_seconds"], 0.0)
        self.assertEqual(started["state"]["recorded_seconds"], 0.0)
        self.assertEqual(started["disk"]["activity_frames"], 0)
        self.assertEqual(started["disk"]["activity_ui_frames"], 0)
        self.assertEqual(started["disk"]["active_seconds"], 0.0)
        self.assertEqual(started["disk"]["recorded_seconds"], 0.0)

    def test_activity_frames_uses_actual_persisted_count_never_ignored(self):
        steps = [
            dict(frame=_solid_frame(140), captureStart=100.0),
            dict(frame=_solid_frame(142), captureStart=100.2),
            dict(frame=_solid_frame(144), captureStart=100.4),
            dict(frame=_solid_frame(146), captureStart=100.6),
        ]
        # Plan: save 1, ignore (0/None), flush before-context + current (2), ignore (0/None) => 3 actual rows
        rec, stub, _, _ = self._run_script(
            steps,
            recorder_factory=lambda root: PersistingStub(root, plan=[1, 0, 2, 0], track_count=True),
        )
        state = rec.status()
        disk = json.loads((self.root / "recorder_status.json").read_text(encoding="utf-8"))
        self.assertEqual(stub.count, 3)
        self.assertEqual(state["activity_frames"], 3)
        self.assertEqual(disk["activity_frames"], 3)
        self.assertEqual(state["activity_ui_frames"], 0)
        self.assertEqual(disk["activity_ui_frames"], 0)

        # Also test return-value-only stub (no .count attribute): dict counts 1, None counts 0.
        self.root = Path(tempfile.mkdtemp()) / "training"
        rec2, _, _, _ = self._run_script(
            steps,
            recorder_factory=lambda root: PersistingStub(root, plan=[1, 0, 1, 0], track_count=False),
        )
        self.assertEqual(rec2.status()["activity_frames"], 2)
        self.assertEqual(rec2.status()["activity_ui_frames"], 0)

    def test_field_overlap_and_no_double_counting_simultaneous_channels(self):
        steps = [
            dict(frame=_solid_frame(140), captureStart=100.0),
            dict(frame=_solid_frame(150), captureStart=100.5),
            dict(frame=_solid_frame(160), captureStart=101.0),
            dict(frame=_solid_frame(170), captureStart=101.5),
        ]
        rec, stub, _, _ = self._run_script(steps)
        state = rec.status()
        disk = json.loads((self.root / "recorder_status.json").read_text(encoding="utf-8"))
        self.assertEqual(state["frames"], 4)
        self.assertEqual(state["activity_frames"], 4)
        self.assertEqual(state["activity_ui_frames"], 0)
        self.assertAlmostEqual(state["recorded_seconds"], 1.5, places=2)
        self.assertAlmostEqual(state["active_seconds"], 1.5, places=2)
        self.assertEqual(disk["activity_frames"], state["activity_frames"])
        self.assertEqual(disk["activity_ui_frames"], state["activity_ui_frames"])
        self.assertAlmostEqual(disk["active_seconds"], state["active_seconds"], places=4)
        self.assertAlmostEqual(disk["recorded_seconds"], state["recorded_seconds"], places=4)

    def test_whitelisted_sidecar_ui_panels_show_recording_and_count_activity_ui_frames(self):
        scenarios = [
            ("panel_waypoint", {"waypoint"}, "waypoint"),
            ("panel_passive", {"passive"}, "passive"),
            ("panel_skills", {"skills"}, "skill"),
            ("panel_quest", {"quest"}, "quest"),
            ("panel_world", {"world"}, "map"),
        ]
        for risk_code, visible, expected_kind in scenarios:
            with self.subTest(kind=expected_kind):
                self.root = Path(tempfile.mkdtemp()) / "training"
                steps = [
                    dict(frame=_solid_frame(135), cursorX=300, cursorY=220, captureStart=100.0),
                    dict(frame=_solid_frame(145), cursorX=420, cursorY=260, captureStart=100.5),
                    dict(frame=_solid_frame(155), cursorX=540, cursorY=300, captureStart=101.0),
                ]

                def screen(_bot, _frame, rc=risk_code):
                    raise demo._End("unsafe_screen", rc, rc)

                rec, stub, published, _ = self._run_script(
                    steps,
                    human_screen_fn=screen,
                    headers_fn=lambda _f, v=visible: Mock(visible_panels=set(v)),
                    down_fn=lambda code: code == 1,
                )
                self.assertEqual(rec.status()["frames"], 0)
                self.assertEqual(rec.status()["ui_frames"], 0)
                self.assertEqual(rec.status()["activity_frames"], 3)
                self.assertEqual(rec.status()["activity_ui_frames"], 3)
                self.assertAlmostEqual(rec.status()["recorded_seconds"], 0.0, places=4)
                self.assertAlmostEqual(rec.status()["active_seconds"], 1.0, places=2)

                recording_publishes = [
                    (snap, disk) for snap, disk in published
                    if snap.get("running") and snap.get("stage") == "recording"
                ]
                self.assertTrue(recording_publishes, f"expected live recording status for {expected_kind}")
                last_live_snap, last_live_disk = recording_publishes[-1]
                self.assertTrue(last_live_snap["running"])
                self.assertEqual(last_live_snap["stage"], "recording")
                self.assertEqual(last_live_snap["reason"], "")
                self.assertEqual(last_live_snap["activity_ui_frames"], 3)
                self.assertEqual(last_live_disk["stage"], "recording")
                self.assertEqual(last_live_disk["reason"], "")
                self.assertEqual(last_live_disk["activity_ui_frames"], 3)

    def test_ignored_whitelisted_ui_frame_never_counts_or_overrides_pause(self):
        steps = [
            dict(frame=_solid_frame(135), cursorX=300, cursorY=220, captureStart=100.0),
        ]

        def screen(_bot, _frame):
            raise demo._End("unsafe_screen", "패널 waypoint", "panel_waypoint")

        rec, _, published, _ = self._run_script(
            steps,
            human_screen_fn=screen,
            headers_fn=lambda _f: Mock(visible_panels={"waypoint"}),
            recorder_factory=lambda root: PersistingStub(root, plan=[0], track_count=True),
        )
        self.assertEqual(rec.status()["activity_frames"], 0)
        self.assertEqual(rec.status()["activity_ui_frames"], 0)
        self.assertEqual(rec.status()["active_seconds"], 0.0)
        self.assertFalse(any(s.get("stage") == "recording" for s, _ in published))
        self.assertTrue(
            any(s.get("stage") == "paused" and s.get("reason") == "unsafe_screen" for s, _ in published)
        )

    def test_inventory_stash_vendor_not_counted_as_sidecar_only_or_double_timed(self):
        steps = [
            dict(frame=_solid_frame(140), cursorX=720, cursorY=300, captureStart=100.0),
            dict(frame=_solid_frame(145), cursorX=740, cursorY=310, captureStart=100.5),
            dict(frame=_solid_frame(150), cursorX=760, cursorY=320, captureStart=101.0),
        ]
        rec, stub, _, _ = self._run_script(
            steps,
            human_screen_fn=lambda _b, _f: ["inventory"],
            down_fn=lambda code: code == 1,
        )
        state = rec.status()
        self.assertEqual(state["ui_frames"], 3)
        self.assertEqual(state["activity_frames"], 3)
        self.assertEqual(state["activity_ui_frames"], 0)
        self.assertAlmostEqual(state["active_seconds"], 1.0, places=2)
        self.assertAlmostEqual(state["recorded_seconds"], 0.0, places=4)

    def test_protected_screens_death_focus_timeout_and_veto_never_overridden(self):
        # 1. Protected screens including chat, account/social/options, and death
        protected = [
            ("chat", set(), False),
            ("panel_options", {"options"}, False),
            ("panel_social", {"social"}, False),
            ("panel_account", {"account"}, False),
            ("death", set(), True),  # sidecar may observe death, but NEVER override pause or count as activity_ui_frames
        ]
        for risk_code, visible, expect_activity_saved in protected:
            with self.subTest(risk_code=risk_code):
                self.root = Path(tempfile.mkdtemp()) / "training"
                frame = _solid_frame(135)
                if risk_code == "chat":
                    frame[420:440, :390] = 0
                steps = [dict(frame=frame, captureStart=100.0)]

                def screen(_bot, _frame, rc=risk_code):
                    raise demo._End("unsafe_screen", rc, rc)

                rec, _, published, _ = self._run_script(
                    steps,
                    human_screen_fn=screen,
                    headers_fn=lambda _f, v=visible: Mock(visible_panels=set(v)),
                )
                state = rec.status()
                self.assertEqual(state["activity_ui_frames"], 0)
                self.assertEqual(state["activity_frames"], 1 if expect_activity_saved else 0)
                self.assertFalse(any(s.get("stage") == "recording" for s, _ in published))
                self.assertTrue(
                    any(
                        s.get("stage") == "paused"
                        and s.get("reason") == "unsafe_screen"
                        and s.get("risk_code") == risk_code
                        for s, _ in published
                    )
                )

        # 2. Frame timeout never overridden
        self.root = Path(tempfile.mkdtemp()) / "training"
        rec_to, _, pub_to, _ = self._run_script(
            [dict(ok=False, error="NO_FRESH_FRAME", captureStart=100.0)]
        )
        self.assertEqual(rec_to.status()["activity_ui_frames"], 0)
        self.assertTrue(any(s.get("stage") == "paused" and s.get("reason") == "frame_timeout" for s, _ in pub_to))

        # 3. Focus lost never overridden
        self.root = Path(tempfile.mkdtemp()) / "training"
        rec_fl, _, pub_fl, _ = self._run_script(
            [dict(frame=_solid_frame(140), focus=False, captureStart=100.0)]
        )
        self.assertEqual(rec_fl.status()["activity_ui_frames"], 0)
        self.assertTrue(any(s.get("stage") == "paused" and s.get("reason") == "focus_lost" for s, _ in pub_fl))

        # 4. Veto key (menu_or_edit) never overridden even if a whitelisted header were visible
        self.root = Path(tempfile.mkdtemp()) / "training"
        guard_calls = {"n": 0}

        def guard(*, defer_ctrl=False):
            guard_calls["n"] += 1
            if guard_calls["n"] >= 3:
                raise demo._End("menu_or_edit")
            return False

        rec_vt, _, pub_vt, _ = self._run_script(
            [dict(frame=_solid_frame(140), captureStart=100.0)],
            guard_fn=guard,
            headers_fn=lambda _f: Mock(visible_panels={"waypoint"}),
        )
        self.assertEqual(rec_vt.status()["activity_ui_frames"], 0)
        self.assertTrue(any(s.get("stage") == "paused" and s.get("reason") == "menu_or_edit" for s, _ in pub_vt))

    def test_active_seconds_excludes_pause_gaps_across_field_and_sidecar_ui(self):
        # Field: 100.0, 100.5, 101.0 (+1.0s)
        # Chat pause: 102.0 (gap 101.0..120.0 = 19s excluded!)
        # Waypoint sidecar UI: 120.0, 121.0, 122.0 (+2.0s)
        # Frame timeout pause: 123.0 (gap 122.0..140.0 = 18s excluded!)
        # Rearm 3 frames + Field resume: 140.0, 140.1, 140.2 (rearm 1,2,3->recorded), 140.7 (+0.5s)
        chat_frame = _solid_frame(152)
        chat_frame[420:440, :390] = 0
        steps = [
            dict(frame=_solid_frame(140), captureStart=100.0),
            dict(frame=_solid_frame(150), captureStart=100.5),
            dict(frame=_solid_frame(160), captureStart=101.0),
            dict(frame=chat_frame, captureStart=102.0),
            dict(frame=_solid_frame(135), cursorX=300, cursorY=220, captureStart=120.0),
            dict(frame=_solid_frame(145), cursorX=400, cursorY=260, captureStart=121.0),
            dict(frame=_solid_frame(155), cursorX=500, cursorY=300, captureStart=122.0),
            dict(ok=False, error="NO_FRESH_FRAME", captureStart=123.0),
            dict(frame=_solid_frame(142), captureStart=140.0),
            dict(frame=_solid_frame(142), captureStart=140.1),
            dict(frame=_solid_frame(142), captureStart=140.2),
            dict(frame=_solid_frame(162), captureStart=140.7),
        ]
        idx = {"n": 0}

        def screen(_bot, frame):
            idx["n"] += 1
            if idx["n"] in (1, 2, 3):
                return []
            if idx["n"] == 4:
                raise demo._End("unsafe_screen", "채팅 입력창", "chat")
            if idx["n"] in (5, 6, 7):
                raise demo._End("unsafe_screen", "패널 waypoint", "panel_waypoint")
            return []

        def headers(frame):
            if idx["n"] in (5, 6, 7):
                return Mock(visible_panels={"waypoint"})
            return Mock(visible_panels=set())

        rec, _, _, _ = self._run_script(steps, human_screen_fn=screen, headers_fn=headers)
        state = rec.status()
        # recorded_seconds: field 1.0s + resumed field 0.5s = 1.5s
        self.assertAlmostEqual(state["recorded_seconds"], 1.5, places=2)
        # active_seconds: field 1.0s + waypoint 2.0s + resumed field 0.5s = 3.5s (37s of pauses excluded!)
        self.assertAlmostEqual(state["active_seconds"], 3.5, places=2)
        self.assertEqual(state["frames"], 5)
        self.assertEqual(state["activity_ui_frames"], 3)
        self.assertEqual(state["activity_frames"], 8)

    def test_real_activity_recorder_end_to_end_metrics_and_status_transitions(self):
        log_file = self.root.parent / "KakaoClient.txt"
        log_file.write_text(
            "2026/12/23 12:00:00 [INFO Client 1] : 클리어펠 야영지에 진입했습니다.\n",
            encoding="utf-8",
        )
        town_frame = _solid_frame(140)
        wp_frame_1 = _solid_frame(155)
        wp_frame_2 = _solid_frame(155)  # identical frame + identical cursor -> deduped/ignored by ActivityRecorder!
        wp_frame_3 = _solid_frame(155)  # cursor moves -> saved!
        passive_frame = _solid_frame(165)
        chat_frame = _solid_frame(152)
        chat_frame[420:440, :390] = 0

        steps = [
            dict(frame=town_frame, cursorX=480, cursorY=288, captureStart=100.0, capturedAt=1700000100.0),
            dict(frame=wp_frame_1, cursorX=520, cursorY=260, captureStart=100.5, capturedAt=1700000100.5),
            dict(frame=wp_frame_2, cursorX=520, cursorY=260, captureStart=100.53, capturedAt=1700000100.53),
            dict(frame=wp_frame_3, cursorX=640, cursorY=320, captureStart=101.0, capturedAt=1700000101.0),
            dict(frame=passive_frame, cursorX=700, cursorY=340, captureStart=101.5, capturedAt=1700000101.5),
            dict(frame=chat_frame, cursorX=400, cursorY=400, captureStart=102.0, capturedAt=1700000102.0),
        ]
        idx = {"n": 0}

        def screen(_bot, _frame):
            idx["n"] += 1
            if idx["n"] == 1:
                return []
            if idx["n"] in (2, 3, 4):
                raise demo._End("unsafe_screen", "패널 waypoint", "panel_waypoint")
            if idx["n"] == 5:
                raise demo._End("unsafe_screen", "패널 passive", "panel_passive")
            raise demo._End("unsafe_screen", "채팅 입력창", "chat")

        def headers(frame):
            m = float(frame.mean())
            if abs(m - 155.0) < 1.0:
                return Mock(visible_panels={"waypoint"})
            if abs(m - 165.0) < 1.0:
                return Mock(visible_panels={"passive"})
            return Mock(visible_panels=set())

        rec, real_activity, published, _ = self._run_script(
            steps,
            human_screen_fn=screen,
            headers_fn=headers,
            down_fn=lambda code: False,
            zone_log_path=log_file,
            recorder_factory=ActivityRecorder,
        )
        self.assertIsNotNone(real_activity)
        manifest = real_activity.folder / "manifest.jsonl"
        rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines()]
        ui_rows = [r for r in rows if r["kind"] in ("waypoint", "passive", "skill", "quest", "map")]

        state = rec.status()
        disk = json.loads((self.root / "recorder_status.json").read_text(encoding="utf-8"))
        self.assertEqual(state["activity_frames"], len(rows))
        self.assertEqual(state["activity_frames"], real_activity.count)
        self.assertEqual(state["activity_ui_frames"], len(ui_rows))
        self.assertEqual(disk["activity_frames"], state["activity_frames"])
        self.assertEqual(disk["activity_ui_frames"], state["activity_ui_frames"])
        self.assertGreater(state["active_seconds"], 0.9)

        # During waypoint/passive saving, stage was recording with empty reason; chat switched back to paused.
        live_ui_states = [
            s for s, _ in published
            if s.get("running") and s.get("stage") == "recording" and s.get("activity_ui_frames", 0) > 0
        ]
        self.assertTrue(live_ui_states)
        self.assertTrue(all(s.get("reason") == "" for s in live_ui_states))
        chat_paused = [
            s for s, _ in published
            if s.get("running") and s.get("stage") == "paused" and s.get("risk_code") == "chat"
        ]
        self.assertTrue(chat_paused)

    def test_idle_paused_never_overridden_on_whitelisted_ui_and_excludes_idle_gap(self):
        # Active waypoint: 100.0, 101.0 (+1.0s)
        # Idle >= 60s on waypoint: 161.0 (triggers idle pause), 170.0 (stays idle paused)
        # Wake via hardware input tick at 200.0, active move at 201.0 (+1.0s)
        steps = [
            dict(frame=_solid_frame(155), cursorX=300, cursorY=220, captureStart=100.0),
            dict(frame=_solid_frame(155), cursorX=360, cursorY=240, captureStart=101.0),
            dict(frame=_solid_frame(155), cursorX=360, cursorY=240, captureStart=161.0),
            dict(frame=_solid_frame(155), cursorX=360, cursorY=240, captureStart=170.0),
            dict(frame=_solid_frame(155), cursorX=360, cursorY=240, captureStart=200.0),
            dict(frame=_solid_frame(155), cursorX=420, cursorY=260, captureStart=201.0),
        ]
        clock = FakeClock(100.0)

        def fake_last_input_tick():
            # Step indices 0..3 -> 1000 (unchanged during idle); step 4+ -> 2000 (wheel wake!)
            return 2000 if clock.now >= 200.0 else 1000

        def screen(_bot, _frame):
            raise demo._End("unsafe_screen", "패널 waypoint", "panel_waypoint")

        with patch.object(demo, "_last_input_tick", side_effect=fake_last_input_tick):
            rec, stub, published, _ = self._run_script(
                steps,
                clock=clock,
                human_screen_fn=screen,
                headers_fn=lambda _f: Mock(visible_panels={"waypoint"}),
            )
        state = rec.status()
        self.assertEqual(state["activity_frames"], 4)
        self.assertEqual(state["activity_ui_frames"], 4)
        self.assertAlmostEqual(state["recorded_seconds"], 0.0, places=4)
        # 1.0s (100->101) + 1.0s (200->201) = 2.0s; idle gap (101->200) excluded!
        self.assertAlmostEqual(state["active_seconds"], 2.0, places=2)

        idle_idx = next(
            i for i, (s, _) in enumerate(published)
            if s.get("running") and s.get("stage") == "paused" and s.get("reason") == "idle"
        )
        # While idle paused (before step at 200.0 saves frame #3), no recording override occurs.
        self.assertEqual(published[idle_idx][0]["activity_ui_frames"], 2)
        self.assertEqual(published[idle_idx][1]["reason"], "idle")
        resumed = [
            s for s, _ in published[idle_idx + 1:]
            if s.get("running") and s.get("stage") == "recording" and s.get("activity_ui_frames") == 4
        ]
        self.assertTrue(resumed)
        self.assertEqual(resumed[-1]["reason"], "")

    def test_target_changed_rearm_preserves_activity_metrics_in_same_session(self):
        clock = FakeClock(100.0)
        first = ScriptedSource(
            [
                dict(frame=_solid_frame(140), captureStart=100.0),
                dict(frame=_solid_frame(155), cursorX=320, cursorY=220, captureStart=101.0),
            ],
            clock,
        )
        second = ScriptedSource(
            [
                dict(frame=_solid_frame(150), captureStart=110.0),
                dict(frame=_solid_frame(160), captureStart=111.0),
            ],
            clock,
        )
        rec = demo.DemoRecorder(self.root)
        rec._remember((None,))
        wait_calls = {"n": 0}

        def fake_wait(timeout=None):
            wait_calls["n"] += 1
            if wait_calls["n"] > 500:
                rec._stop.set()
            if timeout and timeout > 0:
                clock.now += float(timeout)
            return rec._stop.is_set()

        rec._stop.wait = fake_wait

        def verify(target):
            if target == (7, 1, 2) and rec._state["activity_ui_frames"] == 1:
                raise demo._End("target_changed")
            if rec._state["frames"] >= 3:
                raise demo._End("stopped")

        def screen(_bot, frame):
            if abs(float(frame.mean()) - 155.0) < 1.0:
                raise demo._End("unsafe_screen", "패널 waypoint", "panel_waypoint")
            return []

        def headers(frame):
            if abs(float(frame.mean()) - 155.0) < 1.0:
                return Mock(visible_panels={"waypoint"})
            return Mock(visible_panels=set())

        with patch.object(demo.time, "monotonic", side_effect=clock.monotonic), \
                patch.object(demo, "_verify", side_effect=verify), \
                patch.object(demo, "_target", side_effect=lambda target: target), \
                patch.object(demo, "_foreground_game", return_value=(7, 3, 4)), \
                patch.object(demo, "_load_bindings", return_value={2: "mouse_right"}), \
                patch.object(demo, "GameFrames", side_effect=[first, second]), \
                patch.object(demo, "_client", return_value=(0, 0, 960, 576)), \
                patch.object(demo, "_human_screen", side_effect=screen), \
                patch.object(demo, "_guard", return_value=False), \
                patch.object(demo, "_down", return_value=False), \
                patch.object(demo, "_last_input_tick", return_value=1000), \
                patch.object(demo, "EconomyEvidenceCollector", return_value=Mock()), \
                patch.object(demo, "ActivityRecorder", side_effect=lambda root: PersistingStub(root)), \
                patch("ui_header_detector.detect_ui_headers", side_effect=headers), \
                patch("play_runtime.poe2_quest_goal_matcher.find_poe2_log_path", return_value=None):
            rec._run(None, [self.root / "stop"], (None,), {2: "mouse_right"}, (7, 1, 2))

        state = rec.status()
        disk = json.loads((self.root / "recorder_status.json").read_text(encoding="utf-8"))
        self.assertEqual(state["frames"], 3)
        self.assertEqual(state["activity_frames"], 4)
        self.assertEqual(state["activity_ui_frames"], 1)
        # First segment: 100.0 -> 101.0 (+1.0s); restart gap (101->110) excluded; second segment: 110.0 -> 111.0 (+1.0s)
        self.assertAlmostEqual(state["active_seconds"], 2.0, places=2)
        self.assertAlmostEqual(state["recorded_seconds"], 1.0, places=2)
        self.assertEqual(disk["activity_frames"], 4)
        self.assertEqual(disk["activity_ui_frames"], 1)
        self.assertAlmostEqual(disk["active_seconds"], 2.0, places=2)


if __name__ == "__main__":
    unittest.main()
