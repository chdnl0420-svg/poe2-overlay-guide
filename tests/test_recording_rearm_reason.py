import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from play_runtime import demo_recording as demo


def _solid_frame(val=140):
    return np.full((576, 960, 3), val, dtype=np.uint8)


class _BoundedSource:
    def __init__(self, steps, stop_event, max_reads=None):
        self.steps = list(steps)
        self.stop_event = stop_event
        self.max_reads = max_reads if max_reads is not None else len(self.steps) + 4
        self.idx = 0
        self.reads = 0
        self.closed = False
        self.focus = True

    def start(self):
        pass

    def close(self):
        self.closed = True

    def read(self, **kwargs):
        self.reads += 1
        if self.reads > self.max_reads or self.idx >= len(self.steps):
            self.focus = False
            self.stop_event.set()
            return dict(ok=False, error="NO_FRESH_FRAME"), None
        step = self.steps[self.idx]
        self.idx += 1
        if "focus" in step:
            self.focus = bool(step["focus"])
        shot = dict(
            ok=step.get("ok", True),
            gameHwnd=step.get("gameHwnd", 7),
            cropFallback=step.get("cropFallback", False),
            cropX=0,
            cropY=0,
            cropWidth=960,
            cropHeight=576,
            cursorX=step.get("cursorX", 720),
            cursorY=step.get("cursorY", 300),
            captureStart=step.get("captureStart", float(self.idx) * 0.1),
            capturedAt=step.get("capturedAt", 1700000000.0 + float(self.idx) * 0.1),
        )
        if "error" in step:
            shot["error"] = step["error"]
        return shot, step.get("frame")


class RecordingRearmReasonTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "training"
        self.flag = Path(tmp.name) / "stop.flag"
        self.flag.write_text("ok", encoding="utf-8")
        self.baseline = demo._flags([self.flag])

    def _run_script(self, steps, *, screen_fn, down_fn=None, keys=None):
        rec = demo.DemoRecorder(self.root)
        source = _BoundedSource(steps, rec._stop)
        published = []
        orig_publish = rec._publish

        def observe_publish(stage, reason="", error="", running=False, risk_code=""):
            orig_publish(stage, reason, error, running, risk_code)
            snap = dict(rec._state)
            published.append(
                dict(
                    stage=snap.get("stage", ""),
                    reason=snap.get("reason", ""),
                    running=bool(snap.get("running", False)),
                    message=snap.get("message", ""),
                    frames=snap.get("frames", 0),
                    ui_frames=snap.get("ui_frames", 0),
                )
            )
            if source.idx >= len(steps) and stage == "paused" and running:
                rec._stop.set()

        if keys is None:
            keys = {1: "mouse_left", 2: "mouse_right", 87: "move_up"}
        if down_fn is None:
            down_fn = lambda _code, _step_idx: False

        bot = Mock()
        bot.detect_any_ui_panel_open_bgr.return_value = False
        bot.is_active_ingame_hud_bgr.return_value = True
        bot.estimate_hp_mp_ratio_bgr.return_value = (0.9, 0.7)
        bot.detect_ground_loot_label_candidates_bgr.return_value = []

        rec._stop.wait = lambda timeout=None: rec._stop.is_set()

        def target_fn(target):
            return target if source.focus else None

        def cur_idx():
            return max(source.idx - 1, 0)

        patches = [
            patch.object(rec, "_publish", side_effect=observe_publish),
            patch.object(demo, "_verify"),
            patch.object(demo, "GameFrames", return_value=source),
            patch.object(demo, "_target", side_effect=target_fn),
            patch.object(demo, "_client", return_value=(0, 0, 960, 576)),
            patch.object(demo, "_human_screen", side_effect=lambda b, f: screen_fn(b, f, cur_idx())),
            patch.object(demo, "_down", side_effect=lambda code: down_fn(code, cur_idx())),
            patch.object(demo, "_guard", return_value=False),
            patch.object(demo, "_last_input_tick", return_value=1000),
            patch.object(demo, "EconomyEvidenceCollector", return_value=Mock()),
            patch.object(demo, "ActivityRecorder", None),
            patch("play_runtime.poe2_quest_goal_matcher.find_poe2_log_path", return_value=None),
        ]
        try:
            for p in patches:
                p.__enter__()
            rec._run(bot, [self.flag], self.baseline, keys, (7, 1, 2))
        finally:
            for p in reversed(patches):
                p.__exit__(None, None, None)

        return rec, published, source

    def test_publish_rearming_paused_status_and_korean_message(self):
        rec = demo.DemoRecorder(self.root)
        rec._publish("paused", "rearming", running=True)
        state = rec.status()
        self.assertEqual(state["stage"], "paused")
        self.assertEqual(state["reason"], "rearming")
        self.assertTrue(state["running"])
        self.assertIn("게임 화면 전환 확인 중", state["message"])
        disk = json.loads((self.root / "recorder_status.json").read_text(encoding="utf-8"))
        self.assertEqual(disk["stage"], "paused")
        self.assertEqual(disk["reason"], "rearming")
        self.assertIn("게임 화면 전환 확인 중", disk["message"])

    def test_panel_close_uses_rearming_not_idle_for_three_safe_frames(self):
        steps = [
            dict(frame=_solid_frame(130), captureStart=1.0),
            dict(frame=_solid_frame(140), captureStart=1.1),
            dict(frame=_solid_frame(142), captureStart=1.2),
            dict(frame=_solid_frame(144), captureStart=1.3),
        ]

        def screen(_bot, _frame, idx):
            return ["inventory"] if idx == 0 else []

        rec, published, source = self._run_script(steps, screen_fn=screen)
        self.assertTrue(source.closed)
        paused_running = [p for p in published if p["stage"] == "paused" and p["running"]]
        self.assertTrue(paused_running)
        self.assertEqual([p["reason"] for p in paused_running], ["rearming"])
        self.assertNotIn("idle", [p["reason"] for p in paused_running])
        self.assertIn("게임 화면 전환 확인 중", paused_running[0]["message"])
        self.assertEqual(paused_running[0]["frames"], 0)

        state = rec.status()
        self.assertEqual(state["frames"], 1)
        self.assertEqual(state["ui_frames"], 1)
        self.assertEqual(state["reason"], "stopped")
        folder = self.root / "sessions" / state["session"]
        rows = [json.loads(line) for line in (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 1)

    def test_unsafe_screen_recovery_uses_rearming_not_idle_then_resumes(self):
        steps = [
            dict(frame=_solid_frame(120), captureStart=2.0),
            dict(frame=_solid_frame(140), captureStart=2.1),
            dict(frame=_solid_frame(142), captureStart=2.2),
            dict(frame=_solid_frame(144), captureStart=2.3),
        ]

        def screen(_bot, _frame, idx):
            if idx == 0:
                raise demo._End("unsafe_screen", "채팅 입력창", "chat")
            return []

        rec, published, _ = self._run_script(steps, screen_fn=screen)
        paused_running = [p for p in published if p["stage"] == "paused" and p["running"]]
        self.assertEqual([p["reason"] for p in paused_running], ["unsafe_screen", "rearming"])
        self.assertNotIn("idle", [p["reason"] for p in paused_running])
        self.assertIn("게임 화면 전환 확인 중", paused_running[1]["message"])
        self.assertEqual(rec.status()["frames"], 1)

    def test_held_left_click_resets_rearm_and_blocks_stale_menu_click_into_training(self):
        steps = [
            dict(frame=_solid_frame(130), captureStart=3.0),
            dict(frame=_solid_frame(140), captureStart=3.1),
            dict(frame=_solid_frame(141), captureStart=3.2),
            dict(frame=_solid_frame(142), captureStart=3.3),
            dict(frame=_solid_frame(143), captureStart=3.4),
            dict(frame=_solid_frame(144), captureStart=3.5),
            dict(frame=_solid_frame(145), captureStart=3.6),
            dict(frame=_solid_frame(146), captureStart=3.7),
        ]

        def screen(_bot, _frame, idx):
            return ["inventory"] if idx == 0 else []

        def down(code, idx):
            if code == 1:
                return idx in (0, 1, 3)
            if code == 2:
                return idx == 7
            return False

        rec, published, _ = self._run_script(steps, screen_fn=screen, down_fn=down)
        paused_running = [p for p in published if p["stage"] == "paused" and p["running"]]
        self.assertEqual([p["reason"] for p in paused_running], ["rearming"])
        self.assertIn("게임 화면 전환 확인 중", paused_running[0]["message"])

        state = rec.status()
        self.assertEqual(state["ui_frames"], 1)
        self.assertEqual(state["frames"], 2)
        folder = self.root / "sessions" / state["session"]
        rows = [json.loads(line) for line in (folder / "manifest.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertEqual([r["actions"] for r in rows], [[], ["mouse_right"]])
        for row in rows:
            self.assertNotIn("mouse_left", row["actions"])
        events = [json.loads(line) for line in (folder / "events.jsonl").read_text(encoding="utf-8").splitlines()]
        for event in events:
            self.assertNotEqual(event["action"], "mouse_left")

    def test_held_left_click_without_release_never_writes_training_session(self):
        steps = [
            dict(frame=_solid_frame(130), captureStart=4.0),
            dict(frame=_solid_frame(140), captureStart=4.1),
            dict(frame=_solid_frame(141), captureStart=4.2),
            dict(frame=_solid_frame(142), captureStart=4.3),
            dict(frame=_solid_frame(143), captureStart=4.4),
        ]

        def screen(_bot, _frame, idx):
            return ["inventory"] if idx == 0 else []

        def down(code, _idx):
            return code == 1

        rec, published, _ = self._run_script(steps, screen_fn=screen, down_fn=down)
        paused_running = [p for p in published if p["stage"] == "paused" and p["running"]]
        self.assertEqual([p["reason"] for p in paused_running], ["rearming"])
        self.assertEqual(rec.status()["frames"], 0)
        self.assertFalse((self.root / "sessions").exists())

    def test_non_left_held_inputs_complete_rearm_in_three_safe_frames(self):
        steps = [
            dict(frame=_solid_frame(130), captureStart=5.0),
            dict(frame=_solid_frame(140), captureStart=5.1),
            dict(frame=_solid_frame(142), captureStart=5.2),
            dict(frame=_solid_frame(144), captureStart=5.3),
        ]

        def screen(_bot, _frame, idx):
            return ["inventory"] if idx == 0 else []

        def down(code, idx):
            return code in (2, 87) and idx >= 1

        rec, published, _ = self._run_script(steps, screen_fn=screen, down_fn=down)
        paused_running = [p for p in published if p["stage"] == "paused" and p["running"]]
        self.assertEqual([p["reason"] for p in paused_running], ["rearming"])
        self.assertIn("게임 화면 전환 확인 중", paused_running[0]["message"])
        self.assertEqual(rec.status()["frames"], 1)

    def test_rearming_message_is_distinct_from_idle_and_other_pause_hints(self):
        rec = demo.DemoRecorder(self.root)
        rec._publish("paused", "rearming", running=True)
        rearm_msg = rec.status()["message"]
        self.assertIn("게임 화면 전환 확인 중", rearm_msg)

        rec._publish("paused", "idle", running=True)
        idle_msg = rec.status()["message"]
        self.assertNotIn("게임 화면 전환 확인 중", idle_msg)
        self.assertNotEqual(rearm_msg, idle_msg)

        for reason, expected in (
            ("focus_lost", "원래 게임 창으로 돌아오세요."),
            ("menu_or_edit", "메뉴와 채팅을 닫으세요."),
            ("frame_timeout", "화면 수신 지연. 게임 창을 복원하세요."),
            ("unsafe_screen", "채팅과 메뉴를 닫고 로딩 완료를 기다리세요."),
        ):
            with self.subTest(reason=reason):
                rec._publish("paused", reason, running=True)
                self.assertIn(expected, rec.status()["message"])

    def test_true_60s_idle_still_triggers_if_elapsed_during_panel_rearming(self):
        base = _solid_frame(140)
        steps = [
            dict(frame=base.copy(), cursorX=720, cursorY=300, captureStart=10.0),
            dict(frame=base.copy(), cursorX=720, cursorY=300, captureStart=69.9),
            dict(frame=base.copy(), cursorX=720, cursorY=300, captureStart=70.0),
        ]

        def screen(_bot, _frame, idx):
            return ["inventory"] if idx == 0 else []

        rec, published, _ = self._run_script(steps, screen_fn=screen)
        paused_running = [p for p in published if p["stage"] == "paused" and p["running"]]
        self.assertEqual([p["reason"] for p in paused_running], ["rearming", "idle"])
        self.assertIn("게임 화면 전환 확인 중", paused_running[0]["message"])
        self.assertIn("60초", paused_running[1]["message"])
        self.assertEqual(rec.status()["frames"], 0)


if __name__ == "__main__":
    unittest.main()
