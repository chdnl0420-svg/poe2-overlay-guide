from __future__ import annotations

import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest import mock

import numpy as np

import updater
from play_runtime.vision_score_run import ScoreRun
from play_runtime.vision_score_scene import Scene, Target


class TestV411UpdaterHideoutExam(unittest.TestCase):
    def test_clean_pyinstaller_env_strips_meipass_qt_and_mei_path(self) -> None:
        base = {
            "PATH": r"C:\Windows\System32;C:\Users\X\AppData\Local\Temp\_MEI1278162;C:\Users\X\AppData\Local\Temp\_MEI9999991\bin;C:\Python314",
            "_PYI_ARCHIVE_FILE": r"C:\app\Poe2GuideOverlay.exe",
            "_PYI_APPLICATION_HOME_DIR": r"C:\Users\X\AppData\Local\Temp\_MEI1278162",
            "_PYI_PARENT_PROCESS_LEVEL": "2",
            "_PYI_SPLASH_IPC": "1234",
            "_MEIPASS": r"C:\Users\X\AppData\Local\Temp\_MEI1278162",
            "_MEIPASS2": r"C:\Users\X\AppData\Local\Temp\_MEI1278162",
            "QT_PLUGIN_PATH": r"C:\Users\X\AppData\Local\Temp\_MEI1278162\PySide6\plugins",
            "QML2_IMPORT_PATH": r"C:\Users\X\AppData\Local\Temp\_MEI1278162\PySide6\qml",
            "SYSTEMROOT": r"C:\Windows",
        }
        cleaned = updater._clean_pyinstaller_env(
            base,
            temp_dir=Path(r"C:\Users\X\AppData\Local\Temp"),
            active_meipass=Path(r"C:\Users\X\AppData\Local\Temp\_MEI1278162"),
        )
        for key in (
            "_PYI_ARCHIVE_FILE",
            "_PYI_APPLICATION_HOME_DIR",
            "_PYI_PARENT_PROCESS_LEVEL",
            "_PYI_SPLASH_IPC",
            "_MEIPASS",
            "_MEIPASS2",
            "QT_PLUGIN_PATH",
            "QML2_IMPORT_PATH",
        ):
            self.assertNotIn(key, cleaned)
        self.assertEqual(cleaned.get("PYINSTALLER_RESET_ENVIRONMENT"), "1")
        self.assertEqual(cleaned.get("SYSTEMROOT"), r"C:\Windows")
        self.assertNotIn("_MEI1278162", cleaned.get("PATH", ""))
        self.assertNotIn("_MEI9999991", cleaned.get("PATH", ""))
        self.assertIn(r"C:\Windows\System32", cleaned.get("PATH", ""))

    def test_cleanup_stale_mei_dirs_removes_only_old_dead_dirs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            old_dead = root / "_MEI555552"
            old_alive = root / "_MEI777772"
            recent_dead = root / "_MEI888882"
            active_cur = root / "_MEI999992"
            unrelated = root / "keep_me"
            for d in (old_dead, old_alive, recent_dead, active_cur, unrelated):
                d.mkdir()
                (d / "dummy.dll").write_bytes(b"x")
            now = 1_000_000.0
            old_ts = now - 10_000.0
            recent_ts = now - 300.0
            os.utime(old_dead, (old_ts, old_ts))
            os.utime(old_alive, (old_ts, old_ts))
            os.utime(active_cur, (old_ts, old_ts))
            os.utime(recent_dead, (recent_ts, recent_ts))
            removed = updater.cleanup_stale_mei_dirs(
                root,
                min_age_sec=7200.0,
                active_meipass=active_cur,
                now=now,
                pid_alive_fn=lambda pid: pid in (77777, 777772),
            )
            self.assertEqual(removed, 1)
            self.assertFalse(old_dead.exists())
            self.assertTrue(old_alive.exists())
            self.assertTrue(recent_dead.exists())
            self.assertTrue(active_cur.exists())
            self.assertTrue(unrelated.exists())

    def test_launch_installed_overlay_uses_clean_popen_when_already_admin(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            install_dir = Path(td)
            (install_dir / updater.OVERLAY_EXE_NAME).write_bytes(b"MZ")
            with mock.patch.object(updater, "_is_admin", return_value=True), \
                 mock.patch.object(updater.subprocess, "Popen") as popen_mock:
                ok = updater.launch_installed_overlay(install_dir)
                self.assertTrue(ok)
                popen_mock.assert_called_once()
                kwargs = popen_mock.call_args.kwargs
                self.assertIn("env", kwargs)
                self.assertEqual(kwargs["env"].get("PYINSTALLER_RESET_ENVIRONMENT"), "1")

    def test_score_run_verify_insertion_drops_close_during_atlas_and_drops_device_after_activated_ring(self) -> None:
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as td:
            enc = SimpleNamespace(encode=lambda frame: np.zeros(8, np.float32))
            run = ScoreRun(Path(td), enc, "v411_test")
            try:
                run.book.private_hub = "HideoutShrine:1"
                run.selection = ("HideoutShrine:1", 10.0, 2)
                atlas_scene = Scene(
                    "atlas",
                    (Target("close", (600, 18)), Target("stone", (720, 320))),
                    signals=("atlas", "selected"),
                )
                filtered_atlas = run.verify_insertion(atlas_scene, "HideoutShrine:1", 11.0)
                names = [t.name for t in filtered_atlas.targets]
                self.assertIn("stone", names)
                self.assertNotIn("close", names)

                run.book.stages.add("activated")
                hideout_scene = Scene(
                    "hideout",
                    (
                        Target("device", (460, 220)),
                        Target("stash", (370, 175)),
                        Target("ring", (510, 260)),
                    ),
                )
                filtered_hub = run.verify_insertion(hideout_scene, "HideoutShrine:1", 12.0)
                hub_names = [t.name for t in filtered_hub.targets]
                self.assertEqual(hub_names, ["ring"])
            finally:
                run.close()

    def test_vision_session_passes_real_bar_count_target_xy_and_continuous_xp_to_perf_events(self) -> None:
        vs_path = Path(__file__).resolve().parent.parent / "play_runtime" / "vision_session.py"
        src = vs_path.read_text(encoding="utf-8")
        self.assertNotIn("xp_fill=score_run.xp if score_run.killed else None", src)
        self.assertNotIn("target_xy=None,", src.split("observe_combat_state(")[1].split(")")[0])

    def test_field_blocks_portal_when_unfinished_atlas_or_in_danger_and_allows_when_cleared_safe(self) -> None:
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as td:
            enc = SimpleNamespace(encode=lambda frame: [0.02] * 96)
            run = ScoreRun(Path(td), enc, "v411_portal_gate")
            frame = np.full((576, 960, 3), 25, np.uint8)
            try:
                unfinished_scene = Scene(
                    "field",
                    (Target("button", (752, 523)), Target("ring", (512, 226))),
                    life=1.0,
                )
                d1 = run.offer(
                    frame,
                    scene=unfinished_scene,
                    captured=10.0,
                    zone="MapCaldera:1",
                    kind="combat",
                    atlas=True,
                    deaths=0,
                    bound=("move_right",),
                )
                self.assertNotIn("button", d1.targets)
                self.assertNotIn("ring", d1.targets)

                run.book.cleared.add("MapCaldera:1")
                danger_scene = Scene(
                    "field",
                    (Target("button", (752, 523)), Target("ring", (512, 226))),
                    life=0.9,
                    bars=((420, 260, 40),),
                )
                d2 = run.offer(
                    frame,
                    scene=danger_scene,
                    captured=11.0,
                    zone="MapCaldera:1",
                    kind="combat",
                    atlas=True,
                    deaths=0,
                    bound=("move_right", "mouse_right"),
                )
                self.assertNotIn("button", d2.targets)
                self.assertNotIn("ring", d2.targets)

                safe_cleared_scene = Scene(
                    "field",
                    (Target("button", (752, 523)), Target("ring", (512, 226))),
                    life=1.0,
                )
                d3 = run.offer(
                    frame,
                    scene=safe_cleared_scene,
                    captured=15.0,
                    zone="MapCaldera:1",
                    kind="combat",
                    atlas=True,
                    deaths=0,
                    bound=("move_right",),
                )
                self.assertIn("button", d3.targets)
                self.assertIn("ring", d3.targets)

                d4 = run.offer(
                    frame,
                    scene=safe_cleared_scene,
                    captured=18.0,
                    zone="CampaignArea:1",
                    kind="combat",
                    atlas=False,
                    deaths=0,
                    bound=("move_right",),
                )
                self.assertIn("button", d4.targets)
                self.assertIn("ring", d4.targets)
            finally:
                run.close()

    def test_redundant_portal_penalized_even_on_low_life_and_first_attempt(self) -> None:
        from types import SimpleNamespace
        from play_runtime.vision_score_run import Offer

        with tempfile.TemporaryDirectory() as td:
            enc = SimpleNamespace(encode=lambda frame: [0.02] * 96)
            run = ScoreRun(Path(td), enc, "v411_redundant")
            frame = np.full((576, 960, 3), 25, np.uint8)
            try:
                run.portal_attempts = 1
                run.last_danger = 10.0
                run.ack_time = 10.0
                run.pending = SimpleNamespace(
                    captured=10.0,
                    zone="MapCaldera:9",
                    screen="field",
                    action=SimpleNamespace(kind="click", label="button", point=(752, 523), keys=(), duration=0.2),
                    probability=0.5,
                    state=np.zeros(run.policy.state_dim, np.float32),
                    vector=np.zeros(run.policy.action_dim, np.float32),
                    life=0.45,
                    mana=0.8,
                    bars=(),
                    signals=(),
                    targets=("button",),
                    offered=2,
                    portal_attempts=1,
                    xp=None,
                    remaining=None,
                    goal_id=None,
                    combat_value=None,
                    context_weight=0.0,
                )
                run.policy.save = lambda *a, **kw: None
                run.offer(
                    frame,
                    scene=Scene("field", (), life=0.45),
                    captured=10.8,
                    zone="MapCaldera:9",
                    kind="combat",
                    atlas=True,
                    deaths=0,
                    bound=("move_right",),
                )
                self.assertLess(run.totals["redundant_portal"], 0.0)
            finally:
                run.close()

    def test_short_combat_aftermath_preserves_existing_survey_goal_id(self) -> None:
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as td:
            enc = SimpleNamespace(encode=lambda frame: [0.02] * 96)
            run = ScoreRun(Path(td), enc, "v411_goal_keep")
            frame = np.full((576, 960, 3), 25, np.uint8)
            try:
                run.survey.zone = "MapCaldera:7"
                run.survey.goal = 42
                run.last_danger = 10.0
                run.offer(
                    frame,
                    scene=Scene("field", (), life=0.95),
                    captured=11.0,
                    zone="MapCaldera:7",
                    kind="combat",
                    atlas=True,
                    deaths=0,
                    bound=("move_right",),
                )
                self.assertEqual(run.landmark_key, "MapCaldera:7/frontier/42")
            finally:
                run.close()


if __name__ == "__main__":
    unittest.main()
