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

    def test_clean_pyinstaller_env_strips_mixed_case_keys(self) -> None:
        base = {
            "path": r"C:\Windows\System32;C:\Users\X\AppData\Local\Temp\_MEI1278162",
            "_pyi_archive_file": r"C:\app\Poe2GuideOverlay.exe",
            "_MeIpAsS": r"C:\Users\X\AppData\Local\Temp\_MEI1278162",
            "qt_plugin_path": r"C:\Users\X\AppData\Local\Temp\_MEI1278162\PySide6\plugins",
            "SYSTEMROOT": r"C:\Windows",
        }
        cleaned = updater._clean_pyinstaller_env(
            base,
            temp_dir=Path(r"C:\Users\X\AppData\Local\Temp"),
            active_meipass=Path(r"C:\Users\X\AppData\Local\Temp\_MEI1278162"),
        )
        lower_keys = {k.lower() for k in cleaned}
        self.assertNotIn("_pyi_archive_file", lower_keys)
        self.assertNotIn("_meipass", lower_keys)
        self.assertNotIn("qt_plugin_path", lower_keys)
        self.assertEqual(cleaned.get("PYINSTALLER_RESET_ENVIRONMENT"), "1")

    def test_cleanup_stale_mei_dirs_skips_locked_binary_without_partial_delete_and_multi_digit_suffix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            locked_dir = root / "_MEI444442"
            locked_dir.mkdir()
            (locked_dir / "keep_me.txt").write_bytes(b"intact")
            (locked_dir / "python314.dll").write_bytes(b"dll")

            counter2_dir = root / "_MEI6666612"
            counter2_dir.mkdir()
            (counter2_dir / "a.dll").write_bytes(b"a")

            counter3_dir = root / "_MEI77777123"
            counter3_dir.mkdir()
            (counter3_dir / "b.dll").write_bytes(b"b")

            dead_dir = root / "_MEI333331"
            dead_dir.mkdir()
            (dead_dir / "c.dll").write_bytes(b"c")

            now = 1_000_000.0
            old_ts = now - 10_000.0
            for d in (locked_dir, counter2_dir, counter3_dir, dead_dir):
                os.utime(d, (old_ts, old_ts))

            removed = updater.cleanup_stale_mei_dirs(
                root,
                min_age_sec=7200.0,
                now=now,
                pid_alive_fn=lambda pid: pid in (66666, 77777),
                binary_locked_fn=lambda p: p.name == "_MEI444442",
            )
            self.assertEqual(removed, 1)
            self.assertFalse(dead_dir.exists())
            self.assertTrue(locked_dir.exists())
            self.assertTrue((locked_dir / "keep_me.txt").exists())
            self.assertTrue((locked_dir / "python314.dll").exists())
            self.assertTrue(counter2_dir.exists())
            self.assertTrue(counter3_dir.exists())

    def test_has_locked_binary_detects_real_windows_file_lock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            dll = d / "sample.dll"
            dll.write_bytes(b"MZ")
            self.assertFalse(updater._has_locked_binary(d))
            with open(dll, "rb+") as fh:
                self.assertTrue(updater._has_locked_binary(d))
            self.assertFalse(updater._has_locked_binary(d))

    def test_cleanup_stale_mei_dirs_skips_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sym_dir = root / "_MEI222221"
            sym_dir.mkdir()
            now = 1_000_000.0
            old_ts = now - 10_000.0
            os.utime(sym_dir, (old_ts, old_ts))
            orig_is_symlink = Path.is_symlink

            def fake_is_symlink(self_path: Path) -> bool:
                if self_path.name == "_MEI222221":
                    return True
                return orig_is_symlink(self_path)

            with mock.patch.object(Path, "is_symlink", fake_is_symlink):
                removed = updater.cleanup_stale_mei_dirs(
                    root,
                    min_age_sec=7200.0,
                    now=now,
                    pid_alive_fn=lambda pid: False,
                    binary_locked_fn=lambda p: False,
                )
            self.assertEqual(removed, 0)
            self.assertTrue(sym_dir.exists())

    def test_launch_installed_overlay_fallback_uses_clean_os_environ_and_restores_it(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            install_dir = Path(td)
            (install_dir / updater.OVERLAY_EXE_NAME).write_bytes(b"MZ")
            seen_env: dict[str, str] = {}

            def fake_shell_exec(*args, **kwargs):
                seen_env.update(os.environ)
                return 42

            fake_shell32 = mock.Mock()
            fake_shell32.ShellExecuteW.side_effect = fake_shell_exec
            fake_windll = mock.Mock()
            fake_windll.shell32 = fake_shell32

            with mock.patch.dict(os.environ, {"_MEIPASS": r"C:\Temp\_MEI123451", "_PYI_ARCHIVE_FILE": "x"}, clear=False), \
                 mock.patch.object(updater, "_is_admin", return_value=True), \
                 mock.patch.object(updater.subprocess, "Popen", side_effect=OSError("boom")), \
                 mock.patch("ctypes.windll", fake_windll, create=True), \
                 self.assertLogs(updater.__name__, level="WARNING") as logs:
                ok = updater.launch_installed_overlay(install_dir)
                self.assertTrue(ok)
                self.assertNotIn("_MEIPASS", seen_env)
                self.assertNotIn("_PYI_ARCHIVE_FILE", seen_env)
                self.assertEqual(seen_env.get("PYINSTALLER_RESET_ENVIRONMENT"), "1")
                self.assertEqual(os.environ.get("_MEIPASS"), r"C:\Temp\_MEI123451")
                self.assertTrue(any("boom" in msg for msg in logs.output))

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

    def test_score_run_verify_insertion_drops_close_during_atlas_and_guards_activated_hideout_by_unfinished(self) -> None:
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
                run.book.unfinished = ""
                filtered_hub = run.verify_insertion(hideout_scene, "HideoutShrine:1", 12.0)
                self.assertEqual([t.name for t in filtered_hub.targets], ["ring"])

                run.book.unfinished = "MapCaldera:5"
                unblocked_hub = run.verify_insertion(hideout_scene, "HideoutShrine:1", 13.0)
                self.assertEqual([t.name for t in unblocked_hub.targets], ["device", "stash", "ring"])
            finally:
                run.close()

    def test_vision_session_combat_exam_helpers_enforce_zero_enemy_and_real_healthbar(self) -> None:
        from types import SimpleNamespace
        from play_runtime.vision_session import _build_combat_exam_ack_metrics, _build_combat_exam_observation

        decision_with_pt = SimpleNamespace(action=SimpleNamespace(point=(320, 240)))
        idle_scene = Scene("field", (), life=1.0, bars=())
        idle_run = SimpleNamespace(enemy=0.0)
        count, bar_count, target_xy = _build_combat_exam_observation(idle_scene, idle_run, decision_with_pt)
        self.assertEqual(count, 0)
        self.assertEqual(bar_count, 0)
        self.assertIsNone(target_xy)

        engaged_no_bar_run = SimpleNamespace(enemy=0.45)
        count2, bar_count2, target_xy2 = _build_combat_exam_observation(idle_scene, engaged_no_bar_run, decision_with_pt)
        self.assertEqual(count2, 1)
        self.assertEqual(bar_count2, 0)
        self.assertEqual(target_xy2, (round(320 / 960.0, 4), round(240 / 576.0, 4)))

        bars_scene = Scene("field", (), life=0.9, bars=((470, 280, 40), (120, 120, 30)))
        count3, bar_count3, target_xy3 = _build_combat_exam_observation(bars_scene, engaged_no_bar_run, decision_with_pt)
        self.assertEqual(count3, 2)
        self.assertEqual(bar_count3, 2)
        self.assertEqual(target_xy3, (round(470 / 960.0, 4), round(280 / 576.0, 4)))

        ack_bars0, had_hb0, enemy_cnt0 = _build_combat_exam_ack_metrics(idle_scene)
        self.assertEqual(ack_bars0, 0)
        self.assertFalse(had_hb0)
        self.assertEqual(enemy_cnt0, 1)

        ack_bars2, had_hb2, enemy_cnt2 = _build_combat_exam_ack_metrics(bars_scene)
        self.assertEqual(ack_bars2, 2)
        self.assertTrue(had_hb2)
        self.assertEqual(enemy_cnt2, 2)

    def test_inventory_only_stash_scene_forces_close_without_wait_and_no_delay_penalty(self) -> None:
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as td:
            enc = SimpleNamespace(encode=lambda frame: [0.02] * 96)
            run = ScoreRun(Path(td), enc, "v411_inv_only")
            frame = np.full((576, 960, 3), 25, np.uint8)
            try:
                inv_scene = Scene("stash", (Target("close", (943, 35)),), signals=("inventory_only",))
                d = run.offer(
                    frame,
                    scene=inv_scene,
                    captured=10.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=("move_right",),
                )
                self.assertIsNotNone(d)
                self.assertEqual(d.action.kind, "click")
                self.assertEqual(d.action.label, "close")
                run.ack(d, True, 10.1)
                d2 = run.offer(
                    frame,
                    scene=Scene("hideout", (Target("device", (460, 220)),)),
                    captured=11.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=("move_right",),
                )
                self.assertIsNotNone(d2)
                self.assertNotIn("delay", run.last_rewards)
            finally:
                run.close()

    def test_score_run_e2e_requires_two_complete_signals_before_portal_and_records_voluntary_return(self) -> None:
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as td:
            enc = SimpleNamespace(encode=lambda frame: [0.02] * 96)
            run = ScoreRun(Path(td), enc, "v411_e2e_clear")
            run.book.private_hub = "HideoutShrine:1"
            frame = np.full((576, 960, 3), 25, np.uint8)
            try:
                d0 = run.offer(
                    frame,
                    scene=Scene("field", (Target("button", (752, 523)), Target("ring", (512, 226))), life=1.0),
                    captured=10.0,
                    zone="MapCaldera:2",
                    kind="combat",
                    atlas=True,
                    deaths=0,
                    bound=("move_right",),
                )
                self.assertNotIn("button", d0.targets)
                self.assertNotIn("ring", d0.targets)

                d1 = run.offer(
                    frame,
                    scene=Scene(
                        "field",
                        (Target("button", (752, 523)), Target("ring", (512, 226))),
                        life=1.0,
                        signals=("complete",),
                    ),
                    captured=11.0,
                    zone="MapCaldera:2",
                    kind="combat",
                    atlas=True,
                    deaths=0,
                    bound=("move_right",),
                )
                self.assertNotIn("MapCaldera:2", run.book.cleared)
                self.assertNotIn("button", d1.targets)
                self.assertNotIn("ring", d1.targets)

                d2 = run.offer(
                    frame,
                    scene=Scene(
                        "field",
                        (Target("button", (752, 523)), Target("ring", (512, 226))),
                        life=1.0,
                        signals=("complete",),
                    ),
                    captured=12.0,
                    zone="MapCaldera:2",
                    kind="combat",
                    atlas=True,
                    deaths=0,
                    bound=("move_right",),
                )
                self.assertIn("MapCaldera:2", run.book.cleared)
                self.assertIn("button", d2.targets)
                self.assertIn("ring", d2.targets)

                ring_choice = SimpleNamespace(kind="click", label="ring", point=(512, 226), keys=(), duration=0.4)
                d2_ring = SimpleNamespace(
                    captured=12.0,
                    state=d2.state,
                    action=ring_choice,
                    vector=d2.vector,
                    probability=d2.probability,
                    offered=d2.offered,
                    screen="field",
                    zone="MapCaldera:2",
                    targets=("ring",),
                    signals=d2.signals,
                    mana=d2.mana,
                    life=d2.life,
                    bars=(),
                    xp=None,
                    remaining=None,
                    combat_value=None,
                    context_weight=0.0,
                    goal_id=None,
                )
                run.proposal = d2_ring
                run.ack(d2_ring, True, 12.2)

                d3 = run.offer(
                    frame,
                    scene=Scene("hideout", (Target("device", (460, 220)),)),
                    captured=14.0,
                    zone="HideoutShrine:1",
                    kind="hideout",
                    atlas=False,
                    deaths=0,
                    bound=("move_right",),
                )
                self.assertIsNotNone(d3)
                self.assertIn("MapCaldera:2", run.book.returned)
            finally:
                run.close()

    def test_survey_hysteresis_recovers_existing_goal_and_holds_against_transient_opposite_jump(self) -> None:
        from play_runtime.vision_survey import Survey

        with tempfile.TemporaryDirectory() as td:
            survey = Survey(Path(td))
            mask = np.zeros((338, 640), np.uint8)
            survey.zone = "MapCaldera:3"
            anchor_a = (mask.copy(), (200, 120))
            anchor_b = (mask.copy(), (160, 100))
            survey.pair = (anchor_a, anchor_b)
            survey.pending = anchor_b
            survey.goals = [[0.0, 0.0]]
            survey.pair_id = 0

            with mock.patch.object(survey, "_locate", return_value=(162, 102)), \
                 mock.patch("play_runtime.vision_survey.registration", return_value=None):
                recovered = survey.observe(
                    "MapCaldera:3",
                    mask,
                    (-320, -200),
                    candidates=((-320, -200), (170, 108)),
                )
                self.assertEqual(recovered, (170, 108))
                self.assertEqual(survey.goal, 0)
                self.assertIs(survey.pending, anchor_b)

                for _ in range(3):
                    held = survey.observe(
                        "MapCaldera:3",
                        mask,
                        (-320, -200),
                        candidates=((-320, -200),),
                    )
                    self.assertEqual(held, (162, 102))
                    self.assertEqual(survey.goal, 0)
                    self.assertIs(survey.pending, anchor_b)

                switched = survey.observe(
                    "MapCaldera:3",
                    mask,
                    (-320, -200),
                    candidates=((-320, -200),),
                )
                self.assertEqual(switched, (-320, -200))
                self.assertEqual(survey.pending[1], (-320, -200))

                after_switch = survey.observe(
                    "MapCaldera:3",
                    mask,
                    (-312, -195),
                    candidates=((-312, -195), (162, 102)),
                )
                self.assertEqual(after_switch, (-312, -195))
                self.assertEqual(survey.pending[1], (-320, -200))

    def test_survey_normal_tracking_skips_locate_and_matched_pending_small_shift_does_not_switch(self) -> None:
        from play_runtime.vision_survey import Survey

        with tempfile.TemporaryDirectory() as td:
            survey = Survey(Path(td))
            mask = np.zeros((338, 640), np.uint8)
            survey.zone = "MapCaldera:5"
            anchor_a = (mask.copy(), (200, 120))
            anchor_b = (mask.copy(), (160, 100))
            survey.pair = (anchor_a, anchor_b)
            survey.pending = anchor_b
            survey.goals = [[0.0, 0.0]]
            survey.pair_id = 0

            with mock.patch.object(survey, "_locate", side_effect=AssertionError("should not call _locate")) as loc_mock, \
                 mock.patch("play_runtime.vision_survey.registration", return_value=(15, 0)):
                tracked = survey.observe(
                    "MapCaldera:5",
                    mask,
                    (168, 104),
                    candidates=((168, 104), (-320, -200)),
                )
                self.assertEqual(tracked, (168, 104))
                self.assertEqual(survey.goal, 0)
                loc_mock.assert_not_called()

                matched = survey.observe(
                    "MapCaldera:5",
                    mask,
                    (185, 100),
                    candidates=((185, 100), (-320, -200)),
                )
                self.assertEqual(matched, (185, 100))
                self.assertEqual(survey.goal, 0)
                self.assertIsNone(survey._switch_cand)
                loc_mock.assert_not_called()

    def test_survey_hysteresis_switches_immediately_when_existing_goal_cannot_be_located(self) -> None:
        from play_runtime.vision_survey import Survey

        with tempfile.TemporaryDirectory() as td:
            survey = Survey(Path(td))
            mask = np.zeros((338, 640), np.uint8)
            survey.zone = "MapCaldera:4"
            anchor_a = (mask.copy(), (200, 120))
            anchor_b = (mask.copy(), (160, 100))
            survey.pair = (anchor_a, anchor_b)
            survey.pending = anchor_b
            survey.goals = [[0.0, 0.0]]
            survey.pair_id = 0

            with mock.patch.object(survey, "_locate", return_value=None), \
                 mock.patch("play_runtime.vision_survey.registration", return_value=None):
                switched = survey.observe(
                    "MapCaldera:4",
                    mask,
                    (-320, -200),
                    candidates=((-320, -200),),
                )
                self.assertEqual(switched, (-320, -200))
                self.assertEqual(survey.pending[1], (-320, -200))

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
