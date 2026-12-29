import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PySide6 import QtWidgets

import overlay_ui
from play_runtime import demo_recording as demo
from play_runtime import learning_page as lp
from play_runtime import vision_session


def _qt_app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_v11486_learning_page_purges_auto_markers_timers_and_imitation_ui(tmp_path):
    _qt_app()
    root = tmp_path / "training"
    root.mkdir(parents=True)
    for name in ("vision_auto.enabled", "vision_judge.enabled", "demo_teacher.enabled"):
        (root / name).write_text("1", encoding="utf-8")

    page = lp.LearningPage(lambda: False, root)
    try:
        for name in ("vision_auto.enabled", "vision_judge.enabled", "demo_teacher.enabled"):
            assert not (root / name).exists()
        assert not page._auto_timer.isActive()
        assert not page._retrain_timer.isActive()
        assert page._auto_tick() is None

        assert page.vision_train.parent() is page._hidden_controls
        assert page.vision_full_retrain.parent() is page._hidden_controls
        assert not page.vision_train.isVisible()
        assert not page.vision_full_retrain.isVisible()
        assert not page._exam_panel.isVisible()
        assert not page._full_retrain_box.isVisible()

        ls = page.learning_status()
        assert ls["auto_enabled"] is False and ls["running"] is False
        sl = page.stop_learning_mcp()
        assert sl["stopped"] is True
        vp = page.vision_practice_status()
        assert vp["practice_ready"] is True
        assert len(vp["model_sha256"]) == 64
        svp = page.stop_vision_practice_mcp()
        assert svp["active"] is False
    finally:
        page.shutdown()


def test_v11486_ai_play_works_without_candidate_pt_or_pytorch_and_without_confirm_popup(tmp_path, monkeypatch):
    _qt_app()
    root = tmp_path / "training"
    root.mkdir(parents=True)
    monkeypatch.setattr(lp, "importlib", SimpleNamespace(import_module=lambda *a, **kw: (_ for _ in ()).throw(ImportError("no torch"))))

    page = lp.LearningPage(lambda: False, root)
    try:
        assert page.vision_play.isEnabled()
        lock_text = page._vision_lock_label.text()
        assert "실행 환경 없음" not in lock_text
        assert "학습 필요" not in lock_text
        assert "검증 기준 미달 후보" not in lock_text

        launched = []
        monkeypatch.setattr(page, "_confirm_vision_play", lambda **kw: (_ for _ in ()).throw(AssertionError("unexpected confirm popup")))
        monkeypatch.setattr(page, "_start_vision_play_job", lambda *, practice, expected_snapshot: launched.append((practice, expected_snapshot)))

        page.vision_play.click()
        assert len(launched) == 1
        assert launched[0][0] is True
    finally:
        page.shutdown()


def test_v11486_vision_session_runs_score_run_without_candidate_or_predictor(tmp_path, monkeypatch):
    root = tmp_path / "training"
    root.mkdir(parents=True)
    fake_bridge = SimpleNamespace(
        available=lambda: True,
        model_ready=lambda *a: False,
        practice_ready=lambda *a: False,
        Predictor=lambda *a: (_ for _ in ()).throw(AssertionError("Predictor must not be called")),
    )
    monkeypatch.setattr(vision_session, "_bridge", lambda: fake_bridge)
    seen = {}

    def fake_play(stack, root_path, cancel, status, preview, bridge, files, baseline, **kwargs):
        seen["called"] = True
        seen["preview"] = preview
        seen["practice"] = kwargs.get("practice")
        seen["files"] = files

    monkeypatch.setattr(vision_session, "_play", fake_play)
    cancel = lp.Event()
    res = vision_session.run(root, cancel, lambda *a, **kw: None, preview=False, practice=True)
    assert seen == {"called": True, "preview": False, "practice": True, "files": ()}
    assert isinstance(res, str)


def test_v11486_demo_recorder_skips_evasion_demo(tmp_path):
    frame = np.full((576, 960, 3), 90, np.uint8)
    root = tmp_path / "training"
    flag = tmp_path / "stop.flag"
    flag.write_text("ok", encoding="utf-8")
    baseline = demo._flags([flag])
    rec = demo.DemoRecorder(root)
    step_n = [0]

    class OneFrame:
        def start(self):
            pass

        def close(self):
            pass

        def read(self, **kwargs):
            step_n[0] += 1
            if step_n[0] == 1:
                return dict(ok=True, gameHwnd=7, cropFallback=False, cropX=0, cropY=0, cropWidth=960, cropHeight=576, cursorX=100, cursorY=100, captureStart=1.0, capturedAt=1700000001.0), frame.copy()
            return dict(ok=False, error="NO_FRESH_FRAME"), None

    def pub(stage, reason="", *args, **kwargs):
        if stage == "paused" and reason == "frame_timeout":
            rec._stop.set()

    bot = Mock()
    bot.detect_ground_loot_label_candidates_bgr.return_value = []
    header = SimpleNamespace(visible_panels=set())
    with patch.object(demo, "_verify"), \
            patch.object(demo, "GameFrames", return_value=OneFrame()), \
            patch.object(demo, "_target", side_effect=lambda t: t), \
            patch.object(demo, "_client", return_value=(0, 0, 960, 576)), \
            patch.object(demo, "_down", return_value=False), \
            patch.object(rec, "_publish", side_effect=pub), \
            patch("ui_header_detector.detect_ui_headers", return_value=header), \
            patch("play_runtime.inventory.vendor_open", return_value=False), \
            patch("play_runtime.poe2_quest_goal_matcher.find_poe2_log_path", return_value=None):
        rec._run(bot, [flag], baseline, {1: "mouse_left"}, (7, 1, 2))

    sess = root / "sessions" / rec.status()["session"]
    row = json.loads((sess / "manifest.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["evasion"] is None


def test_v11486_overlay_ui_guards_popups_captures_and_minimizes_during_recording_or_play():
    class VisWidget:
        def __init__(self, visible=True):
            self._vis = visible
            self.closed = 0

        def isVisible(self):
            return self._vis

        def hide(self):
            self._vis = False

        def close_overlay(self):
            self._vis = False
            self.closed += 1

    calls = []
    dummy = SimpleNamespace(
        learning_page=SimpleNamespace(is_recording=lambda: True, is_playing=lambda: False),
        _ui_pause_minimap=True,
        _gem_cutting_hit_streak=3,
        _gem_cutting_miss_streak=0,
        _skill_links_hit_streak=2,
        _skill_links_miss_streak=0,
        _passive_hit_streak=2,
        _passive_miss_streak=0,
        _passive_auto_opened=True,
        _hover_anchor_xy=(10, 20),
        _hover_still_xy=(10, 20),
        gem_cutting_overlay=VisWidget(True),
        skill_links_overlay=VisWidget(True),
        ai_direction_overlay=VisWidget(True),
        map_sync_banner=VisWidget(True),
        hover_eval_popup=VisWidget(True),
        passive_canvas=VisWidget(True),
        tutorial_banner=VisWidget(True),
        _last_poe_rect=SimpleNamespace(hwnd=1, is_minimized=False),
        _is_poe2_active_foreground=lambda: calls.append("fg") or True,
        _is_town_goal_tracking_active=lambda: calls.append("quest") or True,
        _get_clipboard_sequence_number=lambda: calls.append("clip") or 1,
        isVisible=lambda: True,
        isMinimized=lambda: False,
        showMinimized=lambda: calls.append("minimized"),
        showNormal=lambda: calls.append("shownormal"),
        raise_=lambda: calls.append("raise"),
        activateWindow=lambda: calls.append("activate"),
    )
    dummy._is_ai_recording_or_playing = lambda: overlay_ui.Poe2OverlayWindow._is_ai_recording_or_playing(dummy)
    dummy._minimize_window_safely = lambda: overlay_ui.Poe2OverlayWindow._minimize_window_safely(dummy)

    overlay_ui.Poe2OverlayWindow._poll_hover_item_eval(dummy)
    overlay_ui.Poe2OverlayWindow._poll_gem_cutting_panel(dummy)
    overlay_ui.Poe2OverlayWindow._poll_passive_tree_screen(dummy)
    overlay_ui.Poe2OverlayWindow._poll_ai_direction(dummy)
    overlay_ui.Poe2OverlayWindow._poll_quest_tracker(dummy)
    overlay_ui.Poe2OverlayWindow._check_clipboard(dummy)
    overlay_ui.Poe2OverlayWindow._show_zone_tutorial_banner(dummy, "test", None)
    overlay_ui.Poe2OverlayWindow._show_level_tutorial_banner(dummy, 20)
    overlay_ui.Poe2OverlayWindow._focus_self_for_vision_practice(dummy)
    overlay_ui.Poe2OverlayWindow._focus_self_for_recording(dummy)

    assert not dummy.hover_eval_popup.isVisible()
    assert not dummy.gem_cutting_overlay.isVisible()
    assert not dummy.skill_links_overlay.isVisible()
    assert not dummy.ai_direction_overlay.isVisible()
    assert not dummy.map_sync_banner.isVisible()
    assert not dummy.passive_canvas.isVisible()
    assert not dummy.tutorial_banner.isVisible()
    assert "fg" not in calls and "quest" not in calls and "clip" not in calls
    assert calls.count("minimized") == 2
    assert "shownormal" not in calls and "raise" not in calls and "activate" not in calls

    dummy.toast_banner = VisWidget(True)
    dummy.price_check_window = VisWidget(True)
    dummy._price_req_seq = 1
    dummy._hide_all_ingame_overlays = lambda keep_manual_preview=False: dummy.toast_banner.hide()
    overlay_ui.Poe2OverlayWindow._on_price_quote_ready(dummy, 1, None)
    assert not dummy.toast_banner.isVisible()
    assert not dummy.price_check_window.isVisible()
    dummy.toast_banner = VisWidget(True)
    overlay_ui.Poe2OverlayWindow._focus_self_for_recording(dummy)
    assert not dummy.toast_banner.isVisible()


def test_v11486_real_score_run_without_torch_and_snapshot_guards(tmp_path, monkeypatch):
    import sys
    from play_runtime.vision_reward_net import VisionRewardNet
    from play_runtime.vision_score_run import ScoreRun, _fallback_encode_96
    from play_runtime.vision_score_scene import Scene, Target

    root = tmp_path / "training"
    (root / "score_rl").mkdir(parents=True)
    rng = np.random.default_rng(3)
    np.savez(
        root / "score_rl" / "reward_net_v1.npz",
        c1_w=rng.normal(0.0, 0.05, size=(16, 10, 3, 3)).astype(np.float32),
        c1_b=np.zeros(16, dtype=np.float32),
        c2_w=rng.normal(0.0, 0.05, size=(32, 16, 3, 3)).astype(np.float32),
        c2_b=np.zeros(32, dtype=np.float32),
        c3_w=rng.normal(0.0, 0.05, size=(64, 32, 3, 3)).astype(np.float32),
        c3_b=np.zeros(64, dtype=np.float32),
        fc1_w=rng.normal(0.0, 0.05, size=(192, 128)).astype(np.float32),
        fc1_b=np.zeros(128, dtype=np.float32),
        head_score_w=rng.normal(0.0, 0.05, size=(128, 1)).astype(np.float32),
        head_score_b=np.zeros(1, dtype=np.float32),
        head_unc_w=rng.normal(0.0, 0.05, size=(128, 1)).astype(np.float32),
        head_unc_b=np.zeros(1, dtype=np.float32),
    )

    _qt_app()
    page = lp.LearningPage(lambda: False, root)
    try:
        snap = page._vision_model_snapshot()
        assert snap[1] is not None
        assert snap == vision_session._score_file_snapshot(root)
        bad = vision_session.run(root, lp.Event(), lambda *a, **kw: None, preview=False, expected_files=(("bad",), None))
        assert "변경" in bad
    finally:
        page.shutdown()

    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "play_runtime.vision_bridge", None)
    frame = np.random.default_rng(9).integers(0, 255, (576, 960, 3), dtype=np.uint8)
    emb = _fallback_encode_96(frame)
    assert len(emb) == 96 and all(np.isfinite(emb))
    sr = ScoreRun(root, None, "no-torch-run")
    try:
        assert isinstance(sr.reward_net, VisionRewardNet)
        assert (sr.policy.state_dim, sr.policy.action_dim) == (193, 56)
        sc = Scene("hideout", (Target("device", (450, 220)),), inventory_closed=True)
        off = sr.offer(frame, scene=sc, captured=10.0, zone="HideoutShrine:1", kind="hideout", atlas=False, deaths=0, bound=())
        assert off is not None
    finally:
        sr.close()


def test_v11486_marker_unlink_error_does_not_crash(tmp_path, monkeypatch):
    _qt_app()
    root = tmp_path / "training"
    root.mkdir(parents=True)
    (root / "vision_auto.enabled").write_text("1", encoding="utf-8")
    monkeypatch.setattr(Path, "unlink", lambda self, *a, **kw: (_ for _ in ()).throw(PermissionError("locked")))
    page = lp.LearningPage(lambda: False, root)
    try:
        assert not page.vision_auto.isChecked()
        assert not page._auto_timer.isActive()
    finally:
        page.shutdown()
