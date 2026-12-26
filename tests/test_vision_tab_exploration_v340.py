import cv2
import numpy as np

from play_runtime.vision_combat_rl import extract_visual_combat_signal
from play_runtime.vision_io_core import is_tab_overlay_map_open_bgr
from play_runtime.vision_move_rl import VisionMovePolicyRL, compute_move_reward


def test_is_tab_overlay_map_open_detects_translucent_blue_lines():
    # Dark scene without Tab map -> False
    no_tab = np.full((576, 960, 3), 30, dtype=np.uint8)
    assert is_tab_overlay_map_open_bgr(no_tab) is False

    # Scene with PoE2 Tab overlay translucent blue/cyan map lines -> True
    with_tab = no_tab.copy()
    for y in range(120, 400, 18):
        cv2.line(with_tab, (220, y), (720, y + 10), (195, 130, 50), 2)
    for x in range(240, 700, 32):
        cv2.line(with_tab, (x, 120), (x + 8, 390), (195, 130, 50), 2)
    assert is_tab_overlay_map_open_bgr(with_tab) is True


def test_tab_overlay_blue_lines_moving_do_not_trigger_combat_false_positive():
    base = np.full((576, 960, 3), 35, dtype=np.uint8)
    f1 = base.copy()
    f2 = base.copy()
    # Translucent blue Tab map lines shifting across frames as character walks
    cv2.line(f1, (260, 150), (360, 260), (210, 150, 60), 3)
    cv2.line(f2, (280, 150), (380, 260), (210, 150, 60), 3)
    sig = extract_visual_combat_signal(f1, f2, hp_ratio=1.0, mp_ratio=1.0, prev_hp_ratio=1.0, since_attack_sec=5.0)
    assert sig["engaged"] is False
    assert sig["strong_localized_motion"] is False


def test_vision_move_rl_rewards_novel_area_and_penalizes_revisit(tmp_path):
    assert compute_move_reward(5.0, novelty_dist=0.22) > compute_move_reward(5.0, novelty_dist=0.04)

    mh = "ed23b488db07d5c1c93eb2bb819ae4c7d29900b38ded8f832412cee8621ee4ef"
    rl = VisionMovePolicyRL(tmp_path, model_hash=mh, seed=5)
    rng = np.random.default_rng(340)
    world = np.full((900, 1800, 3), 32, dtype=np.uint8)
    for i in range(260):
        x = int(rng.integers(0, 1650))
        y = int(rng.integers(0, 760))
        rw = int(rng.integers(36, 130))
        rh = int(rng.integers(36, 130))
        c = tuple(int(v) for v in rng.integers(50, 230, size=3))
        if i % 2 == 0:
            cv2.rectangle(world, (x, y), (x + rw, y + rh), c, -1)
        else:
            cv2.circle(world, (x + rw // 2, y + rh // 2), max(16, min(rw, rh) // 2), c, -1)
    room_a = world[150:726, 100:1060].copy()
    room_mid = world[150:726, 152:1112].copy()
    room_b = world[150:726, 204:1164].copy()

    rl.decide(room_a, allowed_keys={"move_up", "move_down", "move_left", "move_right"})
    r_base = rl.observe_outcome(5.0, frame_bgr=room_a)
    assert r_base is not None and r_base == 0.0

    rl.decide(room_a, allowed_keys={"move_up", "move_down", "move_left", "move_right"})
    r_revisit = rl.observe_outcome(5.0, frame_bgr=room_a)
    assert r_revisit is not None and r_revisit < r_base

    rl.decide(room_a, allowed_keys={"move_up", "move_down", "move_left", "move_right"})
    r_step1 = rl.observe_outcome(5.0, frame_bgr=room_mid)
    assert r_step1 is not None and r_step1 <= 0.0
    rl.decide(room_mid, allowed_keys={"move_up", "move_down", "move_left", "move_right"})
    r_novel = rl.observe_outcome(5.0, frame_bgr=room_b)
    assert r_novel is not None and r_novel > r_base

    snap = rl.snapshot()
    assert snap["novelty_discoveries"] >= 1
    assert snap["revisit_penalties"] >= 1


def test_exploration_reward_and_penalty_stop_during_combat_or_map_complete(tmp_path):
    # During combat or after map completion, novelty bonus and revisit penalty must be 0
    base_r = compute_move_reward(5.0)
    assert compute_move_reward(5.0, novelty_dist=0.25, combat_engaged=True) == base_r
    assert compute_move_reward(5.0, novelty_dist=0.02, combat_engaged=True) == base_r
    assert compute_move_reward(5.0, novelty_dist=0.25, map_completed=True) == base_r
    assert compute_move_reward(5.0, novelty_dist=0.02, map_completed=True) == base_r

    mh = "ed23b488db07d5c1c93eb2bb819ae4c7d29900b38ded8f832412cee8621ee4ef"
    rl = VisionMovePolicyRL(tmp_path, model_hash=mh, seed=9)
    room_a = np.full((576, 960, 3), 40, dtype=np.uint8)
    room_b = np.full((576, 960, 3), 185, dtype=np.uint8)
    rl.decide(room_a, allowed_keys={"move_up", "move_down", "move_left", "move_right"})
    rl.observe_outcome(5.0, frame_bgr=room_a)
    rl.decide(room_a, allowed_keys={"move_up", "move_down", "move_left", "move_right"})
    r_cbt = rl.observe_outcome(5.0, frame_bgr=room_b, combat_engaged=True)
    assert r_cbt == base_r
    assert rl.snapshot()["novelty_discoveries"] == 0


def test_game_worker_test_skill_binding_allows_tab_key():
    from pathlib import Path
    import subprocess

    worker_ps1 = Path(__file__).resolve().parent.parent / "play_runtime" / "game_worker.ps1"
    src = worker_ps1.read_text(encoding="utf-8")
    # Extract Test-SkillBinding function and invoke directly in PowerShell
    start = src.index("function Test-SkillBinding(")
    end = src.index("\n}\n", start) + 3
    func_def = src[start:end]
    cmd = f"{func_def}\nWrite-Output ((Test-SkillBinding 'tab' $false).ToString() + ',' + (Test-SkillBinding 'Tab' $false).ToString() + ',' + (Test-SkillBinding 'tab' $true).ToString())"
    out = subprocess.check_output(["powershell", "-NoProfile", "-Command", cmd], text=True).strip()
    assert out == "True,True,False"


def test_tab_call_worker_uses_dict_params_signature():
    import inspect
    from pathlib import Path
    from play_runtime import vision_io_core as io_core

    sig = inspect.signature(io_core.call_worker)
    bound = sig.bind("press_key", {"keys": "tab", "holdMs": 45})
    assert bound.arguments["action"] == "press_key"
    assert bound.arguments["params"] == {"keys": "tab", "holdMs": 45}
    src = (Path(__file__).resolve().parent.parent / "play_runtime" / "vision_session.py").read_text(encoding="utf-8")
    assert 'bot.call_worker("press_key", {"keys": "tab", "holdMs": 45})' in src
    assert 'bot.call_worker("press_key", keys="tab"' not in src


def test_dead_end_escape_exempts_revisit_penalty(tmp_path):
    # Regular revisit penalty is softened to -0.12
    assert round(compute_move_reward(5.0, novelty_dist=0.02) - compute_move_reward(5.0), 4) == -0.12
    # Right after escaping a wall block, backtracking onto visited floor is exempt (0.0 penalty)
    assert compute_move_reward(5.0, novelty_dist=0.02, just_escaped_block=True) == compute_move_reward(5.0)

    mh = "ed23b488db07d5c1c93eb2bb819ae4c7d29900b38ded8f832412cee8621ee4ef"
    rl = VisionMovePolicyRL(tmp_path, model_hash=mh, seed=11)
    balcony = np.full((576, 960, 3), 55, dtype=np.uint8)
    # Visit balcony -> get blocked at wall -> escape back onto balcony without revisit penalty
    rl.decide(balcony, allowed_keys={"move_up", "move_down", "move_left", "move_right"})
    rl.observe_outcome(5.0, frame_bgr=balcony)
    rl.decide(balcony, allowed_keys={"move_up", "move_down", "move_left", "move_right"})
    rl.observe_outcome(0.2, frame_bgr=balcony)  # blocked
    rl.decide(balcony, allowed_keys={"move_up", "move_down", "move_left", "move_right"})
    r_esc = rl.observe_outcome(5.0, frame_bgr=balcony)
    assert r_esc == compute_move_reward(5.0)
    assert rl.snapshot()["revisit_penalties"] == 0


def test_tab_map_threshold_distinguishes_sparse_tab_lines_from_off_state(monkeypatch):
    # Calibrated elongated thin-line threshold (500px): ON frames 899~5531px vs OFF frames 0~248px
    from play_runtime import vision_io_core as io_core

    dummy = np.zeros((576, 960, 3), dtype=np.uint8)
    monkeypatch.setattr(io_core, "count_tab_overlay_wall_pixels_bgr", lambda _f: 899)
    assert io_core.is_tab_overlay_map_open_bgr(dummy) is True
    monkeypatch.setattr(io_core, "count_tab_overlay_wall_pixels_bgr", lambda _f: 248)
    assert io_core.is_tab_overlay_map_open_bgr(dummy) is False


def test_tab_map_rejects_blue_torch_and_ice_blobs():
    # Solid blue blobs (torch glow, ice shards, wings) must NOT trigger Tab map OPEN
    blob_scene = np.full((576, 960, 3), 25, dtype=np.uint8)
    cv2.circle(blob_scene, (480, 290), 32, (200, 140, 50), -1)
    cv2.circle(blob_scene, (350, 220), 22, (195, 130, 45), -1)
    assert is_tab_overlay_map_open_bgr(blob_scene) is False


def test_left_only_click_stall_hooks_vision_move_rl():
    from pathlib import Path
    src = (Path(__file__).resolve().parent.parent / "play_runtime" / "vision_session.py").read_text(encoding="utf-8")
    assert "left_only_click_streak >= 3" in src
    assert "vision_move_rl_left_click_stall_escape" in src


def test_tab_overlay_map_guard_requires_consecutive_closed_frames_and_restores_accidental_close():
    from play_runtime.vision_io_core import TabOverlayMapGuard

    guard = TabOverlayMapGuard(min_wall_pixels=500, required_closed_frames=5, cooldown_sec=45.0, restore_cooldown_sec=60.0)
    # 1~4 frames of faint map on bright deck must NOT toggle Tab
    for i in range(4):
        assert guard.evaluate(250, 100.0 + i * 0.2) is None
    # Back to visible -> resets streak
    assert guard.evaluate(1200, 101.0) is None

    # 5 consecutive closed frames (px=300, accidentally faint-open) -> triggers 'open' on 5th frame
    res = [guard.evaluate(300, 110.0 + i * 0.2) for i in range(5)]
    assert res == [None, None, None, None, "open"]

    # After 0.5s, pixels dropped sharply (300 -> 20): accidental toggle OFF detected -> single 'restore'
    assert guard.evaluate(20, 111.5) == "restore"
    # Cooldown prevents flickering loop even if still low
    for i in range(6):
        assert guard.evaluate(20, 112.0 + i * 0.2) is None


def test_vision_move_rl_momentum_holds_direction_and_breaks_on_wall(tmp_path):
    mh = "ed23b488db07d5c1c93eb2bb819ae4c7d29900b38ded8f832412cee8621ee4ef"
    rl = VisionMovePolicyRL(tmp_path, model_hash=mh, seed=42)
    scene = np.full((576, 960, 3), 50, dtype=np.uint8)
    d1 = rl.decide(scene, allowed_keys={"move_up", "move_down", "move_left", "move_right"})
    rl.observe_outcome(5.5, frame_bgr=scene)
    # Within momentum window (~1.25s) and unblocked -> holds same direction (no zigzag)
    d2 = rl.decide(scene, allowed_keys={"move_up", "move_down", "move_left", "move_right"})
    assert d2.action_idx == d1.action_idx
    # Wall block breaks momentum immediately
    rl.observe_outcome(0.2, frame_bgr=scene)
    assert rl._hold_until_mono == 0.0
