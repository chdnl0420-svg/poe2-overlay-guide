import numpy as np

from play_runtime.vision_combat_rl import (
    CombatRLRuntime,
    CombatStateFeatures,
    VisualMotionPersistenceTracker,
    compute_combat_reward,
    extract_visual_combat_signal,
)
import updater


def test_extract_visual_combat_signal_idle_vs_dynamic_and_hit():
    rng = np.random.default_rng(7)
    base = rng.integers(30, 120, size=(576, 960, 3), dtype=np.uint8)

    # Identical frame + full HP -> not engaged (prevents firing Ice Shot at empty air)
    sig_idle = extract_visual_combat_signal(base, base.copy(), hp_ratio=1.0, mp_ratio=1.0, prev_hp_ratio=1.0)
    assert sig_idle["engaged"] is False
    assert sig_idle["active_cells"] == 0

    # Independent localized dynamic motion in upper-right quadrant -> engaged & aims toward that region
    moved = base.copy()
    moved[140:230, 620:740] = 240
    sig_dyn = extract_visual_combat_signal(base, moved, hp_ratio=1.0, mp_ratio=1.0, prev_hp_ratio=1.0)
    assert sig_dyn["engaged"] is True
    assert sig_dyn["active_cells"] >= 1
    assert sig_dyn["aim_x"] > 0.55

    # Taking damage (HP drop) even with static background -> engaged
    sig_hit = extract_visual_combat_signal(base, base.copy(), hp_ratio=0.75, mp_ratio=0.9, prev_hp_ratio=0.95)
    assert sig_hit["engaged"] is True
    assert sig_hit["hp_drop"] >= 0.19

    # Center player body/wing flutter inside masked ellipse must NOT trigger false combat engagement
    wing = base.copy()
    wing[240:330, 420:540] = 245
    sig_wing = extract_visual_combat_signal(base, wing, hp_ratio=1.0, mp_ratio=1.0, prev_hp_ratio=1.0, since_attack_sec=5.0)
    assert sig_wing["engaged"] is False

    # Right after our own attack (since_attack_sec < 1.2), residual projectile VFX must NOT loop-trigger
    sig_vfx = extract_visual_combat_signal(base, moved, hp_ratio=1.0, mp_ratio=0.9, prev_hp_ratio=1.0, since_attack_sec=0.3)
    assert sig_vfx["engaged"] is False


def test_pure_visual_combat_rl_decides_and_learns_without_legacy_detector(tmp_path):
    mh = "ed23b488db07d5c1c93eb2bb819ae4c7d29900b38ded8f832412cee8621ee4ef"
    rt = CombatRLRuntime(tmp_path, model_hash=mh, seed=3)
    rng = np.random.default_rng(11)
    f1 = rng.integers(20, 100, size=(576, 960, 3), dtype=np.uint8)
    f2 = f1.copy()
    f2[200:290, 560:680] = 235

    sig1 = extract_visual_combat_signal(f1, f2, hp_ratio=0.9, mp_ratio=0.9, prev_hp_ratio=0.95)
    dec = rt.decide(sig1["features"], zone_kind="combat")
    assert dec.active is True
    assert dec.action is not None

    # Next frame: threat cleared cleanly without HP drop -> positive reward & policy updated
    sig2 = extract_visual_combat_signal(f2, f2.copy(), hp_ratio=0.9, mp_ratio=0.85, prev_hp_ratio=0.9)
    reward = rt.observe_outcome(sig2["features"], deaths_delta=0)
    assert reward is not None
    snap = rt.snapshot()
    assert snap["decisions"] == 1
    assert snap["learns"] == 1
    assert snap["policy_changed"] is True


def test_updater_web_redirect_fallback_populates_fast_payload_zip():
    info = updater.check_for_update(
        "1.1.335",
        "chdnl0420-svg/poe2-overlay-guide",
        fetcher=lambda url, t: (_ for _ in ()).throw(RuntimeError("403 rate limit")),
        redirect_fetcher=lambda url, t: "https://github.com/chdnl0420-svg/poe2-overlay-guide/releases/tag/v1.1.336",
    )
    assert info.has_update is True
    assert info.latest_version == "1.1.336"
    assert info.fast_download_url.endswith("/v1.1.336/payload.zip")
    assert info.fast_sha256_url.endswith("/v1.1.336/payload.zip.sha256")


def test_temporal_persistence_blocks_single_frame_wave_shimmer():
    tracker = VisualMotionPersistenceTracker(required_frames=3, max_shift=0.22)
    # 1-frame and 2-frame wave shimmer must be rejected
    assert tracker.update(True, 0.70, 0.35) is False
    assert tracker.update(False, 0.70, 0.35) is False
    assert tracker.update(True, 0.70, 0.35) is False
    assert tracker.update(True, 0.72, 0.36) is False
    # 3rd consecutive frame in same/adjacent region -> confirmed
    assert tracker.update(True, 0.74, 0.38) is True


def test_fake_kill_reward_blocked_without_verified_combat():
    prev_s = CombatStateFeatures(enemy_count=1, enemy_dist_norm=0.4, hp_ratio=1.0, hp_drop=0.0, mp_ratio=1.0, since_attack_sec=2.0)
    next_s = CombatStateFeatures(enemy_count=0, enemy_dist_norm=0.5, hp_ratio=1.0, hp_drop=0.0, mp_ratio=0.95, since_attack_sec=0.2)
    # Transient shimmer vanishing (1 -> 0) with verified_combat=False must NEVER grant +0.38; must penalize (-0.15)
    r_fake = compute_combat_reward(action="kite_attack", prev_state=prev_s, next_state=next_s, verified_combat=False, xp_gained=False)
    assert r_fake <= -0.10
    # Real combat with XP gain grants positive kill reward
    r_real = compute_combat_reward(action="kite_attack", prev_state=prev_s, next_state=next_s, verified_combat=True, xp_gained=True)
    assert r_real >= 0.30


def test_low_hp_without_hit_or_motion_never_triggers_empty_air_attack():
    rng = np.random.default_rng(19)
    empty_bridge = rng.integers(30, 120, size=(576, 960, 3), dtype=np.uint8)
    for hp_val in (0.25, 0.43, 0.68):
        sig = extract_visual_combat_signal(
            empty_bridge,
            empty_bridge.copy(),
            hp_ratio=hp_val,
            mp_ratio=0.5,
            prev_hp_ratio=hp_val,
            since_attack_sec=5.0,
            model_attack_intent=False,
        )
        assert sig["engaged"] is False
        assert sig["hp_drop"] == 0.0
