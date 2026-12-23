import math
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from play_runtime import poe2_local_reflex_bot as real_bot
from play_runtime.vision_feedback import Feedback
from play_runtime.vision_opportunity import (
    MIN_EPISODE_SECONDS,
    OPPORTUNITY_KINDS,
    OpportunityTracker,
)


def _make_clean_hud_frame(seed=0):
    frame = np.full((576, 960, 3), 24, dtype=np.uint8)
    rng = np.random.default_rng(seed)
    field = rng.integers(20, 42, size=(380, 780, 3), dtype=np.uint8)
    frame[70:450, 90:870] = field
    y0 = int(576 * 0.795)
    strip_h = max(6, int(576 * 0.035))
    strip_top = 576 - strip_h
    frame[strip_top:strip_top + strip_h // 2, int(960 * 0.32):int(960 * 0.68)] = 20
    frame[strip_top + strip_h // 2:, int(960 * 0.32):int(960 * 0.68)] = 150
    sk_y0 = y0 + int(576 * 0.08)
    sk_y1 = y0 + int(576 * 0.18)
    sk_x0 = int(960 * 0.735)
    sk_x1 = int(960 * 0.865)
    frame[sk_y0:sk_y1:2, sk_x0:sk_x1] = 160
    frame[sk_y0 + 1:sk_y1:2, sk_x0:sk_x1] = 30
    left_w = int(960 * 0.13)
    frame[y0:, :left_w:2] = (20, 20, 170)
    frame[y0:, 1:left_w:2] = (10, 10, 40)
    hp_y0, hp_y1 = int(576 * 0.82), int(576 * 0.97)
    hp_x0, hp_x1 = int(960 * 0.025), int(960 * 0.105)
    frame[hp_y0:hp_y1, hp_x0:hp_x1] = (10, 15, 220)
    frame[hp_y0:hp_y1, hp_x0:hp_x1:2] = (10, 15, 130)
    right_x0 = int(960 * 0.87)
    frame[y0:, right_x0::2] = (190, 25, 15)
    frame[y0:, right_x0 + 1::2] = (45, 10, 10)
    mp_x0, mp_x1 = int(960 * 0.895), int(960 * 0.975)
    frame[hp_y0:hp_y1, mp_x0:mp_x1] = (220, 30, 10)
    frame[hp_y0:hp_y1, mp_x0:mp_x1:2] = (120, 20, 10)
    return frame


def _draw_close_x(frame, cx, cy):
    out = frame.copy()
    out[cy - 6:cy + 7, cx - 6:cx + 7] = (20, 25, 180)
    return out


def _draw_chat_border(frame):
    out = frame.copy()
    out[310:315, 16:348] = 18
    out[315:320, 16:348] = 180
    return out


def _draw_pause_menu(frame):
    out = frame.copy()
    out[118:322, 408:552] = 35
    for y in (130, 150, 170, 190, 210, 230, 250):
        out[y:y + 2, 408:552] = 150
        out[y + 8:y + 10, 408:552] = 20
    return out


def _draw_marsh_camp(frame):
    out = frame.copy()
    out[168:268, 426:534] = (230, 190, 180)
    out[272:348, 207:319] = (220, 110, 60)
    return out


def _draw_corridor_map_frame(seed=0):
    frame = _make_clean_hud_frame(seed)
    cv2.line(frame, (360, 170), (660, 170), (225, 130, 35), 2)
    cv2.line(frame, (360, 350), (660, 350), (225, 130, 35), 2)
    cv2.line(frame, (360, 170), (360, 350), (225, 130, 35), 2)
    return frame


def _make_mock_bot(
    *,
    hud=True,
    hp=0.85,
    mp=0.75,
    panel=False,
    world_ui=False,
    forbidden=None,
    waypoint_mask=None,
    attack_mask=None,
    ground_label=False,
    waypoint_dest=False,
    hp_boxes=None,
    motion_boxes=None,
    hazards=None,
    shift=(0.0, 0.0, 0.0),
    bfs_result=None,
):
    z_forb = forbidden if forbidden is not None else np.zeros((576, 960), dtype=np.uint8)
    z_wp = waypoint_mask if waypoint_mask is not None else np.zeros((576, 960), dtype=np.uint8)
    z_atk = attack_mask if attack_mask is not None else np.zeros((576, 960), dtype=np.uint8)
    hp_list = list(hp_boxes or [])
    hp_targets = [(b["aimX"], b["aimY"], math.hypot(b["aimX"] - 480, b["aimY"] - 271), False) for b in hp_list]
    mot_list = list(motion_boxes or [])
    mot_targets = [(b["aimX"], b["aimY"], math.hypot(b["aimX"] - 480, b["aimY"] - 271), False) for b in mot_list]
    return SimpleNamespace(
        is_active_ingame_hud_bgr=Mock(return_value=hud),
        estimate_hp_mp_ratio_bgr=Mock(return_value=(hp, mp)),
        detect_any_ui_panel_open_bgr=Mock(return_value=panel),
        detect_world_or_waypoint_ui_bgr=Mock(return_value=world_ui),
        build_interaction_zones_bgr=Mock(
            return_value=SimpleNamespace(
                waypoints=[],
                exits=[],
                goals=[],
                forbidden=z_forb,
                waypoint_mask=z_wp,
                attack_mask=z_atk,
            )
        ),
        build_overlay_ignore_mask=Mock(return_value=np.zeros((576, 960), dtype=np.uint8)),
        ground_label_at=Mock(return_value=ground_label),
        waypoint_destination=Mock(return_value=waypoint_dest),
        detect_monsters_with_boxes_bgr=Mock(return_value=(hp_targets, hp_list)),
        detect_moving_monsters_with_boxes_bgr=Mock(return_value=(mot_targets, mot_list)),
        _motion_overlaps_hp_body=real_bot._motion_overlaps_hp_body,
        detect_danger_hazards_bgr=Mock(return_value=list(hazards or [])),
        _point_hits_hazard=real_bot._point_hits_hazard,
        estimate_background_shift_vec=Mock(return_value=shift),
        choose_bfs_frontier_direction_from_map_bgr=Mock(return_value=bfs_result),
    )


def _valid_bfs_result(*, used_ridge=True, wall_px=80, move=(620, 270), goal=(720, 270)):
    wall_mask = np.zeros((320, 760), dtype=np.uint8)
    if wall_px > 0:
        wall_mask[10:12, 10:10 + wall_px] = 255
    return (
        2,
        "E",
        0.9,
        0.0,
        {
            "originImg": (480, 271),
            "pathImg": [(480, 271), (550, 270), move, goal],
            "goalImg": goal,
            "moveImg": move,
            "goalKind": "corridor",
            "renderInfo": {
                "usedTabRidge": used_ridge,
                "wallMaskRoi": wall_mask,
                "fogMaskRoi": np.zeros((320, 760), dtype=np.uint8),
            },
        },
    )


def _enemy_boxes(x=620, y=280):
    hp = {
        "x": x - 26,
        "y": y - 30,
        "w": 52,
        "h": 60,
        "kind": "hp_bar",
        "aimX": x,
        "aimY": y,
        "barPixels": 24,
    }
    mot = {
        "x": x - 22,
        "y": y - 24,
        "w": 44,
        "h": 48,
        "kind": "motion",
        "aimX": x + 2,
        "aimY": y + 1,
        "flowX": -2.5,
        "flowY": 0.4,
        "flowMag": 2.53,
    }
    return [hp], [mot]


def _make_pulsing_hazard_frames():
    f1 = _make_clean_hud_frame(11)
    f2 = _make_clean_hud_frame(12)
    cv2.circle(f1, (480, 271), 34, (15, 20, 210), -1)
    cv2.circle(f2, (480, 271), 42, (25, 35, 250), -1)
    hz1 = {"x": 446, "y": 237, "w": 68, "h": 68, "cx": 480, "cy": 271, "kind": "aoe"}
    hz2 = {"x": 438, "y": 229, "w": 84, "h": 84, "cx": 480, "cy": 271, "kind": "aoe"}
    return f1, f2, hz1, hz2


def test_constants_and_supported_kinds():
    assert set(OPPORTUNITY_KINDS) == {"idle_attack", "idle_evade", "idle_move"}
    assert MIN_EPISODE_SECONDS >= 1.5


def test_idle_attack_requires_duration_and_confirmed_body_plus_bar():
    tracker = OpportunityTracker()
    hp, mot = _enemy_boxes()
    bot = _make_mock_bot(hp_boxes=hp, motion_boxes=mot)
    fb = SimpleNamespace(offer_opportunity=Mock())
    f1 = _make_clean_hud_frame(1)
    f2 = _make_clean_hud_frame(2)
    f3 = _make_clean_hud_frame(3)

    assert tracker.observe(f1, 10.0, bot=bot, feedback=fb, eligible=True) is None
    assert tracker.observe(f2, 11.0, bot=bot, feedback=fb, eligible=True) is None
    fb.offer_opportunity.assert_not_called()

    emitted = tracker.observe(f3, 11.6, bot=bot, feedback=fb, eligible=True)
    assert emitted == "idle_attack"
    fb.offer_opportunity.assert_called_once_with(f3, 11.6, "idle_attack")

    f4 = _make_clean_hud_frame(4)
    assert tracker.observe(f4, 13.5, bot=bot, feedback=fb, eligible=True) is None
    assert fb.offer_opportunity.call_count == 1


def test_idle_attack_rejects_bar_only_and_motion_only():
    hp, mot = _enemy_boxes()
    fb = SimpleNamespace(offer_opportunity=Mock())

    bar_only_bot = _make_mock_bot(hp_boxes=hp, motion_boxes=[])
    t1 = OpportunityTracker()
    for idx, ts in enumerate((10.0, 10.8, 11.7, 12.6)):
        assert t1.observe(_make_clean_hud_frame(20 + idx), ts, bot=bar_only_bot, feedback=fb, eligible=True) is None
    fb.offer_opportunity.assert_not_called()

    motion_only_bot = _make_mock_bot(hp_boxes=[], motion_boxes=mot)
    t2 = OpportunityTracker()
    for idx, ts in enumerate((10.0, 10.8, 11.7, 12.6)):
        assert t2.observe(_make_clean_hud_frame(30 + idx), ts, bot=motion_only_bot, feedback=fb, eligible=True) is None
    fb.offer_opportunity.assert_not_called()


def test_idle_attack_rejects_anchored_static_scenery():
    hp, mot = _enemy_boxes(600, 260)
    bot = _make_mock_bot(hp_boxes=hp, motion_boxes=mot)
    fb = SimpleNamespace(offer_opportunity=Mock())
    base = _make_clean_hud_frame(40)
    rng = np.random.default_rng(41)
    textured = rng.integers(30, 220, size=(220, 220, 3), dtype=np.uint8)
    base[150:370, 490:710] = textured
    f1 = base.copy()
    f2 = base.copy()
    f2[75:85, 100:110] = 200
    f3 = base.copy()
    f3[75:85, 120:130] = 200

    tracker = OpportunityTracker()
    assert tracker.observe(f1, 10.0, bot=bot, feedback=fb, eligible=True) is None
    assert tracker.observe(f2, 10.9, bot=bot, feedback=fb, eligible=True) is None
    assert tracker.observe(f3, 11.8, bot=bot, feedback=fb, eligible=True) is None
    fb.offer_opportunity.assert_not_called()


def test_idle_evade_detects_dynamic_hazard_intersecting_player():
    f1, f2, hz1, hz2 = _make_pulsing_hazard_frames()
    bot = _make_mock_bot()
    bot.detect_danger_hazards_bgr = Mock(side_effect=[[hz1], [hz2]])
    fb = SimpleNamespace(offer_opportunity=Mock())
    tracker = OpportunityTracker()

    assert tracker.observe(f1, 20.0, bot=bot, feedback=fb, eligible=True) is None
    emitted = tracker.observe(f2, 21.6, bot=bot, feedback=fb, eligible=True)
    assert emitted == "idle_evade"
    fb.offer_opportunity.assert_called_once_with(f2, 21.6, "idle_evade")


def test_idle_evade_rejects_static_scenery_and_distant_hazard():
    static_base = _make_clean_hud_frame(50)
    cv2.rectangle(static_base, (450, 240), (510, 300), (15, 20, 220), -1)
    f1 = static_base.copy()
    f2 = static_base.copy()
    f2[75:85, 100:110] = 190
    hz = {"x": 450, "y": 240, "w": 60, "h": 60, "cx": 480, "cy": 270, "kind": "aoe"}
    bot = _make_mock_bot(hazards=[hz])
    fb = SimpleNamespace(offer_opportunity=Mock())

    tracker = OpportunityTracker()
    assert tracker.observe(f1, 20.0, bot=bot, feedback=fb, eligible=True) is None
    assert tracker.observe(f2, 21.7, bot=bot, feedback=fb, eligible=True) is None
    fb.offer_opportunity.assert_not_called()

    far_hz = {"x": 160, "y": 140, "w": 60, "h": 60, "cx": 190, "cy": 170, "kind": "aoe"}
    far_bot = _make_mock_bot(hazards=[far_hz])
    t2 = OpportunityTracker()
    assert t2.observe(_make_clean_hud_frame(51), 20.0, bot=far_bot, feedback=fb, eligible=True) is None
    assert t2.observe(_make_clean_hud_frame(52), 21.7, bot=far_bot, feedback=fb, eligible=True) is None
    fb.offer_opportunity.assert_not_called()


def test_idle_move_detects_stationary_open_path_and_rejects_empty_scene():
    fb = SimpleNamespace(offer_opportunity=Mock())
    bot = _make_mock_bot(bfs_result=_valid_bfs_result())
    tracker = OpportunityTracker()

    f1 = _draw_corridor_map_frame(61)
    f2 = _draw_corridor_map_frame(62)
    assert tracker.observe(f1, 30.0, bot=bot, feedback=fb, eligible=True) is None
    emitted = tracker.observe(f2, 31.6, bot=bot, feedback=fb, eligible=True)
    assert emitted == "idle_move"
    fb.offer_opportunity.assert_called_once_with(f2, 31.6, "idle_move")

    empty_fb = SimpleNamespace(offer_opportunity=Mock())
    empty_bot = _make_mock_bot(bfs_result=_valid_bfs_result(used_ridge=False, wall_px=0))
    t_empty = OpportunityTracker()
    assert t_empty.observe(_make_clean_hud_frame(63), 30.0, bot=empty_bot, feedback=empty_fb, eligible=True) is None
    assert t_empty.observe(_make_clean_hud_frame(64), 31.7, bot=empty_bot, feedback=empty_fb, eligible=True) is None
    empty_fb.offer_opportunity.assert_not_called()

    real_empty = OpportunityTracker()
    assert real_empty.observe(_make_clean_hud_frame(65), 30.0, bot=real_bot, feedback=empty_fb, eligible=True) is None
    assert real_empty.observe(_make_clean_hud_frame(66), 31.7, bot=real_bot, feedback=empty_fb, eligible=True) is None
    empty_fb.offer_opportunity.assert_not_called()


def test_idle_move_rejects_moving_camera():
    fb = SimpleNamespace(offer_opportunity=Mock())
    bot = _make_mock_bot(bfs_result=_valid_bfs_result(), shift=(8.0, 0.0, 8.0))
    tracker = OpportunityTracker()
    assert tracker.observe(_draw_corridor_map_frame(71), 40.0, bot=bot, feedback=fb, eligible=True) is None
    assert tracker.observe(_draw_corridor_map_frame(72), 41.7, bot=bot, feedback=fb, eligible=True) is None
    fb.offer_opportunity.assert_not_called()


def test_ineligible_resets_episode_and_prevents_carryover():
    hp, mot = _enemy_boxes()
    bot = _make_mock_bot(hp_boxes=hp, motion_boxes=mot)
    fb = SimpleNamespace(offer_opportunity=Mock())
    tracker = OpportunityTracker()

    assert tracker.observe(_make_clean_hud_frame(80), 10.0, bot=bot, feedback=fb, eligible=True) is None
    assert tracker.observe(_make_clean_hud_frame(81), 10.9, bot=bot, feedback=fb, eligible=False) is None
    assert tracker.observe(_make_clean_hud_frame(82), 11.7, bot=bot, feedback=fb, eligible=True) is None
    fb.offer_opportunity.assert_not_called()

    emitted = tracker.observe(_make_clean_hud_frame(83), 13.3, bot=bot, feedback=fb, eligible=True)
    assert emitted == "idle_attack"
    assert fb.offer_opportunity.call_count == 1


def test_rejects_repeated_identical_frames():
    hp, mot = _enemy_boxes()
    bot = _make_mock_bot(hp_boxes=hp, motion_boxes=mot)
    fb = SimpleNamespace(offer_opportunity=Mock())
    tracker = OpportunityTracker()
    same = _make_clean_hud_frame(90)

    assert tracker.observe(same, 10.0, bot=bot, feedback=fb, eligible=True) is None
    assert tracker.observe(same.copy(), 11.0, bot=bot, feedback=fb, eligible=True) is None
    assert tracker.observe(same.copy(), 12.0, bot=bot, feedback=fb, eligible=True) is None
    fb.offer_opportunity.assert_not_called()


def test_rejects_unsafe_screens_overlays_labels_waypoints_town_death_menu():
    hp, mot = _enemy_boxes()
    fb = SimpleNamespace(offer_opportunity=Mock())

    unsafe_cases = [
        (_make_mock_bot(hp_boxes=hp, motion_boxes=mot, hud=False), _make_clean_hud_frame(101), _make_clean_hud_frame(102)),
        (_make_mock_bot(hp_boxes=hp, motion_boxes=mot, hp=0.01), _make_clean_hud_frame(103), _make_clean_hud_frame(104)),
        (_make_mock_bot(hp_boxes=hp, motion_boxes=mot, panel=True), _make_clean_hud_frame(105), _make_clean_hud_frame(106)),
        (_make_mock_bot(hp_boxes=hp, motion_boxes=mot, world_ui=True), _make_clean_hud_frame(107), _make_clean_hud_frame(108)),
        (_make_mock_bot(hp_boxes=hp, motion_boxes=mot, ground_label=True), _make_clean_hud_frame(109), _make_clean_hud_frame(110)),
        (_make_mock_bot(hp_boxes=hp, motion_boxes=mot, waypoint_dest=True), _make_clean_hud_frame(111), _make_clean_hud_frame(112)),
        (_make_mock_bot(hp_boxes=hp, motion_boxes=mot), _draw_chat_border(_make_clean_hud_frame(113)), _draw_chat_border(_make_clean_hud_frame(114))),
        (_make_mock_bot(hp_boxes=hp, motion_boxes=mot), _draw_pause_menu(_make_clean_hud_frame(115)), _draw_pause_menu(_make_clean_hud_frame(116))),
        (_make_mock_bot(hp_boxes=hp, motion_boxes=mot), _draw_close_x(_make_clean_hud_frame(117), 938, 51), _draw_close_x(_make_clean_hud_frame(118), 938, 51)),
        (_make_mock_bot(hp_boxes=hp, motion_boxes=mot), _draw_marsh_camp(_make_clean_hud_frame(119)), _draw_marsh_camp(_make_clean_hud_frame(120))),
    ]

    for bot, f1, f2 in unsafe_cases:
        tracker = OpportunityTracker()
        assert tracker.observe(f1, 10.0, bot=bot, feedback=fb, eligible=True) is None
        assert tracker.observe(f2, 11.7, bot=bot, feedback=fb, eligible=True) is None
    fb.offer_opportunity.assert_not_called()

    forb = np.zeros((576, 960), dtype=np.uint8)
    forb[260:300, 600:640] = 255
    forb_bot = _make_mock_bot(hp_boxes=hp, motion_boxes=mot, forbidden=forb)
    t_forb = OpportunityTracker()
    assert t_forb.observe(_make_clean_hud_frame(121), 10.0, bot=forb_bot, feedback=fb, eligible=True) is None
    assert t_forb.observe(_make_clean_hud_frame(122), 11.7, bot=forb_bot, feedback=fb, eligible=True) is None
    fb.offer_opportunity.assert_not_called()


def test_global_rate_limit_persists_across_reset_and_caps_window():
    hp, mot = _enemy_boxes()
    bot = _make_mock_bot(hp_boxes=hp, motion_boxes=mot)
    fb = SimpleNamespace(offer_opportunity=Mock())
    tracker = OpportunityTracker(min_global_interval=10.0, max_offers_per_window=2, window_seconds=60.0)

    assert tracker.observe(_make_clean_hud_frame(130), 10.0, bot=bot, feedback=fb, eligible=True) is None
    assert tracker.observe(_make_clean_hud_frame(131), 11.6, bot=bot, feedback=fb, eligible=True) == "idle_attack"
    assert fb.offer_opportunity.call_count == 1

    tracker.reset()
    assert tracker.observe(_make_clean_hud_frame(132), 15.0, bot=bot, feedback=fb, eligible=True) is None
    assert tracker.observe(_make_clean_hud_frame(133), 16.6, bot=bot, feedback=fb, eligible=True) is None
    assert fb.offer_opportunity.call_count == 1

    tracker.reset()
    assert tracker.observe(_make_clean_hud_frame(134), 21.0, bot=bot, feedback=fb, eligible=True) is None
    assert tracker.observe(_make_clean_hud_frame(135), 22.6, bot=bot, feedback=fb, eligible=True) == "idle_attack"
    assert fb.offer_opportunity.call_count == 2

    tracker.reset()
    assert tracker.observe(_make_clean_hud_frame(136), 40.0, bot=bot, feedback=fb, eligible=True) is None
    assert tracker.observe(_make_clean_hud_frame(137), 41.6, bot=bot, feedback=fb, eligible=True) is None
    assert fb.offer_opportunity.call_count == 2

    tracker.reset()
    assert tracker.observe(_make_clean_hud_frame(138), 72.0, bot=bot, feedback=fb, eligible=True) is None
    assert tracker.observe(_make_clean_hud_frame(139), 73.6, bot=bot, feedback=fb, eligible=True) == "idle_attack"
    assert fb.offer_opportunity.call_count == 3


def test_guards_missing_feedback_method_and_declined_or_raising_feedback():
    hp, mot = _enemy_boxes()
    bot = _make_mock_bot(hp_boxes=hp, motion_boxes=mot)
    tracker = OpportunityTracker()
    f1 = _make_clean_hud_frame(140)
    f2 = _make_clean_hud_frame(141)

    for fb in (None, SimpleNamespace(), SimpleNamespace(offer=Mock(), close=Mock()), Mock(spec=("offer", "close"))):
        tracker.reset()
        assert tracker.observe(f1, 10.0, bot=bot, feedback=fb, eligible=True) is None
        assert tracker.observe(f2, 11.6, bot=bot, feedback=fb, eligible=True) is None

    declined_fb = SimpleNamespace(offer_opportunity=Mock(return_value=False))
    tracker.reset()
    assert tracker.observe(f1, 10.0, bot=bot, feedback=declined_fb, eligible=True) is None
    assert tracker.observe(f2, 11.6, bot=bot, feedback=declined_fb, eligible=True) is None
    declined_fb.offer_opportunity.assert_called_once_with(f2, 11.6, "idle_attack")
    assert tracker.observe(_make_clean_hud_frame(142), 13.4, bot=bot, feedback=declined_fb, eligible=True) is None
    assert declined_fb.offer_opportunity.call_count == 1

    raising_fb = SimpleNamespace(offer_opportunity=Mock(side_effect=RuntimeError("boom")))
    tracker.reset()
    assert tracker.observe(f1, 20.0, bot=bot, feedback=raising_fb, eligible=True) is None
    assert tracker.observe(f2, 21.6, bot=bot, feedback=raising_fb, eligible=True) is None
    raising_fb.offer_opportunity.assert_called_once_with(f2, 21.6, "idle_attack")

    spec_fb = Mock(spec=Feedback)
    spec_fb.offer_opportunity.return_value = True
    tracker.reset()
    assert tracker.observe(f1, 40.0, bot=bot, feedback=spec_fb, eligible=True) is None
    assert tracker.observe(f2, 41.6, bot=bot, feedback=spec_fb, eligible=True) == "idle_attack"
    spec_fb.offer_opportunity.assert_called_once_with(f2, 41.6, "idle_attack")


def test_priority_evade_over_attack_and_alternating_identicals_and_gaps():
    f1, f2, hz1, hz2 = _make_pulsing_hazard_frames()
    hp, mot = _enemy_boxes()
    bot = _make_mock_bot(hp_boxes=hp, motion_boxes=mot)
    bot.detect_danger_hazards_bgr = Mock(side_effect=[[hz1], [hz2]])
    fb = SimpleNamespace(offer_opportunity=Mock(return_value=True))
    tracker = OpportunityTracker()
    assert tracker.observe(f1, 10.0, bot=bot, feedback=fb, eligible=True) is None
    assert tracker.observe(f2, 11.6, bot=bot, feedback=fb, eligible=True) == "idle_evade"
    fb.offer_opportunity.assert_called_once_with(f2, 11.6, "idle_evade")

    alt_bot = _make_mock_bot(hp_boxes=hp, motion_boxes=mot)
    alt_fb = SimpleNamespace(offer_opportunity=Mock(return_value=True))
    t_alt = OpportunityTracker()
    fa = _make_clean_hud_frame(160)
    fb_img = _make_clean_hud_frame(161)
    assert t_alt.observe(fa, 10.0, bot=alt_bot, feedback=alt_fb, eligible=True) is None
    assert t_alt.observe(fb_img, 10.6, bot=alt_bot, feedback=alt_fb, eligible=True) is None
    assert t_alt.observe(fa.copy(), 11.7, bot=alt_bot, feedback=alt_fb, eligible=True) is None
    assert t_alt.observe(fb_img.copy(), 12.4, bot=alt_bot, feedback=alt_fb, eligible=True) is None
    alt_fb.offer_opportunity.assert_not_called()

    t_gap = OpportunityTracker(max_sample_gap=3.0)
    assert t_gap.observe(_make_clean_hud_frame(162), 10.0, bot=alt_bot, feedback=alt_fb, eligible=True) is None
    assert t_gap.observe(_make_clean_hud_frame(163), 15.0, bot=alt_bot, feedback=alt_fb, eligible=True) is None
    alt_fb.offer_opportunity.assert_not_called()

    t_neg = OpportunityTracker()
    assert t_neg.observe(_make_clean_hud_frame(164), -1.0, bot=alt_bot, feedback=alt_fb, eligible=True) is None
    alt_fb.offer_opportunity.assert_not_called()


def test_player_on_waypoint_and_panel_veto_and_move_direction_flip_reset():
    hp, mot = _enemy_boxes()
    wp_mask = np.zeros((576, 960), dtype=np.uint8)
    wp_mask[250:290, 460:500] = 255
    wp_bot = _make_mock_bot(hp_boxes=hp, motion_boxes=mot, waypoint_mask=wp_mask)
    fb = SimpleNamespace(offer_opportunity=Mock(return_value=True))
    t_wp = OpportunityTracker()
    assert t_wp.observe(_make_clean_hud_frame(170), 10.0, bot=wp_bot, feedback=fb, eligible=True) is None
    assert t_wp.observe(_make_clean_hud_frame(171), 11.7, bot=wp_bot, feedback=fb, eligible=True) is None
    fb.offer_opportunity.assert_not_called()

    clean_bot = _make_mock_bot(hp_boxes=hp, motion_boxes=mot)
    t_veto = OpportunityTracker(panel_veto=Mock(return_value=True))
    assert t_veto.observe(_make_clean_hud_frame(172), 10.0, bot=clean_bot, feedback=fb, eligible=True) is None
    assert t_veto.observe(_make_clean_hud_frame(173), 11.7, bot=clean_bot, feedback=fb, eligible=True) is None
    fb.offer_opportunity.assert_not_called()

    flip_bot = _make_mock_bot()
    flip_bot.choose_bfs_frontier_direction_from_map_bgr = Mock(
        side_effect=[
            _valid_bfs_result(move=(620, 270), goal=(720, 270)),
            _valid_bfs_result(move=(340, 270), goal=(240, 270)),
        ]
    )
    t_flip = OpportunityTracker()
    assert t_flip.observe(_draw_corridor_map_frame(174), 10.0, bot=flip_bot, feedback=fb, eligible=True) is None
    assert t_flip.observe(_draw_corridor_map_frame(175), 11.7, bot=flip_bot, feedback=fb, eligible=True) is None
    fb.offer_opportunity.assert_not_called()


def test_real_bot_detects_real_dynamic_hazard_and_rejects_real_static_hazard():
    fb = SimpleNamespace(offer_opportunity=Mock(return_value=True))
    f1, f2, _, _ = _make_pulsing_hazard_frames()
    t_real = OpportunityTracker()
    assert t_real.observe(f1, 50.0, bot=real_bot, feedback=fb, eligible=True) is None
    assert t_real.observe(f2, 51.6, bot=real_bot, feedback=fb, eligible=True) == "idle_evade"
    fb.offer_opportunity.assert_called_once_with(f2, 51.6, "idle_evade")

    static_fb = SimpleNamespace(offer_opportunity=Mock(return_value=True))
    static_base = _make_clean_hud_frame(180)
    cv2.circle(static_base, (480, 271), 38, (15, 20, 220), -1)
    s1 = static_base.copy()
    s2 = static_base.copy()
    s2[75:85, 100:110] = 200
    t_static = OpportunityTracker()
    assert t_static.observe(s1, 60.0, bot=real_bot, feedback=static_fb, eligible=True) is None
    assert t_static.observe(s2, 61.7, bot=real_bot, feedback=static_fb, eligible=True) is None
    static_fb.offer_opportunity.assert_not_called()


def test_fails_closed_on_detector_errors_and_invalid_inputs():
    hp, mot = _enemy_boxes()
    fb = SimpleNamespace(offer_opportunity=Mock())

    bad_bot = _make_mock_bot(hp_boxes=hp, motion_boxes=mot)
    bad_bot.detect_monsters_with_boxes_bgr = Mock(side_effect=RuntimeError("boom"))
    bad_bot.detect_danger_hazards_bgr = Mock(side_effect=cv2.error("boom"))
    bad_bot.choose_bfs_frontier_direction_from_map_bgr = Mock(side_effect=ValueError("boom"))
    tracker = OpportunityTracker()
    assert tracker.observe(_make_clean_hud_frame(150), 10.0, bot=bad_bot, feedback=fb, eligible=True) is None
    assert tracker.observe(_make_clean_hud_frame(151), 11.7, bot=bad_bot, feedback=fb, eligible=True) is None
    fb.offer_opportunity.assert_not_called()

    valid_bot = _make_mock_bot(hp_boxes=hp, motion_boxes=mot)
    t2 = OpportunityTracker()
    assert t2.observe(np.zeros((200, 300, 3), dtype=np.uint8), 10.0, bot=valid_bot, feedback=fb, eligible=True) is None
    assert t2.observe(_make_clean_hud_frame(152), float("nan"), bot=valid_bot, feedback=fb, eligible=True) is None
    assert t2.observe(_make_clean_hud_frame(153), True, bot=valid_bot, feedback=fb, eligible=True) is None
    assert t2.observe(_make_clean_hud_frame(154), 10.0, bot=valid_bot, feedback=fb, eligible=True) is None
    assert t2.observe(_make_clean_hud_frame(155), 9.5, bot=valid_bot, feedback=fb, eligible=True) is None
    fb.offer_opportunity.assert_not_called()


def test_bounded_overhead_throttles_burst_frames():
    hp, mot = _enemy_boxes()
    bot = _make_mock_bot(hp_boxes=hp, motion_boxes=mot)
    fb = SimpleNamespace(offer_opportunity=Mock())
    tracker = OpportunityTracker(min_sample_interval=0.4)

    emitted_count = 0
    for i in range(60):
        frame = _make_clean_hud_frame(200 + i)
        res = tracker.observe(frame, 100.0 + i * 0.05, bot=bot, feedback=fb, eligible=True)
        if res is not None:
            emitted_count += 1

    assert emitted_count == 1
    assert fb.offer_opportunity.call_count == 1
    assert bot.detect_monsters_with_boxes_bgr.call_count <= 8
    assert bot.build_interaction_zones_bgr.call_count <= 8


def test_real_feedback_interoperates_with_opportunity_tracker(tmp_path):
    for flag in ("vision_auto.enabled", "vision_judge.enabled"):
        (tmp_path / flag).touch()
    hp, mot = _enemy_boxes()
    bot = _make_mock_bot(hp_boxes=hp, motion_boxes=mot)
    fb = Feedback(tmp_path, bot)
    try:
        tracker = OpportunityTracker()
        f1 = _make_clean_hud_frame(260)
        f2 = _make_clean_hud_frame(261)
        assert tracker.observe(f1, 100.0, bot=bot, feedback=fb, eligible=True) is None
        assert tracker.observe(f2, 101.6, bot=bot, feedback=fb, eligible=True) == "idle_attack"
        assert fb.stats["opportunity_offered"] == 1
    finally:
        fb.close()


def test_throttled_intermediate_unsafe_frame_resets_episode():
    hp, mot = _enemy_boxes()
    bot = _make_mock_bot(hp_boxes=hp, motion_boxes=mot)
    fb = SimpleNamespace(offer_opportunity=Mock(return_value=True))
    tracker = OpportunityTracker(min_sample_interval=0.5)

    assert tracker.observe(_make_clean_hud_frame(270), 10.0, bot=bot, feedback=fb, eligible=True) is None
    assert tracker.observe(_draw_close_x(_make_clean_hud_frame(271), 938, 51), 10.2, bot=bot, feedback=fb, eligible=True) is None
    assert tracker.observe(_make_clean_hud_frame(272), 11.6, bot=bot, feedback=fb, eligible=True) is None
    fb.offer_opportunity.assert_not_called()

