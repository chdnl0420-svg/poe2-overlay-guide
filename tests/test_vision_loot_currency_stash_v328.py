from __future__ import annotations

import numpy as np

from play_runtime import poe2_local_reflex_bot as bot
from play_runtime import vision_atlas_mapping as vam
from play_runtime import vision_currency_counter as vcc
from play_runtime import vision_hideout_executor as vhe
from play_runtime import vision_session as vs


def test_pick_nearest_ground_loot_point_and_clear_aim_allow_ground_label() -> None:
    frame = np.zeros((576, 960, 3), dtype=np.uint8)
    # Draw two realistic text-textured ground loot labels on dark background inside allowed region
    # Label 1: nearer to center (480, 270) -> x=420..476, y=252..257 (dark border above/below, alternating glyph strokes)
    for x in range(422, 474):
        if x % 3 != 0:
            frame[252:257, x] = (220, 220, 220)
    # Label 2: farther -> x=200..260, y=182..187
    for x in range(202, 258):
        if x % 3 != 0:
            frame[182:187, x] = (220, 220, 220)

    zones = bot.build_interaction_zones_bgr(frame)
    pt = bot.pick_nearest_ground_loot_point(frame, zones)
    assert pt is not None
    assert abs(pt[0] - 447) <= 12 and abs(pt[1] - 254) <= 8

    # Default _clear_aim blocks ground label, allow_ground_label=True permits picking it up
    blocked = False
    try:
        vs._clear_aim(bot, frame, pt)
    except Exception as exc:
        blocked = getattr(exc, "code", "") == "aim_ground_label"
    assert blocked is True

    # With allow_ground_label=True it must succeed (not raise aim_ground_label)
    vs._clear_aim(bot, frame, pt, allow_ground_label=True)


def test_inventory_scan_summary_and_currency_counter_observation() -> None:
    # Build synthetic frame with inventory header + 12x5 grid where 55 cells are occupied (<= 6 empty -> inventory_full)
    frame = np.full((576, 960, 3), 8, dtype=np.uint8)
    # Bright gold inventory header region (x=0.77..0.90, y=0.068..0.100) + close X (x=0.972..0.990, y=0.070..0.098)
    frame[40:56, 740:860:2] = (30, 175, 225)
    frame[40:56, 741:860:2] = (20, 95, 130)
    frame[42:54, 935:948:2] = (30, 150, 210)
    # Fill 55 of 60 cells in 12x5 inventory grid (0.684..0.987, 0.561..0.793) with textured items
    gx0, gy0, gx1, gy1 = 0.684, 0.561, 0.987, 0.793
    cw = (gx1 - gx0) / 12.0
    ch = (gy1 - gy0) / 5.0
    rng = np.random.default_rng(123)
    idx = 0
    for r in range(5):
        for c in range(12):
            idx += 1
            if idx <= 55:
                x0 = int(round((gx0 + (c + 0.15) * cw) * 960))
                x1 = int(round((gx0 + (c + 0.85) * cw) * 960))
                y0 = int(round((gy0 + (r + 0.15) * ch) * 576))
                y1 = int(round((gy0 + (r + 0.85) * ch) * 576))
                frame[y0:y1, x0:x1] = rng.integers(25, 230, size=(max(1, y1 - y0), max(1, x1 - x0), 3), dtype=np.uint8)

    summary = vam.scan_inventory_slots_summary(frame)
    assert summary["inventory_open"] is True
    assert summary["empty_count"] <= 6
    assert len(summary["safe_loot_points"]) >= 50
    # Ensure ZERO points inside equipped danger zone (0.678..0.992, 0.105..0.555)
    for sx, sy in summary["safe_loot_points"]:
        assert not (0.678 <= sx <= 0.992 and 0.105 <= sy <= 0.555)

    # CurrencyCounter observes open inventory safely
    cc = vcc.CurrencyCounter()
    delta = cc.observe_inventory_frame(frame, inventory_open=True)
    assert isinstance(delta, float)
    assert isinstance(cc.snapshot(), dict)


def test_atlas_obs_hunt_completion_return_portal_and_cleanup_done(tmp_path) -> None:
    frame = np.full((576, 960, 3), 30, dtype=np.uint8)
    obs_done = vam.build_atlas_observation_from_frame(
        frame,
        zone_kind="combat",
        goal_text="아틀라스 매핑",
        no_enemy_no_frontier_sec=26.0,
    )
    assert obs_done.map_completed is True

    obs_time = vam.build_atlas_observation_from_frame(
        frame,
        zone_kind="combat",
        goal_text="아틀라스 매핑",
        hunt_elapsed_sec=245.0,
    )
    assert obs_time.map_completed is True

    ctrl = vam.AtlasMappingController(tmp_path)
    ctrl.sync_direct_field_start(now=1.0)
    assert ctrl.state == vam.AtlasState.HUNTING_IN_MAP
    dec = ctrl.step(obs_done)
    assert ctrl.state == vam.AtlasState.RETURN_TO_HIDEOUT
    assert dec.action == "open_return_portal"

    # Simulate hideout return -> CLEANUP_ITEMS -> cleanup_steps_done=True -> FIND_MAP_DEVICE
    obs_hideout = vam.build_atlas_observation_from_frame(
        frame, zone_kind="hideout", goal_text="아틀라스 매핑"
    )
    ctrl.step(obs_hideout)
    assert ctrl.state == vam.AtlasState.CLEANUP_ITEMS

    obs_cleaned = vam.build_atlas_observation_from_frame(
        frame, zone_kind="hideout", goal_text="아틀라스 매핑", cleanup_steps_done=True
    )
    assert obs_cleaned.cleanup_done is True
    ctrl.step(obs_cleaned)
    assert ctrl.state == vam.AtlasState.FIND_MAP_DEVICE


def test_hideout_executor_stash_loot_caps_at_12_and_blocks_equipped() -> None:
    pts = [(0.70 + (i % 10) * 0.02, 0.58 + (i // 10) * 0.04) for i in range(20)]
    # Inject an equipped danger-zone coordinate too
    pts.insert(0, (0.82, 0.30))
    steps = vhe.build_hideout_action_steps(
        "atlas_rl", "stash_loot", is_hideout=True, safe_loot_points=pts
    )
    ctrl_clicks = [s for s in steps if s.kind == "ctrl_click"]
    assert 1 <= len(ctrl_clicks) <= 12
    for s in steps:
        assert str(s.key or "").lower() not in ("esc", "escape")
        if s.point is not None:
            assert not vhe.is_in_equipped_danger_zone(s.point[0], s.point[1])
