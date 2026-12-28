import json

from play_runtime.vision_atlas_mapping import (
    AtlasMappingController,
    AtlasNodeCandidate,
    AtlasObservation,
    AtlasState,
    CleanupAction,
    CleanupItem,
    WaystoneCandidate,
    classify_cleanup_item,
    is_atlas_mapping_goal,
)


def test_is_atlas_mapping_goal_detection():
    assert is_atlas_mapping_goal("아틀라스 지도 매핑 및 사냥 (은신처나 마을에서는 지도장치를 열고...)") is True
    assert is_atlas_mapping_goal("지도장치 열기") is True
    assert is_atlas_mapping_goal("액트 2 보스 처치") is False
    assert is_atlas_mapping_goal("") is False


def test_classify_cleanup_item_rules():
    assert classify_cleanup_item(CleanupItem("과부우박 활", "Bow", "unique")) == CleanupAction.PROTECT
    assert classify_cleanup_item(CleanupItem("15등급 웨이스트스톤", "Waystone")) == CleanupAction.PROTECT
    assert classify_cleanup_item(CleanupItem("생명력 플라스크", "Flask")) == CleanupAction.PROTECT
    assert classify_cleanup_item(CleanupItem("장착 반지", "Ring", "rare", equipped=True)) == CleanupAction.PROTECT
    assert classify_cleanup_item(CleanupItem("엑잘티드 오브", "Currency", "currency")) == CleanupAction.STASH
    assert classify_cleanup_item(CleanupItem("고유 갑옷", "Body Armour", "unique")) == CleanupAction.STASH
    assert classify_cleanup_item(CleanupItem("얼음 화살 스킬 젬", "Gem", "gem")) == CleanupAction.STASH
    assert classify_cleanup_item(CleanupItem("잡다한 레어 장갑", "Gloves", "rare")) == CleanupAction.SELL


def _run_one_full_cycle(ctrl: AtlasMappingController, t0: float, trigger_inventory_full: bool = False):
    goal = "아틀라스 지도 매핑 및 사냥"
    # 1. Open map device
    d = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, map_device_point=(480.0, 290.0), now=t0))
    assert d.action == "click_map_device"
    d = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, now=t0 + 1))
    assert d.state == AtlasState.SELECT_ATLAS_NODE and d.reward_event.reward == 0.15

    # 2. Select reachable incomplete Atlas node
    node = AtlasNodeCandidate(node_id="n1", x=420.0, y=310.0, reachable=True, completed=False)
    d = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_nodes=(node,), now=t0 + 2))
    assert d.action == "select_atlas_node"
    d = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_node_selected=True, now=t0 + 3))
    assert d.state == AtlasState.SELECT_WAYSTONE and d.reward_event.reward == 0.15

    # 3. Insert verified waystone (inventory preferred)
    ws = WaystoneCandidate(source="inventory", x=700.0, y=400.0, item_text="15등급 웨이스트스톤", item_type="Waystone")
    d = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, candidates=(ws,), now=t0 + 4))
    assert d.action == "insert_waystone"
    d = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, waystone_inserted=True, now=t0 + 5))
    assert d.state == AtlasState.ACTIVATE_MAP and d.reward_event.reward == 0.25

    # 4. Activate & enter portal -> HUNTING_IN_MAP
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, activate_button_point=(500.0, 500.0), now=t0 + 6))
    d = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, map_activated=True, now=t0 + 7))
    assert d.state == AtlasState.AWAITING_PORTAL and d.reward_event.reward == 0.30
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, portal_point=(450.0, 260.0), now=t0 + 8))
    d = ctrl.step(AtlasObservation(zone_kind="field", goal_text=goal, entered_field_zone=True, now=t0 + 9))
    assert d.state == AtlasState.HUNTING_IN_MAP and d.reward_event.reward == 1.00

    # 5. Hunt delegated -> finish map or inventory_full -> return to hideout
    d = ctrl.step(AtlasObservation(zone_kind="field", goal_text=goal, now=t0 + 10))
    assert d.action == "delegate_field_hunt"
    d = ctrl.step(
        AtlasObservation(
            zone_kind="field",
            goal_text=goal,
            map_completed=not trigger_inventory_full,
            inventory_full=trigger_inventory_full,
            return_portal_point=(480.0, 280.0),
            now=t0 + 40,
        )
    )
    assert d.state == AtlasState.RETURN_TO_HIDEOUT
    d = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, now=t0 + 42))
    assert d.state == AtlasState.CLEANUP_ITEMS and d.reward_event.reward == 0.20

    # 6. Cleanup: stash unique/currency, sell unnecessary rare, protect waystone
    items = (
        CleanupItem("고유 반지", "Ring", "unique"),
        CleanupItem("디바인 오브", "Currency", "currency"),
        CleanupItem("불필요 레어 부츠", "Boots", "rare"),
        CleanupItem("15등급 웨이스트스톤", "Waystone"),
    )
    d = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, cleanup_items=items, cleanup_done=True, now=t0 + 45))
    assert d.reward_event is not None and d.reward_event.reward == 0.30
    assert d.cleanup_plan == {"stash": 2, "sell": 1, "protect": 1}
    assert d.state == AtlasState.FIND_MAP_DEVICE  # Automatically ready for next cycle!


def test_two_consecutive_atlas_cycles_and_jsonl_log(tmp_path):
    ctrl = AtlasMappingController(root=tmp_path)
    _run_one_full_cycle(ctrl, t0=1.0, trigger_inventory_full=False)
    _run_one_full_cycle(ctrl, t0=50.0, trigger_inventory_full=True)

    snap = ctrl.snapshot()
    assert snap["completed_cycles"] == 2
    assert snap["total_score"] == 4.70  # 2.35 * 2
    assert snap["safety_blocks"] == 0
    assert snap["state"] == str(AtlasState.FIND_MAP_DEVICE)

    log_path = tmp_path / "atlas_mapping_experiment" / "session.jsonl"
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert rows[0]["cycle_score"] == 2.35 and rows[0]["stashed_count"] == 2 and rows[0]["sold_count"] == 1
    assert rows[1]["cycle_score"] == 2.35 and rows[1]["completed_cycles"] == 2


def test_protected_gear_sell_attempt_and_destroy_confirm_hard_blocked(tmp_path):
    goal = "아틀라스 매핑"
    ctrl = AtlasMappingController(root=tmp_path)
    # Jump to CLEANUP_ITEMS via normal transitions
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, now=1.0))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_node_selected=True, now=2.0))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, waystone_inserted=True, now=3.0))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, map_activated=True, now=4.0))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, portal_point=(1.0, 1.0), now=5.0))
    ctrl.step(AtlasObservation(zone_kind="field", goal_text=goal, entered_field_zone=True, now=6.0))
    ctrl.step(AtlasObservation(zone_kind="field", goal_text=goal, map_completed=True, now=7.0))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, now=8.0))
    assert ctrl.state == AtlasState.CLEANUP_ITEMS

    # Attempt to sell protected gear ("과부우박") -> -1.00 & immediate STOPPED
    bad_sell = CleanupItem("과부우박 활", "Bow", "unique", attempted_sell=True)
    d = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, cleanup_items=(bad_sell,), now=9.0))
    assert d.state == AtlasState.STOPPED
    assert d.reward_event is not None and d.reward_event.reward == -1.00
    assert ctrl.snapshot()["safety_blocks"] == 1


def test_anchors_loader_and_equipped_danger_zone_hard_block():
    from play_runtime.vision_atlas_mapping import (
        is_point_in_equipped_danger_zone,
        load_atlas_ui_anchors,
        validate_click_point_safety,
    )

    anchors = load_atlas_ui_anchors()
    assert "atlas_ui" in anchors
    assert "reachable_blue_nodes_norm" in anchors["atlas_ui"]
    assert "activate_button_norm" in anchors["atlas_ui"]

    # Inside equipped_danger_zone_norm [0.678, 0.125, 0.992, 0.545] -> MUST be blocked
    assert is_point_in_equipped_danger_zone(0.80, 0.30, anchors) is True
    ok, reason = validate_click_point_safety(0.80, 0.30, anchors)
    assert ok is False and reason == "equipped_danger_zone_blocked"

    # Destroy confirm open -> MUST be blocked even at safe point
    ok2, reason2 = validate_click_point_safety(0.432, 0.695, anchors, destroy_confirm_open=True)
    assert ok2 is False and reason2 == "destroy_confirm_open"

    # Activate button [0.432, 0.695] -> safe
    ok3, reason3 = validate_click_point_safety(0.432, 0.695, anchors)
    assert ok3 is True and reason3 == "ok"


def test_build_atlas_observation_from_frame_conservative_and_bgra():
    import numpy as np
    from play_runtime.vision_atlas_mapping import (
        build_atlas_observation_from_frame,
        load_atlas_ui_anchors,
    )

    anchors = load_atlas_ui_anchors()

    # Blank/dark frame -> conservative empty observation (no false clicks)
    dark = np.zeros((576, 960, 4), dtype=np.uint8)
    obs_dark = build_atlas_observation_from_frame(dark, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anchors)
    assert obs_dark.atlas_ui_open is False
    assert obs_dark.atlas_nodes == ()
    assert obs_dark.map_device_point is None

    # Calibrated BGRA frame with cyan reachable node + gold activate button
    bgra = np.full((576, 960, 4), 20, dtype=np.uint8)
    bgra[:, :, 3] = 255
    nx, ny = anchors["atlas_ui"]["reachable_blue_nodes_norm"][0]
    px, py = int(round(nx * 960)), int(round(ny * 576))
    bgra[py - 6 : py + 7, px - 6 : px + 7, :3] = (230, 210, 60)  # BGR cyan glow
    ax0, ay0, ax1, ay1 = anchors["atlas_ui"]["activate_button_bounds_norm"]
    bgra[int(ay0 * 576) : int(ay1 * 576), int(ax0 * 960) : int(ax1 * 960), :3] = (40, 150, 210)  # BGR gold

    obs_ui = build_atlas_observation_from_frame(bgra, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anchors)
    assert obs_ui.atlas_ui_open is True
    assert len(obs_ui.atlas_nodes) >= 1
    assert obs_ui.activate_button_point is not None


def test_trade_anchors_and_session_wiring_safety():
    from play_runtime.vision_atlas_mapping import load_atlas_ui_anchors, validate_click_point_safety
    from play_runtime import vision_session

    anchors = load_atlas_ui_anchors()
    assert vision_session._TradeUpgradeRewardScorer is not None
    assert vision_session._NpcMarketListingController is not None
    assert vision_session._InGameTradeSearchController is not None

    # NPC merchant shop tab and slash market search button are outside equipped danger zone
    shop_tab = anchors["npc_merchant_shop"]["tab_shop_listing_norm"]
    search_btn = anchors["slash_in_game_market"]["search_button_norm"]
    assert validate_click_point_safety(shop_tab[0], shop_tab[1], anchors)[0] is True
    assert validate_click_point_safety(search_btn[0], search_btn[1], anchors)[0] is True


def _run_tiered_cycle(
    ctrl: AtlasMappingController,
    t0: float,
    *,
    candidates,
    deaths: int = 0,
):
    goal = "아틀라스 지도 매핑 및 사냥"
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, map_device_point=(480.0, 290.0), now=t0))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, now=t0 + 1))
    node = AtlasNodeCandidate(node_id="n1", x=420.0, y=310.0, reachable=True, completed=False)
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_nodes=(node,), now=t0 + 2))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_node_selected=True, now=t0 + 3))

    d_ws = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, candidates=tuple(candidates), now=t0 + 4))
    assert d_ws.action == "insert_waystone"
    chosen = next(c for c in candidates if (c.x, c.y) == d_ws.point)
    ctrl.step(
        AtlasObservation(
            zone_kind="hideout",
            goal_text=goal,
            waystone_inserted=True,
            tier=chosen.tier,
            monster_level=chosen.monster_level,
            now=t0 + 5,
        )
    )
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, activate_button_point=(500.0, 500.0), now=t0 + 6))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, map_activated=True, now=t0 + 7))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, portal_point=(450.0, 260.0), now=t0 + 8))
    ctrl.step(AtlasObservation(zone_kind="field", goal_text=goal, entered_field_zone=True, now=t0 + 9))

    # Hunt & report deaths if any
    d_hunt = ctrl.step(AtlasObservation(zone_kind="field", goal_text=goal, deaths=deaths, now=t0 + 15))
    d_ret = ctrl.step(
        AtlasObservation(
            zone_kind="field",
            goal_text=goal,
            deaths=deaths,
            map_completed=True,
            return_portal_point=(480.0, 280.0),
            now=t0 + 30,
        )
    )
    d_hide = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, deaths=deaths, now=t0 + 32))
    d_done = ctrl.step(
        AtlasObservation(
            zone_kind="hideout",
            goal_text=goal,
            cleanup_items=(CleanupItem("엑잘티드 오브", "Currency", "currency"),),
            cleanup_done=True,
            now=t0 + 35,
        )
    )
    return chosen, d_hunt, d_ret, d_hide, d_done


def test_tier_progression_deathless_bonus_death_clamp_and_gear_upgrade_unlock(tmp_path):
    from play_runtime.vision_atlas_mapping import select_preferred_waystone

    # Unit check for select_preferred_waystone
    pool = (
        WaystoneCandidate("inventory", 10.0, 10.0, "1등급 웨이스트스톤", "Waystone", tier=1, monster_level=65),
        WaystoneCandidate("inventory", 20.0, 10.0, "3등급 웨이스트스톤", "Waystone", tier=3, monster_level=67),
        WaystoneCandidate("inventory", 30.0, 10.0, "5등급 웨이스트스톤", "Waystone", tier=5, monster_level=69),
    )
    assert select_preferred_waystone(pool, safe_max_tier=16).tier == 5
    assert select_preferred_waystone(pool, safe_max_tier=4).tier == 3

    ctrl = AtlasMappingController(root=tmp_path)

    # 1. T1 deathless clear: base 0.0 + new best (+0.50) = 2.35 + 0.50 = 2.85
    c1 = (WaystoneCandidate("inventory", 10.0, 10.0, "1등급 웨이스트스톤", "Waystone", tier=1, monster_level=65),)
    _run_tiered_cycle(ctrl, t0=1.0, candidates=c1, deaths=0)
    log_path = tmp_path / "atlas_mapping_experiment" / "session.jsonl"
    rows = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["current_tier"] == 1
    assert rows[-1]["best_cleared_tier"] == 1
    assert rows[-1]["deaths"] == 0
    assert rows[-1]["cycle_score"] == 2.85

    # 2. T3 deathless clear: base min(2.0, (3-1)*0.10)=0.20 + new best (+0.50) => 2.35 + 0.70 = 3.05
    c3 = (
        WaystoneCandidate("inventory", 10.0, 10.0, "1등급 웨이스트스톤", "Waystone", tier=1, monster_level=65),
        WaystoneCandidate("inventory", 20.0, 10.0, "3등급 웨이스트스톤", "Waystone", tier=3, monster_level=67),
    )
    chosen3, *_ = _run_tiered_cycle(ctrl, t0=50.0, candidates=c3, deaths=0)
    assert chosen3.tier == 3
    rows = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["current_tier"] == 3
    assert rows[-1]["best_cleared_tier"] == 3
    assert rows[-1]["cycle_score"] == 3.05

    # 3. T5 death -> -1.50 penalty, 0 tier bonus, safe_max_tier clamped down to 4
    c5 = (
        WaystoneCandidate("inventory", 20.0, 10.0, "3등급 웨이스트스톤", "Waystone", tier=3, monster_level=67),
        WaystoneCandidate("inventory", 30.0, 10.0, "5등급 웨이스트스톤", "Waystone", tier=5, monster_level=69),
    )
    chosen5, d_hunt, *_ = _run_tiered_cycle(ctrl, t0=100.0, candidates=c5, deaths=1)
    assert chosen5.tier == 5
    assert d_hunt.reward_event is not None and d_hunt.reward_event.reward == -1.50
    rows = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["current_tier"] == 5
    assert rows[-1]["best_cleared_tier"] == 3
    assert rows[-1]["safe_max_tier"] == 4
    assert rows[-1]["deaths"] == 1
    assert rows[-1]["cycle_score"] == 0.85  # 2.35 base milestones - 1.50 death penalty, 0 tier bonus

    # Next cycle before gear upgrade must pick T3 (safe_max_tier == 4 skips T5)
    chosen_safe, *_ = _run_tiered_cycle(ctrl, t0=150.0, candidates=c5, deaths=0)
    assert chosen_safe.tier == 3

    # 4. After gear upgrade -> unlock high tier again and clear T5 deathless!
    ctrl.notify_gear_upgraded()
    assert ctrl.snapshot()["safe_max_tier"] == 16
    chosen5_retry, *_ = _run_tiered_cycle(ctrl, t0=200.0, candidates=c5, deaths=0)
    assert chosen5_retry.tier == 5
    rows = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["current_tier"] == 5
    assert rows[-1]["best_cleared_tier"] == 5
    assert rows[-1]["cycle_score"] == 3.25  # 2.35 + 0.40 ((5-1)*0.10) + 0.50 new best


def _make_synthetic_atlas_top_chrome(bgra):
    """Draw fixed top '세계' warm banner + red close X on a synthetic BGRA frame."""
    h, w = bgra.shape[:2]
    # Top '세계' banner with realistic variance (std >= 25, R >= 90, G >= 75, R - B >= 20)
    y0, y1 = int(0.038 * h), int(0.068 * h)
    x0, x1 = int(0.43 * w), int(0.57 * w)
    bgra[y0:y1, x0:x1, :3] = (75, 120, 150)
    bgra[y0 + 3 : y1 - 3, x0 + 10 : x1 - 10 : 3, :3] = (180, 215, 240)
    # Close X button
    cy0, cy1 = int(0.042 * h), int(0.068 * h)
    cx0, cx1 = int(0.618 * w), int(0.635 * w)
    bgra[cy0:cy1, cx0:cx1, :3] = (15, 20, 40)
    bgra[cy0 + 4 : cy1 - 4, cx0 + 4 : cx1 - 4, :3] = (30, 50, 210)


def test_dynamic_map_device_detection_and_resilient_recovery(tmp_path):
    import numpy as np
    from play_runtime.vision_atlas_mapping import build_atlas_observation_from_frame, load_atlas_ui_anchors
    from play_runtime import vision_session

    anc = load_atlas_ui_anchors()
    # Hideout frame with bright center character wings at (0.50, 0.45) AND real Map Device at (0.35, 0.46)
    bgra = np.full((694, 1280, 4), (25, 28, 45, 255), dtype=np.uint8)
    wx, wy = int(0.50 * 1280), int(0.45 * 694)
    bgra[wy - 14 : wy + 14, wx - 14 : wx + 14, :3] = (190, 240, 255)  # center character wings (must be masked!)
    ex, ey = int(0.35 * 1280), int(0.46 * 694)
    bgra[ey - 8 : ey + 8, ex - 8 : ex + 8, :3] = (180, 235, 250)  # real glowing map device emblem

    obs = build_atlas_observation_from_frame(bgra, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anc)
    assert obs.atlas_ui_open is False
    assert obs.map_device_point is not None
    assert abs(obs.map_device_point[0] - 0.35) < 0.03
    assert abs(obs.map_device_point[1] - 0.488) < 0.04

    # Controller waits at least await_ui_min_wait_sec (3.5s) for walking before counting retries, then recovers cleanly
    ctrl = AtlasMappingController(
        root=tmp_path,
        max_retries=3,
        max_recovery_cycles=4,
        recovery_cooldown_sec=2.0,
        await_ui_min_wait_sec=3.5,
    )
    assert vision_session._is_atlas_hub_controller_active(ctrl) is False  # IDLE
    goal = "아틀라스 매핑"
    d0 = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, map_device_point=(0.502, 0.123), now=1.0))
    assert d0.state == AtlasState.AWAITING_ATLAS_UI and d0.action == "click_map_device"
    # Active in hideout -> hub_explore_walk_recovery must yield!
    assert vision_session._is_atlas_hub_controller_active(ctrl) is True

    # During < 3.5s walk window (1.5..4.0), stays in AWAITING_ATLAS_UI without burning retries
    for dt in (1.5, 2.0, 2.5, 3.5, 4.0):
        d_walk = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=False, now=dt))
        assert d_walk.state == AtlasState.AWAITING_ATLAS_UI
        assert d_walk.blocked_reason == "awaiting_atlas_ui_walk"

    # After 3.5s walk window + 3 retries -> recovers back to FIND_MAP_DEVICE (NOT permanently STOPPED!)
    for dt in (4.6, 5.0, 5.4):
        d = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=False, now=dt))
    assert d.state == AtlasState.FIND_MAP_DEVICE
    # During cooldown, waits cleanly
    d_cool = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, map_device_point=(0.502, 0.123), now=6.0))
    assert d_cool.state == AtlasState.FIND_MAP_DEVICE and d_cool.blocked_reason == "map_device_recovery_cooldown"
    # After cooldown, clicks rotated fallback point instead of spamming (0.502, 0.123)
    d_retry = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, map_device_point=(0.502, 0.123), now=7.6))
    assert d_retry.state == AtlasState.AWAITING_ATLAS_UI
    assert d_retry.action == "click_map_device"
    assert d_retry.point != (0.502, 0.123)


def test_panned_atlas_top_chrome_and_dynamic_blue_nodes_and_waystone_panel():
    import numpy as np
    from play_runtime.vision_atlas_mapping import (
        build_atlas_observation_from_frame,
        is_point_in_equipped_danger_zone,
        load_atlas_ui_anchors,
    )

    anc = load_atlas_ui_anchors()
    h, w = 694, 1280
    # 1) Panned Atlas UI: top chrome open, blue node at arbitrary panned coordinates (0.22, 0.65)
    bgra = np.full((h, w, 4), (35, 30, 12, 255), dtype=np.uint8)
    _make_synthetic_atlas_top_chrome(bgra)
    bx, by = int(0.22 * w), int(0.65 * h)
    bgra[by - 6 : by + 6, bx - 6 : bx + 6, :3] = (235, 195, 70)

    obs_atlas = build_atlas_observation_from_frame(bgra, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anc)
    assert obs_atlas.atlas_ui_open is True
    assert obs_atlas.atlas_node_selected is False
    assert any(abs(n.x - 0.22) < 0.02 and abs(n.y - 0.65) < 0.02 for n in obs_atlas.atlas_nodes)

    # 2) Selected node panel + 12x5 inventory with '소지품창' header + 1 waystone at slot (0,0) + disabled gray '이동'
    panel = bgra.copy()
    # '소지품창' warm header banner + close X
    panel[int(0.068 * h) : int(0.100 * h), int(0.77 * w) : int(0.90 * w), :3] = (85, 130, 155)
    panel[int(0.072 * h) : int(0.096 * h), int(0.78 * w) : int(0.89 * w) : 3, :3] = (190, 220, 245)
    panel[int(0.070 * h) : int(0.098 * h), int(0.972 * w) : int(0.990 * w), :3] = (15, 20, 40)
    panel[int(0.075 * h) : int(0.093 * h), int(0.976 * w) : int(0.986 * w), :3] = (30, 50, 210)
    # Dark 12x5 inventory grid
    gx0, gy0, gx1, gy1 = anc["atlas_ui"]["inventory_panel"]["inventory_12x5_grid_bounds_norm"]
    panel[int(gy0 * h) : int(gy1 * h), int(gx0 * w) : int(gx1 * w), :3] = (6, 6, 6)
    # Place waystone in slot (0, 0)
    cw, ch = (gx1 - gx0) / 12.0, (gy1 - gy0) / 5.0
    s0x0, s0y0 = int((gx0 + 0.15 * cw) * w), int((gy0 + 0.15 * ch) * h)
    s0x1, s0y1 = int((gx0 + 0.85 * cw) * w), int((gy0 + 0.85 * ch) * h)
    panel[s0y0:s0y1, s0x0:s0x1, :3] = (60, 80, 95)
    panel[s0y0 + 3 : s0y1 - 3, s0x0 + 3 : s0x1 - 3 : 2, :3] = (190, 210, 230)
    # Dark empty primary waystone slot
    wx0, wy0, wx1, wy1 = anc["atlas_ui"]["waystone_device_2x2_bounds_norm"]
    panel[int(wy0 * h) : int(wy1 * h), int(wx0 * w) : int(wx1 * w), :3] = (7, 7, 8)
    # Disabled gray '이동' button (neutral gray, high contrast text, NOT warm gold)
    ax0, ay0, ax1, ay1 = anc["atlas_ui"]["activate_button_bounds_norm"]
    panel[int(ay0 * h) : int(ay1 * h), int(ax0 * w) : int(ax1 * w), :3] = (32, 33, 34)
    panel[int(ay0 * h) + 5 : int(ay1 * h) - 5, int(ax0 * w) + 12 : int(ax1 * w) - 12 : 3, :3] = (175, 175, 175)

    obs_panel = build_atlas_observation_from_frame(panel, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anc)
    assert obs_panel.atlas_ui_open is True
    assert obs_panel.atlas_node_selected is True
    assert obs_panel.waystone_inserted is False
    assert obs_panel.activate_button_enabled is False
    assert obs_panel.activate_button_point is None
    assert obs_panel.candidates == ()
    assert len(obs_panel.unidentified_slots) == 1
    assert not is_point_in_equipped_danger_zone(*obs_panel.unidentified_slots[0], anc)


def test_high_tier_locked_node_bypass_reclaims_waystone_and_picks_other_node(tmp_path):
    ctrl = AtlasMappingController(root=tmp_path)
    goal = "아틀라스 지도 매핑"
    n_locked = AtlasNodeCandidate(node_id="node_40_45", x=0.40, y=0.45, reachable=True, completed=False)
    n_alt = AtlasNodeCandidate(node_id="node_59_47", x=0.59, y=0.47, reachable=True, completed=False)
    ws = WaystoneCandidate("inventory", 0.697, 0.584, "1등급 경로석", "Waystone", tier=1)

    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, now=1.0))
    d1 = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_nodes=(n_locked, n_alt), now=2.0))
    assert d1.action == "select_atlas_node" and d1.point == (0.40, 0.45)

    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True, now=3.0))
    d_ins = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True, candidates=(ws,), now=4.0))
    assert d_ins.action == "insert_waystone"

    # Waystone inserted, but node requires Tier 6+ so activate button is DISABLED -> reclaim waystone first
    d_reclaim = ctrl.step(
        AtlasObservation(
            zone_kind="hideout",
            goal_text=goal,
            atlas_ui_open=True,
            atlas_node_selected=True,
            waystone_inserted=True,
            activate_button_enabled=False,
            now=5.0,
        )
    )
    assert d_reclaim.action == "reclaim_waystone"

    # After reclaim (waystone_inserted=False), close node panel and return to SELECT_ATLAS_NODE
    d_close = ctrl.step(
        AtlasObservation(
            zone_kind="hideout",
            goal_text=goal,
            atlas_ui_open=True,
            atlas_node_selected=True,
            waystone_inserted=False,
            activate_button_enabled=False,
            now=6.0,
        )
    )
    assert d_close.action == "close_node_panel"
    assert d_close.state == AtlasState.SELECT_ATLAS_NODE

    # Next tick selects the OTHER reachable blue node (n_locked is excluded!)
    d_next = ctrl.step(
        AtlasObservation(
            zone_kind="hideout",
            goal_text=goal,
            atlas_ui_open=True,
            atlas_node_selected=False,
            atlas_nodes=(n_locked, n_alt),
            now=7.0,
        )
    )
    assert d_next.action == "select_atlas_node"
    assert d_next.point == (0.59, 0.47)


def test_dispatch_atlas_click_strict_contract_mouse_curve_then_aimed_click(tmp_path):
    import threading
    from unittest.mock import patch
    from play_runtime import vision_session

    calls = []
    cur_pos = [0, 0]

    def fake_worker(action, params):
        calls.append((action, dict(params)))
        if action == "mouse_curve":
            cur_pos[0], cur_pos[1] = params["x"], params["y"]
        return {"ok": True}

    lost = threading.Event()
    diag = vision_session._SessionDiag(tmp_path, preview=False, practice=True)
    with patch.object(vision_session, "_hands_off", return_value=None), patch.object(
        vision_session, "_cursor_position", side_effect=lambda: (cur_pos[0], cur_pos[1])
    ):
        res = vision_session._dispatch_atlas_click(fake_worker, lost, 1118.4, 200.6, button="left", duration=55)
        diag.record_input("mouse_curve", duration_ms=55)
        diag.record_input("click", duration_ms=40)
        diag.record_atlas_click_result(action="click_map_device", x=1118, y=201, ok=True, reason="ok")

    assert res == {"ok": True}
    assert len(calls) == 2
    assert calls[0] == ("mouse_curve", {"x": 1118, "y": 201, "duration": 55})
    assert calls[1] == ("click", {"button": "left", "x": 1118, "y": 201, "aimed": True, "holdMs": 40})

    # Real _SessionDiag: atlas_last_error & last_click_result MUST survive subsequent record_atlas() calls,
    # and drop token 'atlas_click_exc' must NOT be masked as 'redacted'!
    diag.record_drop("atlas_click_exc")
    diag.record_atlas_error("cursor_mismatch: test")
    diag.record_atlas({"state": "awaiting_atlas_ui", "cycle_id": 1})
    with diag._lock:
        payload = diag._build_status_payload_locked()
    assert payload["inputs"]["actions"]["mouse_curve"] == 1
    assert payload["inputs"]["actions"]["click"] == 1
    assert payload["inputs"]["drops"].get("atlas_click_exc") == 1
    assert "redacted" not in payload["inputs"]["drops"]
    assert payload["atlas_mapping"]["atlas_last_error"] == "cursor_mismatch: test"
    assert payload["atlas_mapping"]["last_click_result"] == {
        "action": "click_map_device",
        "x": 1118,
        "y": 201,
        "ok": True,
        "reason": "ok",
    }

    # Verify hideout PPO/walk yield when Atlas controller is active
    ctrl = AtlasMappingController(root=tmp_path)
    assert vision_session._should_yield_to_atlas_hub("hideout", ctrl) is False
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text="아틀라스 매핑", map_device_point=(0.35, 0.49), now=1.0))
    assert vision_session._should_yield_to_atlas_hub("hideout", ctrl) is True
    assert vision_session._should_yield_to_atlas_hub("field", ctrl) is False


def test_atlas_worker_heartbeats_updates_both_status_and_stream_files(tmp_path):
    import threading
    from types import SimpleNamespace
    from play_runtime import vision_session

    status_file = tmp_path / "reflex_bot_status.json"
    stream_file = tmp_path / "continuous_stream_status.json"

    def write_json_safe(path, data):
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return True

    fake_bot = SimpleNamespace(
        STATUS_FILE=status_file,
        STREAM_STATUS_FILE=stream_file,
        write_json_safe=write_json_safe,
    )
    cancel = threading.Event()
    sample = {"pid": 1234, "running": True, "mode": "vision", "frameId": 42}
    ts = vision_session._write_atlas_worker_heartbeats(
        fake_bot,
        sample,
        cancel,
        stop_label="정지",
        mode_label="연습",
        now=1700000123.5,
    )
    assert ts == 1700000123.5
    s_data = json.loads(status_file.read_text(encoding="utf-8"))
    st_data = json.loads(stream_file.read_text(encoding="utf-8"))
    assert s_data["updatedAt"] == 1700000123.5 and s_data["running"] is True
    assert st_data["ts"] == 1700000123.5 and st_data["frameId"] == 42


def test_atlas_scene_log_keeps_hideout_and_allows_panel_while_blocking_chat_death(tmp_path):
    from types import SimpleNamespace
    from play_runtime import vision_session

    # 1) [SCENE] Set Source [아틀라스] / [Atlas] must be treated as non-area scene, keeping hideout
    assert vision_session._ZONE_NON_AREA_RE.match("아틀라스") is not None
    assert vision_session._ZONE_NON_AREA_RE.match("Atlas") is not None
    assert vision_session._ZONE_NON_AREA_RE.match("엔드게임") is not None

    # 2) While Atlas controller is active in hideout, '메뉴 또는 패널' passes, but chat/death remain hard-blocked
    ctrl = AtlasMappingController(root=tmp_path)
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text="아틀라스 매핑", map_device_point=(0.35, 0.49), now=1.0))

    class FakeEnd(Exception):
        def __init__(self, msg, detail=""):
            super().__init__(msg)
            self.detail = detail

    panel_exc = FakeEnd("unsafe_screen", detail="메뉴 또는 패널")
    chat_exc = FakeEnd("unsafe_screen", detail="채팅 입력창")
    death_exc = FakeEnd("unsafe_screen", detail="사망 화면")

    assert vision_session._should_allow_atlas_panel_unsafe_screen(panel_exc, zone_kind="hideout", atlas_controller=ctrl) is True
    assert vision_session._should_allow_atlas_panel_unsafe_screen(chat_exc, zone_kind="hideout", atlas_controller=ctrl) is False
    assert vision_session._should_allow_atlas_panel_unsafe_screen(death_exc, zone_kind="hideout", atlas_controller=ctrl) is False
    assert vision_session._should_allow_atlas_panel_unsafe_screen(panel_exc, zone_kind="field", atlas_controller=ctrl) is False


def test_client_frame_960x576_atlas_top_chrome_and_y_offset_detection():
    import numpy as np
    from play_runtime.vision_atlas_mapping import (
        _to_client_y,
        build_atlas_observation_from_frame,
        is_point_in_equipped_danger_zone,
        load_atlas_ui_anchors,
    )

    anc = load_atlas_ui_anchors()
    h, w = 576, 960
    bgra = np.full((h, w, 4), (35, 30, 12, 255), dtype=np.uint8)
    # Client-frame top '세계' banner (y: 0.012..0.044) + close X (y: 0.015..0.038)
    y0, y1 = int(0.012 * h), int(0.044 * h)
    x0, x1 = int(0.43 * w), int(0.57 * w)
    bgra[y0:y1, x0:x1, :3] = (75, 115, 145)
    bgra[y0 + 2 : y1 - 2, x0 + 8 : x1 - 8 : 3, :3] = (180, 215, 240)
    cy0, cy1 = int(0.015 * h), int(0.038 * h)
    cx0, cx1 = int(0.618 * w), int(0.635 * w)
    bgra[cy0:cy1, cx0:cx1, :3] = (15, 20, 40)
    bgra[cy0 + 2 : cy1 - 2, cx0 + 2 : cx1 - 2, :3] = (30, 50, 210)
    # Blue reachable node
    bx, by = int(0.28 * w), int(0.52 * h)
    bgra[by - 5 : by + 5, bx - 5 : bx + 5, :3] = (235, 195, 70)

    # Client-shifted '소지품창' header + close X
    ihy0, ihy1 = _to_client_y(0.068), _to_client_y(0.100)
    ixy0, ixy1 = _to_client_y(0.070), _to_client_y(0.098)
    bgra[int(ihy0 * h) : int(ihy1 * h), int(0.77 * w) : int(0.90 * w), :3] = (85, 130, 155)
    bgra[int(ihy0 * h) + 2 : int(ihy1 * h) - 2, int(0.78 * w) : int(0.89 * w) : 3, :3] = (190, 220, 245)
    bgra[int(ixy0 * h) : int(ixy1 * h), int(0.972 * w) : int(0.990 * w), :3] = (15, 20, 40)
    bgra[int(ixy0 * h) + 2 : int(ixy1 * h) - 2, int(0.976 * w) : int(0.986 * w), :3] = (30, 50, 210)
    # Client-shifted 12x5 inventory + waystone at slot (0,0) + dark empty primary slot + disabled gray '이동'
    gx0, gy0, gx1, gy1 = anc["atlas_ui"]["inventory_panel"]["inventory_12x5_grid_bounds_norm"]
    gy0, gy1 = _to_client_y(gy0), _to_client_y(gy1)
    bgra[int(gy0 * h) : int(gy1 * h), int(gx0 * w) : int(gx1 * w), :3] = (6, 6, 6)
    cw, ch = (gx1 - gx0) / 12.0, (gy1 - gy0) / 5.0
    s0x0, s0y0 = int((gx0 + 0.15 * cw) * w), int((gy0 + 0.15 * ch) * h)
    s0x1, s0y1 = int((gx0 + 0.85 * cw) * w), int((gy0 + 0.85 * ch) * h)
    bgra[s0y0:s0y1, s0x0:s0x1, :3] = (60, 80, 95)
    bgra[s0y0 + 2 : s0y1 - 2, s0x0 + 2 : s0x1 - 2 : 2, :3] = (190, 210, 230)

    wx0, wy0, wx1, wy1 = anc["atlas_ui"]["waystone_device_2x2_bounds_norm"]
    wy0, wy1 = _to_client_y(wy0), _to_client_y(wy1)
    bgra[int(wy0 * h) : int(wy1 * h), int(wx0 * w) : int(wx1 * w), :3] = (7, 7, 8)

    ax0, ay0, ax1, ay1 = anc["atlas_ui"]["activate_button_bounds_norm"]
    ay0, ay1 = _to_client_y(ay0), _to_client_y(ay1)
    bgra[int(ay0 * h) : int(ay1 * h), int(ax0 * w) : int(ax1 * w), :3] = (32, 33, 34)
    bgra[int(ay0 * h) + 3 : int(ay1 * h) - 3, int(ax0 * w) + 8 : int(ax1 * w) - 8 : 3, :3] = (175, 175, 175)

    obs = build_atlas_observation_from_frame(bgra, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anc)
    assert obs.atlas_ui_open is True
    assert obs.atlas_node_selected is True
    assert obs.waystone_inserted is False
    assert obs.activate_button_enabled is False
    assert len(obs.atlas_nodes) >= 1
    assert obs.candidates == ()
    assert len(obs.unidentified_slots) == 1
    assert not is_point_in_equipped_danger_zone(*obs.unidentified_slots[0], anc)


def test_dark_ocean_background_no_false_panel_or_inventory_and_open_inventory_ctrl_click(tmp_path):
    import numpy as np
    import threading
    from unittest.mock import patch
    from play_runtime import vision_session
    from play_runtime.vision_atlas_mapping import (
        build_atlas_observation_from_frame,
        load_atlas_ui_anchors,
    )

    anc = load_atlas_ui_anchors()
    h, w = 576, 960
    # Dark ocean Atlas background (no '이동' button, no '소지품창' header), with bright cliff artifact in bottom-right
    bgra = np.full((h, w, 4), (10, 10, 8, 255), dtype=np.uint8)
    y0, y1 = int(0.012 * h), int(0.044 * h)
    bgra[y0:y1, int(0.43 * w) : int(0.57 * w), :3] = (75, 115, 145)
    bgra[y0 + 2 : y1 - 2, int(0.44 * w) : int(0.56 * w) : 3, :3] = (180, 215, 240)
    bgra[int(0.015 * h) : int(0.038 * h), int(0.618 * w) : int(0.635 * w), :3] = (15, 20, 40)
    bgra[int(0.019 * h) : int(0.034 * h), int(0.622 * w) : int(0.631 * w), :3] = (30, 50, 210)
    # Bright map icon inside 2x2 slot area and cliff in bottom-right inventory area
    bgra[int(0.52 * h) : int(0.56 * h), int(0.40 * w) : int(0.43 * w), :3] = (170, 170, 170)
    bgra[int(0.74 * h) : int(0.78 * h), int(0.93 * w) : int(0.96 * w), :3] = (180, 180, 180)

    obs = build_atlas_observation_from_frame(bgra, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anc)
    assert obs.atlas_ui_open is True
    assert obs.atlas_node_selected is False
    assert obs.waystone_inserted is False
    assert obs.inventory_open is False
    assert obs.candidates == ()

    # Controller in SELECT_WAYSTONE with closed inventory -> emits 'open_inventory' (I key)
    ctrl = AtlasMappingController(root=tmp_path)
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text="아틀라스 매핑", atlas_ui_open=True, now=1.0))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text="아틀라스 매핑", atlas_ui_open=True, atlas_node_selected=True, now=2.0))
    dec = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text="아틀라스 매핑", atlas_ui_open=True, atlas_node_selected=True, inventory_open=False, candidates=(), now=3.0))
    assert dec.action == "open_inventory"

    # Ctrl+Click dispatch for insert_waystone passes strict _dispatch validation
    calls = []
    pos = [0, 0]

    def fake_worker(action, params):
        calls.append((action, dict(params)))
        if action == "mouse_curve":
            pos[0], pos[1] = params["x"], params["y"]
        return {"ok": True}

    with patch.object(vision_session, "_hands_off", return_value=None), patch.object(
        vision_session, "_cursor_position", side_effect=lambda: (pos[0], pos[1])
    ):
        res = vision_session._dispatch_atlas_click(fake_worker, threading.Event(), 800, 400, ctrl=True)
    assert res == {"ok": True}
    assert calls[1] == ("click", {"button": "left", "x": 800, "y": 400, "aimed": True, "holdMs": 40, "ctrl": True})


def test_blue_pin_saturation_excludes_snow_mountain_and_cycles_unreactive_nodes(tmp_path):
    import numpy as np
    from play_runtime.vision_atlas_mapping import build_atlas_observation_from_frame, load_atlas_ui_anchors

    anc = load_atlas_ui_anchors()
    h, w = 576, 960
    bgra = np.full((h, w, 4), (25, 22, 12, 255), dtype=np.uint8)
    # Client top chrome
    y0, y1 = int(0.012 * h), int(0.044 * h)
    bgra[y0:y1, int(0.43 * w) : int(0.57 * w), :3] = (75, 115, 145)
    bgra[y0 + 2 : y1 - 2, int(0.44 * w) : int(0.56 * w) : 3, :3] = (180, 215, 240)
    bgra[int(0.015 * h) : int(0.038 * h), int(0.618 * w) : int(0.635 * w), :3] = (15, 20, 40)
    bgra[int(0.019 * h) : int(0.034 * h), int(0.622 * w) : int(0.631 * w), :3] = (30, 50, 210)

    # 1) Pale white snow mountain near center (0.55, 0.36): BGR=(199, 180, 163), b-r=36 -> MUST be excluded!
    sx, sy = int(0.55 * w), int(0.36 * h)
    bgra[sy - 6 : sy + 6, sx - 6 : sx + 6, :3] = (199, 180, 163)
    # 2) True glowing blue pin at (0.43, 0.33): BGR=(165, 120, 88), b-r=77 -> MUST be #1!
    px, py = int(0.43 * w), int(0.33 * h)
    bgra[py - 5 : py + 5, px - 5 : px + 5, :3] = (165, 120, 88)

    obs = build_atlas_observation_from_frame(bgra, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anc)
    assert obs.atlas_ui_open is True
    assert len(obs.atlas_nodes) == 1
    assert abs(obs.atlas_nodes[0].x - 0.43) < 0.02 and abs(obs.atlas_nodes[0].y - 0.33) < 0.02

    # Multi-candidate cycling: after 2 clicks on n1 with 0.7s cooldown and no panel, excludes n1 and clicks n2
    ctrl = AtlasMappingController(root=tmp_path, node_click_cooldown_sec=0.7)
    n1 = AtlasNodeCandidate("n1", 0.43, 0.33, reachable=True, completed=False)
    n2 = AtlasNodeCandidate("n2", 0.59, 0.47, reachable=True, completed=False)
    goal = "아틀라스 매핑"
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, now=1.0))

    d1 = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_nodes=(n1, n2), now=2.0))
    assert d1.action == "select_atlas_node" and d1.point == (0.43, 0.33)
    # Within 0.7s cooldown -> waits cleanly without spamming
    d_cool = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_nodes=(n1, n2), now=2.3))
    assert d_cool.action is None and d_cool.blocked_reason == "awaiting_node_panel_cooldown"
    # 2nd click on n1 after cooldown
    d2 = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_nodes=(n1, n2), now=2.8))
    assert d2.action == "select_atlas_node" and d2.point == (0.43, 0.33)
    # After 2nd unreactive click + cooldown -> n1 is excluded, automatically cycles to n2!
    d3 = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_nodes=(n1, n2), now=3.6))
    assert d3.action == "select_atlas_node" and d3.point == (0.59, 0.47)


def test_atlas_nodes_fade_in_wait_and_center_pin_priority(tmp_path):
    import numpy as np
    from play_runtime.vision_atlas_mapping import build_atlas_observation_from_frame, load_atlas_ui_anchors

    anc = load_atlas_ui_anchors()
    h, w = 576, 960
    bgra = np.full((h, w, 4), (25, 22, 12, 255), dtype=np.uint8)
    y0, y1 = int(0.012 * h), int(0.044 * h)
    bgra[y0:y1, int(0.43 * w) : int(0.57 * w), :3] = (75, 115, 145)
    bgra[y0 + 2 : y1 - 2, int(0.44 * w) : int(0.56 * w) : 3, :3] = (180, 215, 240)
    bgra[int(0.015 * h) : int(0.038 * h), int(0.618 * w) : int(0.635 * w), :3] = (15, 20, 40)
    bgra[int(0.019 * h) : int(0.034 * h), int(0.622 * w) : int(0.631 * w), :3] = (30, 50, 210)
    # Corner blue pin (0.24, 0.22) vs center-nearby blue pin (0.43, 0.33) with similar saturation
    cx1, cy1 = int(0.24 * w), int(0.22 * h)
    bgra[cy1 - 5 : cy1 + 5, cx1 - 5 : cx1 + 5, :3] = (180, 130, 90)
    cx2, cy2 = int(0.43 * w), int(0.33 * h)
    bgra[cy2 - 5 : cy2 + 5, cx2 - 5 : cx2 + 5, :3] = (170, 125, 90)

    obs = build_atlas_observation_from_frame(bgra, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anc)
    assert len(obs.atlas_nodes) == 2
    assert abs(obs.atlas_nodes[0].x - 0.43) < 0.02  # center-nearby pin ranks #1 over corner pin!

    # Fade-in grace window (< 2.5s): 5 empty ticks must NOT stop the controller, then picks pin once visible
    ctrl = AtlasMappingController(root=tmp_path, max_retries=3)
    goal = "아틀라스 매핑"
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, now=1.0))
    for dt in (1.2, 1.4, 1.6, 2.0, 2.4):
        d = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_nodes=(), now=dt))
        assert d.state == AtlasState.SELECT_ATLAS_NODE
        assert d.blocked_reason == "awaiting_atlas_nodes_fade"
    d_ok = ctrl.step(
        AtlasObservation(
            zone_kind="hideout",
            goal_text=goal,
            atlas_ui_open=True,
            atlas_nodes=obs.atlas_nodes,
            now=2.6,
        )
    )
    assert d_ok.action == "select_atlas_node"
    assert abs(d_ok.point[0] - 0.43) < 0.02


def test_waystone_failed_slot_excluded_and_cycles_to_next_inventory_slot(tmp_path):
    ctrl = AtlasMappingController(root=tmp_path, waystone_click_cooldown_sec=0.8)
    goal = "아틀라스 매핑"
    r0c0_orb = WaystoneCandidate("inventory", 0.697, 0.584, "경로석 웨이스트스톤", "Waystone", tier=1)
    r0c1_ws = WaystoneCandidate("inventory", 0.722, 0.584, "경로석 웨이스트스톤", "Waystone", tier=1)

    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, now=1.0))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True, now=2.0))

    # 1st attempt clicks r0c0 (non-waystone orb)
    d1 = ctrl.step(
        AtlasObservation(
            zone_kind="hideout",
            goal_text=goal,
            atlas_ui_open=True,
            atlas_node_selected=True,
            candidates=(r0c0_orb, r0c1_ws),
            now=3.0,
        )
    )
    assert d1.action == "insert_waystone" and d1.point == (0.697, 0.584)

    # Within 0.8s cooldown -> waits cleanly without spamming
    d_cool = ctrl.step(
        AtlasObservation(
            zone_kind="hideout",
            goal_text=goal,
            atlas_ui_open=True,
            atlas_node_selected=True,
            candidates=(r0c0_orb, r0c1_ws),
            now=3.4,
        )
    )
    assert d_cool.action is None and d_cool.blocked_reason == "awaiting_waystone_insert_cooldown"

    # 2nd attempt on r0c0 -> still not inserted -> excludes r0c0!
    d2 = ctrl.step(
        AtlasObservation(
            zone_kind="hideout",
            goal_text=goal,
            atlas_ui_open=True,
            atlas_node_selected=True,
            candidates=(r0c0_orb, r0c1_ws),
            now=3.9,
        )
    )
    assert d2.action == "insert_waystone" and d2.point == (0.697, 0.584)

    # Next attempt after cooldown automatically cycles to r0c1 (real waystone)!
    d3 = ctrl.step(
        AtlasObservation(
            zone_kind="hideout",
            goal_text=goal,
            atlas_ui_open=True,
            atlas_node_selected=True,
            candidates=(r0c0_orb, r0c1_ws),
            now=4.8,
        )
    )
    assert d3.action == "insert_waystone" and d3.point == (0.722, 0.584)

    # Waystone inserted -> advances to ACTIVATE_MAP!
    d4 = ctrl.step(
        AtlasObservation(
            zone_kind="hideout",
            goal_text=goal,
            atlas_ui_open=True,
            atlas_node_selected=True,
            waystone_inserted=True,
            now=5.2,
        )
    )
    assert d4.state == AtlasState.ACTIVATE_MAP


def test_excluded_waystone_slots_reset_when_bypassing_locked_node_to_next_node(tmp_path):
    ctrl = AtlasMappingController(root=tmp_path, node_click_cooldown_sec=0.5, waystone_click_cooldown_sec=0.5)
    goal = "아틀라스 매핑"
    n_locked = AtlasNodeCandidate("node_locked", 0.40, 0.45, reachable=True, completed=False)
    n_normal = AtlasNodeCandidate("node_normal", 0.59, 0.47, reachable=True, completed=False)
    ws_t1 = WaystoneCandidate("inventory", 0.697, 0.584, "1등급 경로석", "Waystone", tier=1)

    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, now=1.0))
    # Select locked T6+ node (takes 2 clicks so node_locked is in _excluded_node_ids, then opens)
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_nodes=(n_locked, n_normal), now=2.0))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_nodes=(n_locked, n_normal), now=2.6))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True, now=3.0))

    # On locked T6+ node: ws_t1 fails 2x (added to _excluded_waystone_ids), then close_node_panel bypass triggers
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True, activate_button_enabled=True, candidates=(ws_t1,), now=3.5))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True, activate_button_enabled=True, candidates=(ws_t1,), now=4.1))
    d_close = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True, activate_button_enabled=False, candidates=(ws_t1,), now=4.7))
    assert d_close.action == "close_node_panel"
    assert d_close.state == AtlasState.SELECT_ATLAS_NODE

    # Select next normal node -> _excluded_waystone_ids MUST be cleared so ws_t1 is retried immediately!
    d_sel = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_nodes=(n_locked, n_normal), now=5.5))
    assert d_sel.action == "select_atlas_node" and d_sel.point == (0.59, 0.47)
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True, now=6.0))
    d_retry = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True, candidates=(ws_t1,), now=6.6))
    assert d_retry.action == "insert_waystone" and d_retry.point == (0.697, 0.584)


def test_close_node_panel_uses_client_y_and_excludes_nearby_jittered_node(tmp_path):
    from play_runtime.vision_atlas_mapping import _to_client_y

    ctrl = AtlasMappingController(root=tmp_path, node_click_cooldown_sec=0.5)
    goal = "아틀라스 매핑"
    n_t6 = AtlasNodeCandidate("node_54_40", 0.545, 0.402, reachable=True, completed=False)
    # 1~2px jittered ID/coords of the exact same T6+ node (distance ~0.008 <= 0.035)
    n_t6_jittered = AtlasNodeCandidate("node_55_41", 0.551, 0.408, reachable=True, completed=False)
    n_other = AtlasNodeCandidate("node_43_33", 0.432, 0.331, reachable=True, completed=False)

    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, now=1.0))
    d_sel = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_nodes=(n_t6, n_other), now=2.0))
    assert d_sel.action == "select_atlas_node" and d_sel.point == (0.545, 0.402)
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True, now=2.5))

    # Waystone inserted on T6+ node -> activate disabled -> reclaim_waystone (client Y)
    d_rec = ctrl.step(
        AtlasObservation(
            zone_kind="hideout",
            goal_text=goal,
            atlas_ui_open=True,
            atlas_node_selected=True,
            waystone_inserted=True,
            activate_button_enabled=False,
            now=3.0,
        )
    )
    assert d_rec.action == "reclaim_waystone"
    assert d_rec.point == (0.415, round(_to_client_y(0.549), 4))

    # After reclaim -> close_node_panel uses calibrated client X/Y (0.5487, 0.3625)
    d_close = ctrl.step(
        AtlasObservation(
            zone_kind="hideout",
            goal_text=goal,
            atlas_ui_open=True,
            atlas_node_selected=True,
            waystone_inserted=False,
            activate_button_enabled=False,
            now=3.5,
        )
    )
    assert d_close.action == "close_node_panel"
    assert d_close.point == (0.5487, round(_to_client_y(0.371), 4))
    assert d_close.state == AtlasState.SELECT_ATLAS_NODE

    # Next selection sees jittered ID of same T6+ node + another reachable node -> MUST skip jittered T6+ node!
    d_next = ctrl.step(
        AtlasObservation(
            zone_kind="hideout",
            goal_text=goal,
            atlas_ui_open=True,
            atlas_nodes=(n_t6_jittered, n_other),
            now=4.2,
        )
    )
    assert d_next.action == "select_atlas_node"
    assert d_next.point == (0.432, 0.331)


def test_static_atlas_frozen_world_allowed_only_while_active_and_safe(tmp_path):
    from types import SimpleNamespace
    from play_runtime import vision_session
    from play_runtime.vision_liveness import LivenessState

    ctrl = AtlasMappingController(root=tmp_path)
    snap_frozen = SimpleNamespace(
        state=LivenessState.FROZEN_SCREEN,
        reason_code="frozen_world",
        safe_for_window_calls=True,
    )
    snap_hung = SimpleNamespace(
        state=LivenessState.FROZEN_SCREEN,
        reason_code="game_hung",
        safe_for_window_calls=False,
    )

    # IDLE controller must NOT bypass frozen_world
    assert vision_session._should_allow_atlas_static_frozen_screen(snap_frozen, ctrl) is False

    # Active controller in Atlas UI allows frozen_world reset, but NEVER allows game_hung
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text="아틀라스 매핑", atlas_ui_open=True, now=1.0))
    assert vision_session._should_allow_atlas_static_frozen_screen(snap_frozen, ctrl) is True
    assert vision_session._should_allow_atlas_static_frozen_screen(snap_hung, ctrl) is False


def test_select_waystone_returns_to_node_select_when_panel_not_open(tmp_path):
    ctrl = AtlasMappingController(root=tmp_path, node_click_cooldown_sec=0.5, waystone_click_cooldown_sec=0.5)
    goal = "아틀라스 매핑"
    n1 = AtlasNodeCandidate("node_1", 0.24, 0.22, reachable=True, completed=False)
    n2 = AtlasNodeCandidate("node_2", 0.43, 0.33, reachable=True, completed=False)
    ws = WaystoneCandidate("inventory", 0.697, 0.584, "1등급 경로석", "Waystone", tier=1)

    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, now=1.0))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_nodes=(n1, n2), now=2.0))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True, now=2.5))
    assert ctrl.state == AtlasState.SELECT_WAYSTONE

    # Panel closed / not actually open: 1st tick waits grace without wasting Ctrl+Click, 2nd tick returns to SELECT_ATLAS_NODE & excludes n1
    d1 = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=False, atlas_nodes=(n1, n2), candidates=(ws,), now=3.0))
    assert d1.action is None and d1.blocked_reason == "awaiting_node_panel_open"
    d2 = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=False, atlas_nodes=(n1, n2), candidates=(ws,), now=3.2))
    assert d2.action is None and d2.state == AtlasState.SELECT_ATLAS_NODE and d2.blocked_reason == "node_panel_not_open_reselect"

    # Next tick immediately picks n2 (n1 excluded!)
    d3 = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_nodes=(n1, n2), now=3.8))
    assert d3.action == "select_atlas_node" and d3.point == (0.43, 0.33)


def test_waystone_candidates_exhausted_switches_to_next_blue_node_instead_of_stopping(tmp_path):
    ctrl = AtlasMappingController(root=tmp_path, node_click_cooldown_sec=0.5, waystone_click_cooldown_sec=0.5)
    goal = "아틀라스 매핑"
    n1 = AtlasNodeCandidate("node_bad", 0.54, 0.40, reachable=True, completed=False)
    n2 = AtlasNodeCandidate("node_good", 0.43, 0.33, reachable=True, completed=False)
    r0c0 = WaystoneCandidate("inventory", 0.697, 0.584, "1등급 경로석", "Waystone", tier=1)
    r1c0 = WaystoneCandidate("inventory", 0.697, 0.630, "1등급 경로석", "Waystone", tier=1)

    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, now=1.0))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_nodes=(n1, n2), now=2.0))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True, now=2.5))

    # Exhaust both inventory slots on n1 (2 attempts each)
    t = 3.0
    for _ in range(4):
        d = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True, atlas_nodes=(n1, n2), candidates=(r0c0, r1c0), now=t))
        assert d.action == "insert_waystone"
        t += 0.6

    # Next tick: remaining_cands is empty -> MUST close panel, exclude n1, clear excluded waystones, and switch to SELECT_ATLAS_NODE (NOT stopped!)
    d_switch = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True, atlas_nodes=(n1, n2), candidates=(r0c0, r1c0), now=t))
    assert d_switch.state == AtlasState.SELECT_ATLAS_NODE
    assert d_switch.action == "close_node_panel"
    assert d_switch.blocked_reason == "waystone_candidates_exhausted_next_node"

    # Immediately selects n2 and retries r0c0 on n2!
    d_n2 = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_nodes=(n1, n2), now=t + 0.6))
    assert d_n2.action == "select_atlas_node" and d_n2.point == (0.43, 0.33)
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True, now=t + 1.0))
    d_retry = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True, candidates=(r0c0, r1c0), now=t + 1.6))
    assert d_retry.action == "insert_waystone" and d_retry.point == (0.697, 0.584)


def test_dynamic_node_panel_detects_upper_daegwangjang_lower_rocky_and_rejects_empty_atlas(tmp_path):
    import numpy as np
    from play_runtime.vision_atlas_mapping import _to_client_y, build_atlas_observation_from_frame, load_atlas_ui_anchors

    anc = load_atlas_ui_anchors()
    h, w = 576, 960

    def _base_client_atlas_frame():
        # Ocean blue background (BGR: B=42, G=36, R=18)
        bgra = np.full((h, w, 4), (42, 36, 18, 255), dtype=np.uint8)
        # Client top chrome ('세계' banner + close X)
        y0, y1 = int(0.012 * h), int(0.044 * h)
        bgra[y0:y1, int(0.43 * w) : int(0.57 * w), :3] = (75, 115, 145)
        bgra[y0 + 2 : y1 - 2, int(0.44 * w) : int(0.56 * w) : 3, :3] = (180, 215, 240)
        bgra[int(0.015 * h) : int(0.038 * h), int(0.618 * w) : int(0.635 * w), :3] = (15, 20, 40)
        bgra[int(0.019 * h) : int(0.034 * h), int(0.622 * w) : int(0.631 * w), :3] = (30, 50, 210)
        return bgra

    # 1) Upper floating panel (Daegwangjang style, dy=-0.072) with warm-gold active '이동' button + inserted waystone
    f_upper = _base_client_atlas_frame()
    dy = -0.072
    wy0, wy1 = _to_client_y(0.520) + dy, _to_client_y(0.638) + dy
    ay0, ay1 = _to_client_y(0.678) + dy, _to_client_y(0.712) + dy
    # Dark neutral card backdrop (including left/right wings)
    f_upper[int(wy0 * h) : int(wy1 * h), int(0.325 * w) : int(0.538 * w), :3] = (16, 16, 16)
    # Inserted bright waystone in primary 2x2 top-left slot
    f_upper[int((wy0 + 0.01) * h) : int((wy0 + 0.05) * h), int(0.402 * w) : int(0.428 * w), :3] = (85, 125, 175)
    f_upper[int((wy0 + 0.015) * h) : int((wy0 + 0.045) * h) : 2, int(0.405 * w) : int(0.425 * w) : 2, :3] = (15, 20, 25)
    # Warm-gold active '이동' button around y ≈ 0.625
    f_upper[int(ay0 * h) : int(ay1 * h), int(0.402 * w) : int(0.462 * w), :3] = (45, 115, 165)

    obs_up = build_atlas_observation_from_frame(f_upper, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anc, now=3.0)
    assert obs_up.atlas_ui_open is True
    assert obs_up.atlas_node_selected is True
    assert obs_up.waystone_inserted is True
    assert obs_up.activate_button_enabled is True
    assert obs_up.activate_button_point is not None
    assert abs(obs_up.activate_button_point[1] - (_to_client_y(0.695) + dy)) < 0.015
    assert obs_up.waystone_slot_point is not None and abs(obs_up.waystone_slot_point[1] - (_to_client_y(0.549) + dy)) < 0.015
    assert obs_up.node_panel_close_point is not None and abs(obs_up.node_panel_close_point[1] - (_to_client_y(0.373) + dy)) < 0.015

    # Controller ACTIVATE_MAP uses the dynamic activate_button_point directly
    ctrl = AtlasMappingController(root=tmp_path)
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text="아틀라스 매핑", atlas_ui_open=True, now=1.0))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text="아틀라스 매핑", atlas_ui_open=True, atlas_node_selected=True, now=2.0))
    ctrl.step(obs_up)
    d_act = ctrl.step(obs_up)
    assert d_act.action == "click_activate" and d_act.point == obs_up.activate_button_point

    # 2) Lower panel (Rocky T6+ style, dy=0.0) with empty dark slot + disabled gray '이동' button
    f_low = _base_client_atlas_frame()
    lwy0, lwy1 = _to_client_y(0.520), _to_client_y(0.638)
    lay0, lay1 = _to_client_y(0.678), _to_client_y(0.712)
    f_low[int(lwy0 * h) : int(lwy1 * h), int(0.325 * w) : int(0.538 * w), :3] = (14, 14, 14)
    f_low[int(lwy0 * h) : int((lwy0 + 0.055) * h), int(0.399 * w) : int(0.432 * w), :3] = (8, 8, 8)
    f_low[int(lay0 * h) : int(lay1 * h), int(0.402 * w) : int(0.462 * w), :3] = (40, 40, 40)
    f_low[int((lay0 + 0.008) * h) : int((lay1 - 0.008) * h) : 2, int(0.415 * w) : int(0.450 * w) : 2, :3] = (165, 165, 165)

    obs_low = build_atlas_observation_from_frame(f_low, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anc)
    assert obs_low.atlas_ui_open is True
    assert obs_low.atlas_node_selected is True
    assert obs_low.waystone_inserted is False
    assert obs_low.activate_button_enabled is False

    # 3) Empty Atlas frame with bright ocean/island terrain (no dark neutral panel card) -> MUST NOT false-positive!
    f_empty = _base_client_atlas_frame()
    f_empty[int(0.40 * h) : int(0.72 * h), int(0.35 * w) : int(0.52 * w), :3] = (70, 62, 35)
    f_empty[int(0.61 * h) : int(0.64 * h), int(0.41 * w) : int(0.45 * w) : 2, :3] = (150, 140, 120)
    obs_em = build_atlas_observation_from_frame(f_empty, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anc)
    assert obs_em.atlas_ui_open is True
    assert obs_em.atlas_node_selected is False
    assert obs_em.waystone_inserted is False


def test_close_node_panel_prevents_ping_pong_and_falls_back_to_direct_next_node(tmp_path):
    ctrl = AtlasMappingController(root=tmp_path, node_click_cooldown_sec=0.5)
    goal = "아틀라스 매핑"
    n_t6 = AtlasNodeCandidate("node_t6", 0.545, 0.402, reachable=True, completed=False)
    n_next = AtlasNodeCandidate("node_next", 0.432, 0.331, reachable=True, completed=False)

    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, now=1.0))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_nodes=(n_t6, n_next), now=2.0))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True, now=2.5))
    # Reclaim waystone on T6+ node -> excludes n_t6
    d_rec = ctrl.step(
        AtlasObservation(
            zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True,
            waystone_inserted=True, activate_button_enabled=False, now=3.0,
        )
    )
    assert d_rec.action == "reclaim_waystone"
    # 1st close_node_panel click -> enters SELECT_ATLAS_NODE with 0.6s grace
    d_c1 = ctrl.step(
        AtlasObservation(
            zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True,
            waystone_inserted=False, activate_button_enabled=False, atlas_nodes=(n_t6, n_next), now=3.5,
        )
    )
    assert d_c1.action == "close_node_panel" and d_c1.state == AtlasState.SELECT_ATLAS_NODE

    # Within 0.6s while panel is still open -> MUST stay in SELECT_ATLAS_NODE (NO ping-pong back to SELECT_WAYSTONE!)
    d_wait = ctrl.step(
        AtlasObservation(
            zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True,
            atlas_nodes=(n_t6, n_next), now=3.8,
        )
    )
    assert d_wait.state == AtlasState.SELECT_ATLAS_NODE
    assert d_wait.action is None and d_wait.blocked_reason == "awaiting_node_panel_close"

    # After 0.6s still open -> 2nd (final) close_node_panel attempt
    d_c2 = ctrl.step(
        AtlasObservation(
            zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True,
            atlas_nodes=(n_t6, n_next), now=4.2,
        )
    )
    assert d_c2.action == "close_node_panel" and d_c2.blocked_reason == "retry_close_node_panel"

    # After 2nd attempt grace expires and panel STILL open -> MUST fall back to directly clicking n_next!
    d_fb = ctrl.step(
        AtlasObservation(
            zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True,
            atlas_nodes=(n_t6, n_next), now=4.9,
        )
    )
    assert d_fb.state == AtlasState.SELECT_ATLAS_NODE
    assert d_fb.action == "select_atlas_node" and d_fb.point == (0.432, 0.331)


def test_dark_gold_activate_button_enabled_vs_neutral_gray_disabled_and_defer_ctrl(tmp_path):
    import numpy as np
    from play_runtime.vision_atlas_mapping import _to_client_y, build_atlas_observation_from_frame, load_atlas_ui_anchors
    from play_runtime import vision_session

    anc = load_atlas_ui_anchors()
    h, w = 576, 960

    def _base_frame():
        bgra = np.full((h, w, 4), (42, 36, 18, 255), dtype=np.uint8)
        y0, y1 = int(0.012 * h), int(0.044 * h)
        bgra[y0:y1, int(0.43 * w) : int(0.57 * w), :3] = (75, 115, 145)
        bgra[y0 + 2 : y1 - 2, int(0.44 * w) : int(0.56 * w) : 3, :3] = (180, 215, 240)
        bgra[int(0.015 * h) : int(0.038 * h), int(0.618 * w) : int(0.635 * w), :3] = (15, 20, 40)
        bgra[int(0.019 * h) : int(0.034 * h), int(0.622 * w) : int(0.631 * w), :3] = (30, 50, 210)
        return bgra

    # 1) Dark backdrop with warm-gold border & text (Naksuhyeol 2073 style: mean R~42, G~38, B~25)
    f_en = _base_frame()
    dy = -0.040
    wy0, wy1 = _to_client_y(0.520) + dy, _to_client_y(0.638) + dy
    ay0, ay1 = _to_client_y(0.678) + dy, _to_client_y(0.712) + dy
    f_en[int(wy0 * h) : int(wy1 * h), int(0.325 * w) : int(0.538 * w), :3] = (16, 16, 16)
    f_en[int((wy0 + 0.01) * h) : int((wy0 + 0.05) * h), int(0.402 * w) : int(0.428 * w), :3] = (85, 125, 175)
    f_en[int((wy0 + 0.015) * h) : int((wy0 + 0.045) * h) : 2, int(0.405 * w) : int(0.425 * w) : 2, :3] = (15, 20, 25)
    # Dark button body + gold border/text pixels (BGR=(75, 130, 175))
    by0, by1 = int(ay0 * h), int(ay1 * h)
    bx0, bx1 = int(0.402 * w), int(0.462 * w)
    f_en[by0:by1, bx0:bx1, :3] = (18, 22, 26)
    f_en[by0 : by0 + 2, bx0:bx1, :3] = (70, 125, 175)
    f_en[by1 - 2 : by1, bx0:bx1, :3] = (70, 125, 175)
    f_en[by0 + 5 : by1 - 5 : 2, bx0 + 10 : bx1 - 10 : 2, :3] = (80, 135, 185)

    obs_en = build_atlas_observation_from_frame(f_en, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anc)
    assert obs_en.atlas_node_selected is True
    assert obs_en.waystone_inserted is True
    assert obs_en.activate_button_enabled is True
    assert obs_en.activate_button_point is not None

    # 2) Neutral gray disabled button (mean R~38, G~37, B~37, gold_ratio=0)
    f_dis = _base_frame()
    f_dis[int(wy0 * h) : int(wy1 * h), int(0.325 * w) : int(0.538 * w), :3] = (16, 16, 16)
    f_dis[int(wy0 * h) : int((wy0 + 0.05) * h), int(0.399 * w) : int(0.432 * w), :3] = (8, 8, 8)
    f_dis[by0:by1, bx0:bx1, :3] = (25, 25, 25)
    f_dis[by0 + 5 : by1 - 5 : 2, bx0 + 10 : bx1 - 10 : 2, :3] = (175, 175, 175)
    obs_dis = build_atlas_observation_from_frame(f_dis, zone_kind="hideout", goal_text="아틀라스 매핑", anchors=anc)
    assert obs_dis.atlas_node_selected is True
    assert obs_dis.activate_button_enabled is False
    assert obs_dis.activate_button_point is None

    # 3) _is_atlas_hub_controller_active drives defer_ctrl=True while active, False when IDLE
    ctrl = AtlasMappingController(root=tmp_path)
    assert vision_session._is_atlas_hub_controller_active(ctrl) is False
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text="아틀라스 매핑", atlas_ui_open=True, now=1.0))
    assert vision_session._is_atlas_hub_controller_active(ctrl) is True


def test_reclaim_waystone_opens_inventory_first_respects_cooldown_and_escapes_after_2_failures(tmp_path):
    ctrl = AtlasMappingController(root=tmp_path, node_click_cooldown_sec=0.5)
    goal = "아틀라스 매핑"
    n_t6 = AtlasNodeCandidate("node_t6", 0.545, 0.402, reachable=True, completed=False)
    n_next = AtlasNodeCandidate("node_next", 0.432, 0.331, reachable=True, completed=False)

    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, now=1.0))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_nodes=(n_t6, n_next), now=2.0))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True, now=2.5))

    # 1) Inventory CLOSED -> MUST press open_inventory ('I') first, NOT spam reclaim_waystone!
    d_inv = ctrl.step(
        AtlasObservation(
            zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True,
            waystone_inserted=True, activate_button_enabled=False, inventory_open=False, now=3.0,
        )
    )
    assert d_inv.action == "open_inventory" and d_inv.blocked_reason == "opening_inventory_for_reclaim"

    # 2) Inventory OPEN -> 1st reclaim_waystone click
    d_r1 = ctrl.step(
        AtlasObservation(
            zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True,
            waystone_inserted=True, activate_button_enabled=False, inventory_open=True, now=3.6,
        )
    )
    assert d_r1.action == "reclaim_waystone"

    # 3) Within 0.6s cooldown -> waits cleanly without spamming
    d_cool = ctrl.step(
        AtlasObservation(
            zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True,
            waystone_inserted=True, activate_button_enabled=False, inventory_open=True, now=3.9,
        )
    )
    assert d_cool.action is None and d_cool.blocked_reason == "awaiting_reclaim_cooldown"

    # 4) After 0.6s -> 2nd reclaim_waystone click
    d_r2 = ctrl.step(
        AtlasObservation(
            zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True,
            waystone_inserted=True, activate_button_enabled=False, inventory_open=True, now=4.3,
        )
    )
    assert d_r2.action == "reclaim_waystone"

    # 5) After 2nd attempt + cooldown, still waystone_inserted=True -> MUST escape via close_node_panel to SELECT_ATLAS_NODE!
    d_esc = ctrl.step(
        AtlasObservation(
            zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True,
            waystone_inserted=True, activate_button_enabled=False, inventory_open=True, now=5.0,
        )
    )
    assert d_esc.action == "close_node_panel"
    assert d_esc.state == AtlasState.SELECT_ATLAS_NODE
    assert d_esc.blocked_reason == "reclaim_exhausted_close_panel"


def test_activate_click_then_atlas_closes_waits_for_portal_and_enters_map(tmp_path):
    ctrl = AtlasMappingController(root=tmp_path, max_retries=3)
    goal = "아틀라스 매핑"
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, now=1.0))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True, now=2.0))
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True, waystone_inserted=True, activate_button_enabled=True, now=3.0))
    assert ctrl.state == AtlasState.ACTIVATE_MAP

    # 1) Click activate ('이동')
    d_act = ctrl.step(
        AtlasObservation(
            zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_node_selected=True,
            waystone_inserted=True, activate_button_enabled=True, activate_button_point=(0.432, 0.658), now=3.5,
        )
    )
    assert d_act.action == "click_activate" and d_act.point == (0.432, 0.658)

    # 2) Atlas closes immediately while portals are still spawning (portal_point=None for 4 frames) -> MUST transition to AWAITING_PORTAL, NOT STOPPED!
    d_closed = ctrl.step(
        AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=False, portal_point=None, now=4.0)
    )
    assert d_closed.state == AtlasState.AWAITING_PORTAL
    for t in (4.3, 4.6, 5.0, 5.4):
        d_wait = ctrl.step(
            AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=False, portal_point=None, now=t)
        )
        assert d_wait.state == AtlasState.AWAITING_PORTAL
        assert d_wait.blocked_reason == "awaiting_portal_spawn"

    # 3) Portal appears -> clicks portal -> ENTERING_MAP -> waits smoothly -> enters HUNTING_IN_MAP!
    d_p = ctrl.step(
        AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=False, portal_point=(0.48, 0.35), now=5.8)
    )
    assert d_p.action == "click_portal" and d_p.point == (0.48, 0.35) and d_p.state == AtlasState.ENTERING_MAP
    d_walk = ctrl.step(
        AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=False, portal_point=(0.48, 0.35), now=6.4)
    )
    assert d_walk.state == AtlasState.ENTERING_MAP
    d_hunt = ctrl.step(
        AtlasObservation(zone_kind="field", goal_text=goal, entered_field_zone=True, now=7.5)
    )
    assert d_hunt.state == AtlasState.HUNTING_IN_MAP


def test_find_map_device_enters_existing_hideout_portal_immediately(tmp_path):
    """When hideout already has open portals, FIND_MAP_DEVICE enters portal directly instead of reopening map device."""
    ctrl = AtlasMappingController(root=tmp_path, max_retries=3)
    goal = "아틀라스 매핑"
    d1 = ctrl.step(
        AtlasObservation(
            zone_kind="hideout",
            goal_text=goal,
            atlas_ui_open=False,
            map_device_point=(0.47, 0.28),
            portal_point=(0.542, 0.231),
            now=1.0,
        )
    )
    assert d1.state == AtlasState.ENTERING_MAP
    assert d1.action == "click_portal"
    assert d1.point == (0.542, 0.231)
    assert d1.reward_event is not None and d1.reward_event.event == "map_activated"

    d2 = ctrl.step(
        AtlasObservation(zone_kind="field", goal_text=goal, entered_field_zone=True, now=3.0)
    )
    assert d2.state == AtlasState.HUNTING_IN_MAP


def test_direct_hideout_portal_timeout_falls_back_to_find_map_device(tmp_path):
    """If direct portal entry fails to transition zone for 6s, fall back to FIND_MAP_DEVICE and click map device."""
    ctrl = AtlasMappingController(root=tmp_path, max_retries=3)
    goal = "아틀라스 매핑"
    d1 = ctrl.step(
        AtlasObservation(
            zone_kind="hideout",
            goal_text=goal,
            atlas_ui_open=False,
            map_device_point=(0.47, 0.28),
            portal_point=(0.542, 0.231),
            now=1.0,
        )
    )
    assert d1.state == AtlasState.ENTERING_MAP and d1.action == "click_portal"

    # After 6.2s still in hideout -> fall back to FIND_MAP_DEVICE (not STOPPED)
    d_fb = ctrl.step(
        AtlasObservation(
            zone_kind="hideout",
            goal_text=goal,
            atlas_ui_open=False,
            map_device_point=(0.47, 0.28),
            portal_point=(0.542, 0.231),
            now=7.2,
        )
    )
    assert d_fb.state == AtlasState.FIND_MAP_DEVICE
    assert d_fb.blocked_reason == "direct_portal_entry_timeout_fallback"

    # Next tick clicks map device instead of looping on the broken portal
    d_md = ctrl.step(
        AtlasObservation(
            zone_kind="hideout",
            goal_text=goal,
            atlas_ui_open=False,
            map_device_point=(0.47, 0.28),
            portal_point=(0.542, 0.231),
            now=7.5,
        )
    )
    assert d_md.action == "click_map_device"
    assert d_md.state == AtlasState.AWAITING_ATLAS_UI


def test_close_node_panel_two_failures_fallback_and_escape_without_loop(tmp_path):
    """If close_node_panel misses twice (e.g., shifted dy=-0.072), retry at default height then click next blue node without bouncing back."""
    ctrl = AtlasMappingController(root=tmp_path, max_retries=3, node_click_cooldown_sec=0.7)
    goal = "아틀라스 매핑"
    nodes = (
        AtlasNodeCandidate(node_id="node_bad", x=0.40, y=0.38, reachable=True),
        AtlasNodeCandidate(node_id="node_next", x=0.52, y=0.44, reachable=True),
    )
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_nodes=nodes, now=1.0))
    d_sel = ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_nodes=nodes, now=1.2))
    assert d_sel.action == "select_atlas_node" and d_sel.point == (0.40, 0.38)
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text=goal, atlas_ui_open=True, atlas_nodes=nodes, atlas_node_selected=True, now=2.0))
    assert ctrl.state == AtlasState.SELECT_WAYSTONE

    # Exhaust candidates -> triggers close_node_panel #1 at shifted point (0.5487, 0.307)
    d_c1 = ctrl.step(
        AtlasObservation(
            zone_kind="hideout",
            goal_text=goal,
            atlas_ui_open=True,
            atlas_nodes=nodes,
            atlas_node_selected=True,
            activate_button_enabled=False,
            waystone_inserted=False,
            node_panel_close_point=(0.5487, 0.307),
            candidates=(),
            inventory_open=True,
            now=2.5,
        )
    )
    # No candidates in SELECT_WAYSTONE retries unless disabled; let's force disabled bypass via reclaim exhaustion
    assert d_c1.state == AtlasState.SELECT_WAYSTONE or d_c1.action == "close_node_panel"

    # Trigger disabled reclaim -> 2 failures -> _begin_close_node_panel #1 at shifted point
    ctrl._reclaim_attempts = 2
    d_close1 = ctrl.step(
        AtlasObservation(
            zone_kind="hideout",
            goal_text=goal,
            atlas_ui_open=True,
            atlas_nodes=nodes,
            atlas_node_selected=True,
            activate_button_enabled=False,
            waystone_inserted=True,
            node_panel_close_point=(0.5487, 0.307),
            inventory_open=True,
            now=3.5,
        )
    )
    assert d_close1.action == "close_node_panel" and d_close1.point == (0.5487, 0.307)

    # After 0.6s still open -> attempt #2 uses default fallback height (not 0.307)
    d_close2 = ctrl.step(
        AtlasObservation(
            zone_kind="hideout",
            goal_text=goal,
            atlas_ui_open=True,
            atlas_nodes=nodes,
            atlas_node_selected=True,
            node_panel_close_point=(0.5487, 0.307),
            now=4.2,
        )
    )
    assert d_close2.action == "close_node_panel"
    assert d_close2.point[0] == 0.5487
    assert abs(d_close2.point[1] - 0.307) >= 0.04

    # After 2nd failure (0.6s later) -> MUST click next blue node directly, NOT close_node_panel!
    d_next = ctrl.step(
        AtlasObservation(
            zone_kind="hideout",
            goal_text=goal,
            atlas_ui_open=True,
            atlas_nodes=nodes,
            atlas_node_selected=True,
            node_panel_close_point=(0.5487, 0.307),
            now=4.9,
        )
    )
    assert d_next.action == "select_atlas_node"
    assert d_next.point == (0.52, 0.44)
    assert d_next.state == AtlasState.SELECT_ATLAS_NODE

    # Next tick 0.2s later while panel is still transitioning -> MUST NOT bounce back to SELECT_WAYSTONE!
    d_stay = ctrl.step(
        AtlasObservation(
            zone_kind="hideout",
            goal_text=goal,
            atlas_ui_open=True,
            atlas_nodes=nodes,
            atlas_node_selected=True,
            node_panel_close_point=(0.5487, 0.307),
            now=5.1,
        )
    )
    assert d_stay.state == AtlasState.SELECT_ATLAS_NODE
    assert d_stay.action != "close_node_panel"


def test_action_stale_limit_expands_after_mouse_curve_for_followup_attack():
    """After an in-step mouse_curve succeeds, follow-up attack dispatch gets 0.85s stale budget (0.40s before)."""
    from play_runtime.vision_session import _action_stale_limit_sec

    assert abs(_action_stale_limit_sec(mouse_curve_dispatched=False) - 0.40) < 1e-6
    assert abs(_action_stale_limit_sec(mouse_curve_dispatched=True) - 0.85) < 1e-6


def test_auto_revive_click_allows_genuine_death_and_blocks_alive_or_hub():
    """Auto-revive is enabled for genuine death screens (including hp=0 '생명력 확인 실패') and strictly blocked in hub or while alive."""
    from play_runtime.vision_session import _allow_auto_revive_click

    # Genuine death screens in field/combat (hp <= 0.05) -> ALLOWED
    assert _allow_auto_revive_click(practice=True, detail="사망 화면", zone_kind="combat", hp_ratio=0.0) is True
    assert _allow_auto_revive_click(practice=True, detail="생명력 확인 실패", zone_kind="combat", hp_ratio=0.0) is True
    assert _allow_auto_revive_click(practice=True, detail="HUD 미감지", zone_kind="field", hp_ratio=0.0) is True
    assert _allow_auto_revive_click(practice=True, detail="", zone_kind="combat", hp_ratio=0.01) is True

    # Safety guards: NEVER allow while alive (hp > 0.05), in hideout/town, or on chat/panel menus
    assert _allow_auto_revive_click(practice=True, detail="생명력 확인 실패", zone_kind="combat", hp_ratio=0.50) is False
    assert _allow_auto_revive_click(practice=True, detail="HUD 미감지", zone_kind="combat", hp_ratio=0.95) is False
    assert _allow_auto_revive_click(practice=True, detail="사망 화면", zone_kind="hideout", hp_ratio=0.0) is False
    assert _allow_auto_revive_click(practice=True, detail="사망 화면", zone_kind="town", hp_ratio=0.0) is False
    assert _allow_auto_revive_click(practice=True, detail="채팅 입력창", zone_kind="combat", hp_ratio=0.0) is False
    assert _allow_auto_revive_click(practice=True, detail="메뉴 또는 패널", zone_kind="combat", hp_ratio=0.0) is False


def test_zone_tracker_counts_new_kakao_client_deaths_and_syncs_atlas_controller(tmp_path):
    """New Korean/English death lines in KakaoClient.txt increment death_count and sync into AtlasMappingController."""
    from datetime import datetime
    from play_runtime.vision_session import _ZoneTracker

    log_file = tmp_path / "KakaoClient.txt"
    now_str = datetime.now().strftime("%Y/%m/%d %H:%M:%S")
    # Pre-existing death before session start MUST NOT be counted on initial tail scan
    pad = f"{now_str} 0999 abc [INFO Client 12345] " + ("x" * 240) + "\n"
    log_file.write_text(
        pad
        + f'{now_str} 1000 abc [DEBUG Client 12345] Generating level 65 area "MapCaldera" with seed 1\n'
        + f"{now_str} 1001 abc [INFO Client 12345] : OldChar 님이 사망했습니다.\n",
        encoding="utf-8",
    )
    tracker = _ZoneTracker(log_path=log_file)
    tracker.bind_target(12345)
    kind, _ = tracker.poll(force=True)
    assert kind == "combat"
    assert tracker.death_count == 0

    # Append 2 live deaths (Korean + English) after session started
    with log_file.open("a", encoding="utf-8") as fh:
        fh.write(f"{now_str} 1002 abc [INFO Client 12345] : ConquerorsRangerIceShot 님이 사망했습니다.\n")
        fh.write(f"{now_str} 1003 abc [INFO Client 12345] : ConquerorsRangerIceShot has been slain.\n")

    tracker.poll(force=True)
    assert tracker.death_count == 2

    ctrl = AtlasMappingController(root=tmp_path)
    ctrl.step(AtlasObservation(zone_kind="hideout", goal_text="아틀라스 매핑", atlas_ui_open=False, portal_point=(0.5, 0.3), now=1.0))
    ctrl.step(AtlasObservation(zone_kind="field", goal_text="아틀라스 매핑", entered_field_zone=True, now=2.0))
    assert ctrl.state == AtlasState.HUNTING_IN_MAP
    assert ctrl.snapshot()["deaths"] == 0
    before_cap = ctrl.snapshot()["safe_max_tier"]

    ev = ctrl.record_death(tracker.death_count)
    assert ev is not None and ev.event == "map_death_penalty"
    snap = ctrl.snapshot()
    assert snap["deaths"] == 2
    assert snap["safe_max_tier"] == before_cap - 1

    # Additional death updates deaths count to 3 without double-penalizing the same cycle
    ev2 = ctrl.record_death(3)
    assert ev2 is None
    assert ctrl.snapshot()["deaths"] == 3


def test_field_combat_priority_injects_attack_over_walk_and_blocks_in_hideout():
    """In field, detected monster injects mouse_right aim over walk-only prediction; in hideout/town it never attacks."""
    import numpy as np
    from types import SimpleNamespace
    from play_runtime.vision_session import _inject_field_combat_priority

    frame = np.zeros((576, 960, 3), dtype=np.uint8)
    bindings = {2: "mouse_right", 87: "move_up", 68: "move_right", 32: "dodge"}
    bot = SimpleNamespace(
        estimate_hp_mp_ratio_bgr=lambda f: (0.95, 0.90),
        detect_monsters_bgr=lambda f: [(152, 403, 353.0, False)],
    )
    walk_pred = {"keys": ["move_right"], "cursor": [0.50, 0.50], "confidence": 0.88}

    # 1) In combat field -> injects mouse_right aimed at monster (152/960, 403/576)
    out, hp, hit_t, dodge_t, flask, gate = _inject_field_combat_priority(
        walk_pred,
        zone_kind="combat",
        frame=frame,
        bot=bot,
        bindings=bindings,
        prev_hp_ratio=0.95,
        last_hit_mono=-999.0,
        last_flask_mono=-999.0,
        last_dodge_mono=-999.0,
        now_mono=10.0,
    )
    assert "mouse_right" in out["keys"]
    assert gate == "combat_monster_attack"
    assert flask is False
    assert abs(out["cursor"][0] - (152 / 960.0)) < 0.01
    assert abs(out["cursor"][1] - (403 / 576.0)) < 0.01

    # 2) In hideout/town -> NEVER injects attack or flask
    for hub in ("hideout", "town"):
        h_out, _, _, _, h_flask, h_gate = _inject_field_combat_priority(
            walk_pred,
            zone_kind=hub,
            frame=frame,
            bot=bot,
            bindings=bindings,
            prev_hp_ratio=0.95,
            last_hit_mono=-999.0,
            last_flask_mono=-999.0,
            last_dodge_mono=-999.0,
            now_mono=10.0,
        )
        assert h_out["keys"] == ["move_right"]
        assert "mouse_right" not in h_out["keys"]
        assert h_flask is False
        assert h_gate == ""


def test_field_combat_priority_triggers_flask_dodge_and_counterattack_on_hp_drop():
    """Sharp HP drop triggers life flask, low-HP dodge, and counterattack even if monster bar is obscured."""
    import numpy as np
    from types import SimpleNamespace
    from play_runtime.vision_session import _inject_field_combat_priority

    frame = np.zeros((576, 960, 3), dtype=np.uint8)
    bindings = {2: "mouse_right", 87: "move_up", 32: "dodge"}
    bot = SimpleNamespace(
        estimate_hp_mp_ratio_bgr=lambda f: (0.40, 0.85),
        detect_monsters_bgr=lambda f: [],
    )
    walk_pred = {"keys": ["move_up"], "cursor": [0.50, 0.50], "confidence": 0.80}

    out, hp, hit_t, dodge_t, flask, gate = _inject_field_combat_priority(
        walk_pred,
        zone_kind="field",
        frame=frame,
        bot=bot,
        bindings=bindings,
        prev_hp_ratio=0.90,
        last_hit_mono=-999.0,
        last_flask_mono=-999.0,
        last_dodge_mono=-999.0,
        now_mono=20.0,
    )
    assert flask is True
    assert "mouse_right" in out["keys"]
    assert "dodge" in out["keys"]
    assert gate == "combat_hit_counterattack"
    assert abs(hp - 0.40) < 1e-6
    assert abs(hit_t - 20.0) < 1e-6
    assert abs(dodge_t - 20.0) < 1e-6


def test_atlas_controller_direct_field_start_tracks_deaths(tmp_path):
    """Starting practice directly inside a field initializes HUNTING_IN_MAP and records client deaths."""
    ctrl = AtlasMappingController(root=tmp_path)
    ctrl.sync_direct_field_start(now=5.0)
    assert ctrl.state == AtlasState.HUNTING_IN_MAP
    assert ctrl.snapshot()["last_reason"] == "direct_field_start"
    ev = ctrl.record_death(1)
    assert ev is not None and ev.event == "map_death_penalty"
    assert ctrl.snapshot()["deaths"] == 1


def test_is_active_ingame_hud_tolerates_bottom_strip_crop_drift_when_globes_and_skills_strong():
    """Active HUD with strong HP/MP globes + skill bar stays True even if bottom 3.5% strip is partially occluded/cropped; loading/blank screens stay False."""
    import numpy as np
    from play_runtime import vision_io_core as bot

    h, w = 576, 960
    frame = np.full((h, w, 3), 18, dtype=np.uint8)
    bottom = frame[int(h * 0.795):, :]

    # 1) Strong left red HP globe with textured border
    left_side = bottom[:, :int(w * 0.13)]
    left_side[:, ::2] = (20, 20, 180)
    left_side[:, 1::2] = (10, 10, 90)
    left_side[int(h * 0.06):int(h * 0.158), int(w * 0.035):int(w * 0.095)] = (20, 20, 210)

    # 2) Strong right blue MP globe with textured border
    right_side = bottom[:, int(w * 0.87):]
    right_side[:, ::2] = (220, 110, 20)
    right_side[:, 1::2] = (40, 15, 10)
    right_side[int(h * 0.06):int(h * 0.158), int(w * 0.035):int(w * 0.095)] = (210, 40, 20)

    # 3) Strong bottom-right skill bar edges
    skills = bottom[int(h * 0.08):int(h * 0.18), int(w * 0.735):int(w * 0.865)]
    skills[::2, :] = (160, 140, 120)
    skills[1::2, :] = (30, 30, 30)

    # 4) Bottom 3.5% strip has only 52% span coverage (simulating minor crop drift/mini-overlay),
    # while the wider 6.0% bottom band retains the XP bar contrast.
    wide_strip = bottom[-max(10, int(h * 0.060)):, int(w * 0.32):int(w * 0.68)]
    half_w = int(wide_strip.shape[1] * 0.55)
    wide_strip[2:6, :half_w] = (95, 95, 95)
    wide_strip[6:10, :half_w] = (25, 25, 25)

    assert bot.is_active_ingame_hud_bgr(frame) is True

    # Negative controls: black loading screen, flat gray screen, and missing globes must remain False
    assert bot.is_active_ingame_hud_bgr(np.zeros((h, w, 3), dtype=np.uint8)) is False
    assert bot.is_active_ingame_hud_bgr(np.full((h, w, 3), 90, dtype=np.uint8)) is False
    no_globes = frame.copy()
    no_globes[int(h * 0.795):, :int(w * 0.13)] = 18
    assert bot.is_active_ingame_hud_bgr(no_globes) is False


def test_should_reset_capture_source_never_tears_down_on_unsafe_screen():
    """Never reset healthy WGC stream on unsafe_screen; debounce capture_no_frame until 3 consecutive retries."""
    from play_runtime.vision_session import _should_reset_capture_source

    assert _should_reset_capture_source("unsafe_screen", 1, needs_restart=False) is False
    assert _should_reset_capture_source("unsafe_screen", 6, needs_restart=False) is False
    assert _should_reset_capture_source("unsafe_screen", 52, needs_restart=False) is False
    assert _should_reset_capture_source("capture_no_frame", 1, needs_restart=False) is False
    assert _should_reset_capture_source("capture_no_frame", 2, needs_restart=False) is False
    assert _should_reset_capture_source("capture_no_frame", 3, needs_restart=False) is True
    assert _should_reset_capture_source("capture_native_fatal", 1, needs_restart=False) is True
    assert _should_reset_capture_source("unsafe_screen", 1, needs_restart=True) is True


def test_hud_stays_true_when_mana_depleted_in_combat_and_returns_diag_metrics():
    """Depleted mana globe (0 blue fill, border still intact) during combat must not trigger hud_missing."""
    import numpy as np
    from play_runtime import vision_io_core as bot

    h, w = 576, 960
    frame = np.full((h, w, 3), 18, dtype=np.uint8)
    bottom = frame[int(h * 0.795):, :]
    # Left HP globe full red + border
    left_side = bottom[:, :int(w * 0.13)]
    left_side[:, ::2] = (20, 20, 180)
    left_side[:, 1::2] = (10, 10, 90)
    left_side[int(h * 0.06):int(h * 0.158), int(w * 0.035):int(w * 0.095)] = (20, 20, 210)
    # Right MP globe EMPTY (dark gray core, but orb border texture intact)
    right_side = bottom[:, int(w * 0.87):]
    right_side[:, ::2] = (120, 120, 120)
    right_side[:, 1::2] = (30, 30, 30)
    right_side[int(h * 0.06):int(h * 0.158), int(w * 0.035):int(w * 0.095)] = (25, 25, 25)
    # Skill bar + XP strip
    skills = bottom[int(h * 0.08):int(h * 0.18), int(w * 0.735):int(w * 0.865)]
    skills[::2, :] = (160, 140, 120)
    skills[1::2, :] = (30, 30, 30)
    strip = bottom[-max(6, int(h * 0.035)):, int(w * 0.32):int(w * 0.68)]
    strip[1:4, :] = (110, 110, 110)
    strip[4:, :] = (25, 25, 25)

    diag_info = bot.diagnose_ingame_hud_bgr(frame)
    assert diag_info["hud"] is True
    assert diag_info["r_dom"] == 0.0
    assert diag_info["l_dom"] >= 0.90
    assert bot.is_active_ingame_hud_bgr(frame) is True


def test_hud_passes_real_plaza_measured_margins_and_blocks_loading_or_dark_death():
    """Reproduce v1.1.310 live MapPlaza margins (l_fr~0.05, s_span~0.60, l_dom~0.93, r_dom~0.84, skills~0.10, w_span~0.90)."""
    import numpy as np
    from play_runtime import vision_io_core as bot

    h, w = 576, 960
    frame = np.full((h, w, 3), 18, dtype=np.uint8)
    bottom = frame[int(h * 0.795):, :]

    # Left HP globe: full red core (l_dom >= 0.92), subtle border edges (~5% of side region -> l_fr ~ 0.05)
    left_side = bottom[:, :int(w * 0.13)]
    left_side[int(h * 0.06):int(h * 0.158), int(w * 0.035):int(w * 0.095)] = (15, 15, 210)
    # Add ~5% vertical contrast columns at the rim of the globe (matching live l_fr ~ 0.050)
    left_side[:, 4:7] = (140, 140, 140)
    left_side[:, 7:10] = (20, 20, 20)
    left_side[:, 10:13] = (140, 140, 140)
    left_side[:, 13:16] = (20, 20, 20)
    left_side[:, 16:19] = (140, 140, 140)

    # Right MP globe: full blue core (r_dom >= 0.84) + rim contrast (~5% -> r_fr ~ 0.050)
    right_side = bottom[:, int(w * 0.87):]
    right_side[int(h * 0.06):int(h * 0.158), int(w * 0.035):int(w * 0.095)] = (210, 40, 15)
    right_side[:, 4:7] = (140, 140, 140)
    right_side[:, 7:10] = (20, 20, 20)
    right_side[:, 10:13] = (140, 140, 140)
    right_side[:, 13:16] = (20, 20, 20)
    right_side[:, 16:19] = (140, 140, 140)

    # Skill bar (~10% vertical edges)
    skills = bottom[int(h * 0.08):int(h * 0.18), int(w * 0.735):int(w * 0.865)]
    skills[::8, :] = (160, 140, 120)
    skills[1::8, :] = (25, 25, 25)

    # Bottom 3.5% strip with 60% span (0.603 in live Plaza) and wider 6% strip with 90% span
    wide_strip = bottom[-max(10, int(h * 0.060)):, int(w * 0.32):int(w * 0.68)]
    w90 = int(wide_strip.shape[1] * 0.90)
    wide_strip[2:6, :w90] = (100, 100, 100)
    wide_strip[6:10, :w90] = (25, 25, 25)
    strip = bottom[-max(6, int(h * 0.035)):, int(w * 0.32):int(w * 0.68)]
    s60 = int(strip.shape[1] * 0.60)
    strip[2:6, :s60] = (105, 105, 105)
    strip[6:10, :s60] = (20, 20, 20)

    d = bot.diagnose_ingame_hud_bgr(frame)
    assert d["hud"] is True, f"Expected HUD=True for live Plaza margins, got {d}"
    assert 0.04 <= d["l_fr"] <= 0.08
    assert 0.55 <= d["s_span"] <= 0.65

    # Safety negative controls: black loading, flat gray, dark death/no-color-globes, main menu
    assert bot.is_active_ingame_hud_bgr(np.zeros((h, w, 3), dtype=np.uint8)) is False
    assert bot.is_active_ingame_hud_bgr(np.full((h, w, 3), 85, dtype=np.uint8)) is False
    dark_death = frame.copy()
    dark_death[int(h * 0.795):, :int(w * 0.13)] = 15
    dark_death[int(h * 0.795):, int(w * 0.87):] = 15
    assert bot.is_active_ingame_hud_bgr(dark_death) is False


def test_score_hub_static_frozen_screen_recovers_only_for_verified_score_hub_panels(tmp_path):
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from types import SimpleNamespace
    from play_runtime import vision_session
    from play_runtime.vision_liveness import LivenessState
    from play_runtime.vision_score_run import ScoreRun

    font = ImageFont.truetype(r"C:\Windows\Fonts\malgunbd.ttf", 22)
    inv_font = ImageFont.truetype(r"C:\Windows\Fonts\malgunbd.ttf", 26)

    def put_korean(bgr, xy, text, color=(245, 228, 185), *, use_font=font):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        ImageDraw.Draw(pil).text(xy, text, font=use_font, fill=color)
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    def paint_red_x(bgr, cx, cy):
        bgr[cy - 7:cy + 8, cx - 7:cx + 8] = (18, 18, 28)
        for d in range(-4, 5):
            for ox in (-1, 0, 1):
                bgr[cy + d, cx + d + ox] = (30, 42, 225)
                bgr[cy + d, cx - d + ox] = (30, 42, 225)

    def make_top_chrome_panel(title_text="", *, covered_atlas=False):
        raw = np.full((1351, 2560, 3), 26, dtype=np.uint8)
        raw[16:61, 1080:1462] = (52, 118, 158)
        raw[16:61, 1080:1091] = (88, 195, 245)
        raw[16:61, 1445:1462] = (88, 195, 245)
        raw[68:110, 920:1640] = (35, 55, 75)
        raw[68:110, 920:985] = (70, 150, 195)
        raw[220:1020, 370:1620] = 48
        if covered_atlas:
            raw = put_korean(raw, (1215, 23), "아틀라")
            raw[14:350, 1300:1820] = 14
            frame = cv2.resize(raw, (960, 576), interpolation=cv2.INTER_AREA)
            return frame, raw
        if title_text:
            raw = put_korean(raw, (1218, 23), title_text)
        frame = cv2.resize(raw, (960, 576), interpolation=cv2.INTER_AREA)
        paint_red_x(frame, 603, 16)
        return frame, raw

    def make_inventory_panel():
        raw = np.full((1351, 2560, 3), 24, dtype=np.uint8)
        raw[56:108, 1968:2310] = (42, 72, 98)
        raw[56:108, 1968:2025] = (82, 185, 235)
        raw[56:108, 2275:2310] = (82, 185, 235)
        raw = put_korean(raw, (2068, 66), "소지품창", color=(242, 222, 175), use_font=inv_font)
        frame = cv2.resize(raw, (960, 576), interpolation=cv2.INTER_AREA)
        paint_red_x(frame, 941, 36)
        return frame, raw

    snap_frozen = SimpleNamespace(
        state=LivenessState.FROZEN_SCREEN,
        reason_code="frozen_world",
        safe_for_window_calls=True,
    )
    snap_hung = SimpleNamespace(
        state=LivenessState.FROZEN_SCREEN,
        reason_code="game_hung",
        safe_for_window_calls=False,
    )

    run = ScoreRun(tmp_path, SimpleNamespace(), "static_hub_guard")
    try:
        run.book.private_hub = "HideoutShrine:1"
        sentinel_frame = np.full((576, 960, 3), 7, dtype=np.uint8)
        run.reader.bind(sentinel_frame, sentinel_frame, 12.5)
        run.reader.missing_mark = True
        run.atlas_progress.requested = False
        run.atlas_progress._missing_since = 3.25
        run.supply.last_frame = 9.0

        atlas_pair = make_top_chrome_panel("세계")
        tree_pair = make_top_chrome_panel("아틀라스 스킬")
        waypoint_pair = make_top_chrome_panel("순간이동")
        covered_tree_pair = make_top_chrome_panel(covered_atlas=True)
        stash_pair = make_inventory_panel()
        floor_frame = np.full((576, 960, 3), 32, dtype=np.uint8)

        for frame_img, raw_img in (atlas_pair, tree_pair, covered_tree_pair, stash_pair):
            assert vision_session._should_allow_score_hub_static_frozen_screen(
                snap_frozen, score_run=run, zone_kind="hideout", frame=frame_img,
                zone="HideoutShrine:1", now=20.0, raw=raw_img,
            ) is True

        for hub_kind, zone_id in (("hideout", "HideoutShrine:1"), ("hideout", "HideoutOther:9"), ("town", "TownAct3:1")):
            assert vision_session._should_allow_score_hub_static_frozen_screen(
                snap_frozen, score_run=run, zone_kind=hub_kind, frame=waypoint_pair[0],
                zone=zone_id, now=20.0, raw=waypoint_pair[1],
            ) is True

        for blocked_title in ("패시브 스킬", "매시보 스킬", "대시니 스길", "패시브 스킬 반환", "설정", ""):
            b_frame, b_raw = make_top_chrome_panel(blocked_title)
            assert vision_session._should_allow_score_hub_static_frozen_screen(
                snap_frozen, score_run=run, zone_kind="hideout", frame=b_frame,
                zone="HideoutShrine:1", now=20.0, raw=b_raw,
            ) is False
            assert vision_session._should_allow_score_hub_static_frozen_screen(
                snap_frozen, score_run=run, zone_kind="town", frame=b_frame,
                zone="TownAct3:1", now=20.0, raw=b_raw,
            ) is False

        assert vision_session._should_allow_score_hub_static_frozen_screen(
            snap_frozen, score_run=run, zone_kind="hideout", frame=floor_frame,
            zone="HideoutShrine:1", now=20.0, raw=floor_frame,
        ) is False
        for f_frame, f_raw in (atlas_pair, tree_pair, covered_tree_pair, stash_pair):
            assert vision_session._should_allow_score_hub_static_frozen_screen(
                snap_frozen, score_run=run, zone_kind="hideout", frame=f_frame,
                zone="HideoutOther:9", now=20.0, raw=f_raw,
            ) is False
        for non_hub in ("field", "combat", "unknown", ""):
            assert vision_session._should_allow_score_hub_static_frozen_screen(
                snap_frozen, score_run=run, zone_kind=non_hub, frame=atlas_pair[0],
                zone="HideoutShrine:1", now=20.0, raw=atlas_pair[1],
            ) is False
        assert vision_session._should_allow_score_hub_static_frozen_screen(
            snap_frozen, score_run=None, zone_kind="hideout", frame=atlas_pair[0],
            zone="HideoutShrine:1", now=20.0, raw=atlas_pair[1],
        ) is False
        assert vision_session._should_allow_score_hub_static_frozen_screen(
            snap_hung, score_run=run, zone_kind="hideout", frame=atlas_pair[0],
            zone="HideoutShrine:1", now=20.0, raw=atlas_pair[1],
        ) is False

        assert run.reader.frame is sentinel_frame
        assert run.reader.original is sentinel_frame
        assert run.reader.captured == 12.5
        assert run.reader.missing_mark is True
        assert run.atlas_progress.requested is False
        assert run.atlas_progress._missing_since == 3.25
        assert run.supply.last_frame == 9.0
        assert run.book.private_hub == "HideoutShrine:1"

        from play_runtime import vision_waystone_supply as supply_mod
        orig_combined = supply_mod._combined_shop
        orig_dialog = supply_mod._dialog_rows
        try:
            supply_mod._combined_shop = lambda *_a, **_k: True
            supply_mod._dialog_rows = lambda *_a, **_k: ()
            run.book.supplied = False
            assert vision_session._should_allow_score_hub_static_frozen_screen(
                snap_frozen, score_run=run, zone_kind="hideout", frame=floor_frame,
                zone="HideoutShrine:1", now=20.0, raw=floor_frame,
            ) is True
            assert vision_session._should_allow_score_hub_static_frozen_screen(
                snap_frozen, score_run=run, zone_kind="hideout", frame=floor_frame,
                zone="HideoutOther:9", now=20.0, raw=floor_frame,
            ) is False
            run.book.supplied = True
            assert vision_session._should_allow_score_hub_static_frozen_screen(
                snap_frozen, score_run=run, zone_kind="hideout", frame=floor_frame,
                zone="HideoutShrine:1", now=20.0, raw=floor_frame,
            ) is False

            supply_mod._combined_shop = lambda *_a, **_k: False
            supply_mod._dialog_rows = lambda *_a, **_k: [dict(text="도리아니", x=10, y=10, w=30, h=10)]
            run.book.supplied = False
            assert vision_session._should_allow_score_hub_static_frozen_screen(
                snap_frozen, score_run=run, zone_kind="hideout", frame=floor_frame,
                zone="HideoutShrine:1", now=20.0, raw=floor_frame,
            ) is True
            run.book.supplied = True
            assert vision_session._should_allow_score_hub_static_frozen_screen(
                snap_frozen, score_run=run, zone_kind="hideout", frame=floor_frame,
                zone="HideoutShrine:1", now=20.0, raw=floor_frame,
            ) is False
        finally:
            supply_mod._combined_shop = orig_combined
            supply_mod._dialog_rows = orig_dialog
    finally:
        run.close()













