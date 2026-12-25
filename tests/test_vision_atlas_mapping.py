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

