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
