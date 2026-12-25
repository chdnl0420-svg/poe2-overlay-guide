import json

from play_runtime.vision_passive_tree import (
    ExperimentOutcome,
    MapPerformanceMetrics,
    PassiveBuildResearcher,
    PassiveNode,
    PassivePlanAction,
    PassiveTreeState,
    ResearchAxis,
    WeaponSetScope,
    format_passive_research_summary_line,
    summarize_passive_research_progress,
)


def test_unspent_points_prioritize_allocation_on_diagnosed_axis(tmp_path):
    researcher = PassiveBuildResearcher(root=tmp_path)
    state = PassiveTreeState(
        in_hideout=True,
        gold=20000,
        unspent_points=2,
        candidate_nodes=(
            PassiveNode("n_dps_1", "공격 피해 증가", "dps"),
            PassiveNode("n_def_1", "최대 생명력 증가", "defense"),
            PassiveNode("n_def_2", "회피 및 방어도", "defense"),
        ),
    )
    # Deaths > 0 -> diagnoses DEFENSE axis
    baseline = MapPerformanceMetrics(clear_time_sec=140.0, deaths=1, hits_taken=18, dps_estimate=60000.0)
    plan = researcher.plan_next_experiment(state, baseline, scope=WeaponSetScope.MAIN)

    assert plan.blocked_reason is None
    assert plan.action == PassivePlanAction.ALLOCATE_NODES
    assert plan.axis == ResearchAxis.DEFENSE
    assert plan.allocate_node_ids == ("n_def_1", "n_def_2")
    assert plan.refund_node_ids == ()
    assert plan.estimated_gold_cost == 0


def test_gold_safety_budget_blocks_refund_when_below_reserve(tmp_path):
    researcher = PassiveBuildResearcher(root=tmp_path, min_reserve_gold=5000, min_reserve_ratio=0.30)
    state = PassiveTreeState(
        in_hideout=True,
        gold=5500,  # Refunding 1 node (1000g) leaves 4500g < 5000g safety reserve!
        refund_cost_per_node=1000,
        unspent_points=0,
        allocated_nodes=(PassiveNode("n_old_1", "이동 속도 소노드", "clear_speed"),),
        candidate_nodes=(PassiveNode("n_def_1", "생명력 노드", "defense"),),
    )
    baseline = MapPerformanceMetrics(clear_time_sec=150.0, deaths=1, hits_taken=20)
    plan = researcher.plan_next_experiment(state, baseline)

    assert plan.action == PassivePlanAction.NOOP
    assert plan.blocked_reason == "gold_budget_protected"
    assert researcher.snapshot()["blocked_count"] == 1


def test_protected_core_nodes_cannot_be_refunded(tmp_path):
    researcher = PassiveBuildResearcher(root=tmp_path)
    state = PassiveTreeState(
        in_hideout=True,
        gold=100000,
        refund_cost_per_node=1000,
        unspent_points=0,
        allocated_nodes=(
            PassiveNode("asc_1", "데드아이 순풍", "dps", is_ascendancy=True),
            PassiveNode("ks_1", "핵심 키스톤", "clear_speed", is_keystone=True),
            PassiveNode("lock_1", "잠금 코어 노드", "dps", locked=True),
            PassiveNode("prot_1", "보호 지정 노드", "dps"),
        ),
        candidate_nodes=(PassiveNode("n_def_1", "최대 생명력", "defense"),),
        protected_node_ids=("prot_1",),
    )
    baseline = MapPerformanceMetrics(clear_time_sec=140.0, deaths=1, hits_taken=16)
    plan = researcher.plan_next_experiment(state, baseline)
    assert plan.action == PassivePlanAction.NOOP
    assert plan.blocked_reason == "protected_node_forbidden"

    # Explicit attempt to refund ascendancy node must also be hard-blocked
    plan2 = researcher.plan_next_experiment(state, baseline, explicit_refund_ids=("asc_1",))
    assert plan2.action == PassivePlanAction.NOOP
    assert plan2.blocked_reason == "protected_node_forbidden"


def test_ab_evaluation_adopts_improvement_and_writes_jsonl_summary(tmp_path):
    researcher = PassiveBuildResearcher(root=tmp_path)
    state = PassiveTreeState(
        in_hideout=True,
        gold=80000,
        refund_cost_per_node=1000,
        unspent_points=0,
        allocated_nodes=(
            PassiveNode("n_old_1", "불필요 유틸", "utility"),
            PassiveNode("n_old_2", "불필요 유틸2", "utility"),
        ),
        candidate_nodes=(
            PassiveNode("n_spd_1", "투사체 속도", "clear_speed"),
            PassiveNode("n_spd_2", "이동 속도", "clear_speed"),
        ),
    )
    baseline = MapPerformanceMetrics(clear_time_sec=210.0, deaths=0, hits_taken=5, dps_estimate=70000.0, currency_gained=2.0)
    plan = researcher.plan_next_experiment(state, baseline)
    assert plan.action == PassivePlanAction.REFUND_AND_REALLOCATE
    assert len(plan.refund_node_ids) == 2

    # Post-change: faster clear, 0 deaths, higher currency -> ADOPTED + reward
    after = MapPerformanceMetrics(clear_time_sec=145.0, deaths=0, hits_taken=4, dps_estimate=85000.0, currency_gained=4.0)
    res = researcher.evaluate_experiment(plan, after)
    assert res.outcome == ExperimentOutcome.ADOPTED
    assert res.score_delta > 0.0
    assert res.reward_points > 0.0
    assert res.rollback_plan is None

    # Verify atomic JSONL log & Korean summary
    rows = [json.loads(ln) for ln in researcher.log_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["outcome"] == "adopted"

    summary = summarize_passive_research_progress(tmp_path)
    assert summary["total"] == 1 and summary["adopted"] == 1 and summary["rolled_back"] == 0
    line = format_passive_research_summary_line(tmp_path)
    assert "패시브 빌드 연구" in line and "채택 1" in line


def test_ab_regression_or_death_triggers_auto_rollback_and_blacklist(tmp_path):
    researcher = PassiveBuildResearcher(root=tmp_path)
    state = PassiveTreeState(
        in_hideout=True,
        gold=80000,
        refund_cost_per_node=1000,
        unspent_points=0,
        allocated_nodes=(PassiveNode("n_def_old", "방어 소노드", "defense"),),
        candidate_nodes=(PassiveNode("n_dps_new", "공격 소노드", "dps"),),
    )
    baseline = MapPerformanceMetrics(clear_time_sec=140.0, deaths=0, hits_taken=4, dps_estimate=40000.0, currency_gained=2.0)
    plan = researcher.plan_next_experiment(state, baseline)
    assert plan.action == PassivePlanAction.REFUND_AND_REALLOCATE
    assert plan.refund_node_ids == ("n_def_old",)
    assert plan.allocate_node_ids == ("n_dps_new",)

    # After swap: higher DPS, BUT player died once -> MUST trigger auto-rollback + blacklist!
    after_death = MapPerformanceMetrics(clear_time_sec=120.0, deaths=1, hits_taken=10, dps_estimate=90000.0, currency_gained=3.0)
    res = researcher.evaluate_experiment(plan, after_death)
    assert res.outcome == ExperimentOutcome.ROLLBACK_REQUIRED
    assert res.reward_points < 0.0
    assert res.rollback_plan is not None
    assert res.rollback_plan.action == PassivePlanAction.ROLLBACK_REQUIRED
    # Rollback reverses the swap: refunds newly allocated and restores original refunded node
    assert res.rollback_plan.refund_node_ids == ("n_dps_new",)
    assert res.rollback_plan.allocate_node_ids == ("n_def_old",)
    assert researcher.is_combo_blacklisted(plan.combo_key) is True

    # Retrying the same combo must be blocked by blacklist (including across researcher restart)
    reloaded = PassiveBuildResearcher(root=tmp_path)
    retry = reloaded.plan_next_experiment(state, baseline)
    assert retry.action == PassivePlanAction.NOOP
    assert retry.blocked_reason == "blacklisted_combo"


def test_weapon_set_1_and_2_separate_allocation_cap_guard_and_independent_ab(tmp_path):
    researcher = PassiveBuildResearcher(root=tmp_path)

    # 1) Weapon Set 1 (mapping/AoE clear_speed) vs Weapon Set 2 (boss single-target DPS)
    state = PassiveTreeState(
        in_hideout=True,
        gold=100000,
        refund_cost_per_node=1000,
        weapon_set_1_points=2,
        weapon_set_2_points=2,
        weapon_set_1_candidates=(
            PassiveNode("ws1_aoe_1", "광역 범위", "clear_speed", weapon_set_role="weapon_set_1"),
            PassiveNode("ws1_spd_2", "이동 속도", "clear_speed", weapon_set_role="weapon_set_1"),
        ),
        weapon_set_2_candidates=(
            PassiveNode("ws2_boss_1", "보스 단일 피해", "dps", weapon_set_role="weapon_set_2"),
            PassiveNode("ws2_curse_2", "저주 효과", "dps", weapon_set_role="weapon_set_2"),
        ),
        weapon_set_point_cap=24,
    )
    base_map = MapPerformanceMetrics(clear_time_sec=165.0, deaths=0, dps_estimate=60000.0, boss_dps_estimate=55000.0, currency_gained=2.0)

    plan_ws1 = researcher.plan_next_experiment(state, base_map, scope=WeaponSetScope.WEAPON_SET_1)
    assert plan_ws1.action == PassivePlanAction.ALLOCATE_WEAPON_SET_1
    assert plan_ws1.allocate_node_ids == ("ws1_aoe_1", "ws1_spd_2")

    plan_ws2 = researcher.plan_next_experiment(state, base_map, scope=WeaponSetScope.WEAPON_SET_2)
    assert plan_ws2.action == PassivePlanAction.ALLOCATE_WEAPON_SET_2
    assert plan_ws2.allocate_node_ids == ("ws2_boss_1", "ws2_curse_2")

    # Independent A/B: WS1 improves mapping clear speed -> ADOPTED
    res_ws1 = researcher.evaluate_experiment(
        plan_ws1,
        MapPerformanceMetrics(clear_time_sec=120.0, deaths=0, dps_estimate=62000.0, boss_dps_estimate=55000.0, currency_gained=4.0),
    )
    assert res_ws1.outcome == ExperimentOutcome.ADOPTED

    # Independent A/B: WS2 boss DPS drops -> ROLLBACK_REQUIRED & blacklisted only for WS2
    res_ws2 = researcher.evaluate_experiment(
        plan_ws2,
        MapPerformanceMetrics(clear_time_sec=165.0, deaths=0, dps_estimate=58000.0, boss_dps_estimate=42000.0, currency_gained=2.0),
    )
    assert res_ws2.outcome == ExperimentOutcome.ROLLBACK_REQUIRED
    assert res_ws2.rollback_plan is not None
    assert res_ws2.rollback_plan.scope == WeaponSetScope.WEAPON_SET_2
    assert researcher.is_combo_blacklisted(plan_ws2.combo_key) is True
    assert researcher.is_combo_blacklisted(plan_ws1.combo_key) is False

    # 2) Hard Weapon Set Point Cap (24 points) MUST block over-allocation
    full_ws1_nodes = tuple(PassiveNode(f"ws1_n{i}", f"노드{i}", "clear_speed") for i in range(24))
    capped_state = PassiveTreeState(
        in_hideout=True,
        gold=100000,
        weapon_set_1_points=2,
        weapon_set_1_allocated=full_ws1_nodes,
        weapon_set_1_candidates=(PassiveNode("ws1_overflow", "초과 노드", "clear_speed"),),
        weapon_set_point_cap=24,
    )
    plan_cap = researcher.plan_next_experiment(capped_state, base_map, scope=WeaponSetScope.WEAPON_SET_1)
    assert plan_cap.action == PassivePlanAction.NOOP
    assert plan_cap.blocked_reason == "weapon_set_cap_exceeded"

    # 3) Summary includes Weapon Set I / II counts
    line = format_passive_research_summary_line(tmp_path)
    assert "무기I 1" in line and "무기II 1" in line


def test_vision_session_records_passive_research_status(tmp_path):
    from play_runtime import vision_session

    assert vision_session._PassiveBuildResearcher is not None
    assert vision_session._summarize_passive_research is not None
    diag = vision_session._SessionDiag(tmp_path, preview=False, practice=True)
    diag.record_passive_research({"total": 2, "adopted": 1, "rolled_back": 1})
    with diag._lock:
        payload = diag._build_status_payload_locked()
    assert payload["passive_research"] == {"total": 2, "adopted": 1, "rolled_back": 1}


def test_exploration_mode_unlocks_strategy_freedom_while_keeping_hard_floors(tmp_path):
    researcher = PassiveBuildResearcher(root=tmp_path, exploration_mode=True, max_refund_nodes=5)
    allocs = tuple(PassiveNode(f"old_{i}", f"기존{i}", "utility") for i in range(5))
    cands = tuple(PassiveNode(f"new_{i}", f"신규{i}", "clear_speed") for i in range(5))
    # Gold 5500 is enough for 5000 cost even though < 30% reserve -> allowed in exploration_mode!
    state = PassiveTreeState(
        in_hideout=True,
        gold=5500,
        refund_cost_per_node=1000,
        allocated_nodes=allocs,
        candidate_nodes=cands,
    )
    baseline = MapPerformanceMetrics(clear_time_sec=200.0, deaths=0, dps_estimate=50000.0, currency_gained=1.0)
    plan = researcher.plan_next_experiment(state, baseline)
    assert plan.blocked_reason is None
    assert plan.action == PassivePlanAction.REFUND_AND_REALLOCATE
    assert len(plan.refund_node_ids) == 5

    # Hard affordability floor: gold < cost MUST still be blocked
    broke_state = PassiveTreeState(
        in_hideout=True,
        gold=2000,
        refund_cost_per_node=1000,
        allocated_nodes=allocs,
        candidate_nodes=cands,
    )
    plan_broke = researcher.plan_next_experiment(broke_state, baseline)
    assert plan_broke.action == PassivePlanAction.NOOP
    assert plan_broke.blocked_reason == "insufficient_gold"


def test_load_passive_tree_ui_anchors_bundle():
    from play_runtime.vision_passive_tree import load_passive_tree_ui_anchors

    anc = load_passive_tree_ui_anchors()
    assert anc["passive_tree"]["hotkey"] == "p"
    assert "toggle_arrow_window_norm" in anc["passive_tree"]["weapon_set_1_toggle"]
    assert "toggle_arrow_window_norm" in anc["passive_tree"]["weapon_set_2_toggle"]
    assert anc["refund_npc"]["actual_hideout_refund_npc"] == "도리아니"
    assert "passive_refund_option_window_norm" in anc["refund_npc"]["dialogue_menu"]
    assert "gold_row_window_norm" in anc["refund_npc"]["refund_tree_ui"]


