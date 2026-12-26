import json
from pathlib import Path

import pytest

from play_runtime.vision_build_rl import BuildRLRuntime, BuildStateFeatures
from play_runtime.vision_hideout_executor import build_hideout_action_steps
from play_runtime.vision_performance_events import (
    VisionPerformanceEventCollector,
    events_path,
)
from play_runtime.vision_trade_rl import TradeRLRuntime, TradeStateFeatures


def _read_rows(root: Path) -> list[dict]:
    path = events_path(root)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_trade_craft_verified_success_loss_and_dedup(tmp_path):
    wall = [1700001000.0]
    mono = [100.0]
    collector = VisionPerformanceEventCollector(
        tmp_path,
        session_id="sess_tc_1",
        pure_vision_ai=True,
        active=True,
        model_id="m_tc",
        clock=lambda: wall[0],
        mono_clock=lambda: mono[0],
    )
    trade_rt = TradeRLRuntime(tmp_path, seed=7)
    t_state = TradeStateFeatures(True, 0.8, 0.4, 0.6, 0.7, 0.5, True)

    t1 = collector.note_trade_craft_attempt_acked(
        action="list_on_angie_market",
        action_id="tc_act_1",
        step_label="confirm_trade_listing",
        acked=True,
        zone_key="hideout",
        zone_kind="hideout",
    )
    t2 = collector.note_trade_craft_attempt_acked(
        action="craft_upgrade_or_profit",
        action_id="tc_act_2",
        step_label="apply_craft_currency",
        acked=True,
        zone_key="hideout",
        zone_kind="hideout",
    )
    assert t1 is not None and t2 is not None and t1 != t2
    assert (
        collector.note_trade_craft_attempt_acked(
            action="list_on_angie_market",
            action_id="tc_act_1",
            step_label="confirm_trade_listing",
            acked=True,
            zone_key="hideout",
            zone_kind="hideout",
        )
        is None
    )

    wall[0] += 2.0
    craft_proof = {
        "verified": True,
        "event_id": "craft_ev_1",
        "kind": "craft_completed",
        "net_profit": 4.5,
        "session_id": "sess_tc_1",
        "action_id": "tc_act_2",
    }
    res2 = collector.observe_trade_craft_outcome(
        action_id="tc_act_2",
        executed_action="craft_upgrade_or_profit",
        reward_evidence=craft_proof,
    )
    assert res2 is not None
    assert res2["trial_id"] == t2
    assert res2["axis"] == "trade_craft_rl"
    assert res2["outcome"] == "success"
    assert res2["evidence"] == "crafted"

    dec = trade_rt.decide(t_state, greedy=True)
    assert dec.action == "craft_upgrade_or_profit"
    rt_res = trade_rt.observe_outcome(executed_action="craft_upgrade_or_profit", reward_evidence=craft_proof)
    assert rt_res is not None and rt_res["reward"] > 0.0

    wall[0] += 3.0
    res1 = collector.observe_trade_craft_outcome(
        action_id="tc_act_1",
        executed_action="list_on_angie_market",
        reward_evidence={
            "verified": True,
            "event_id": "trade_ev_1",
            "kind": "trade_completed",
            "net_profit": 2.0,
            "session_id": "sess_tc_1",
            "action_id": "tc_act_1",
        },
    )
    assert res1 is not None
    assert res1["trial_id"] == t1
    assert res1["outcome"] == "success"
    assert res1["evidence"] == "settled"

    t3 = collector.note_trade_craft_attempt_acked(
        action="search_trade_upgrade",
        action_id="tc_act_3",
        step_label="confirm_trade_purchase",
        acked=True,
        zone_key="hideout",
        zone_kind="hideout",
    )
    assert t3 is not None
    wall[0] += 1.0
    loss_res = collector.observe_trade_craft_outcome(
        trial_id=t3,
        executed_action="search_trade_upgrade",
        reward_evidence={
            "verified": True,
            "event_id": "trade_loss_1",
            "kind": "trade_completed",
            "net_profit": -3.0,
            "session_id": "sess_tc_1",
            "action_id": "tc_act_3",
        },
    )
    assert loss_res is not None
    assert loss_res["outcome"] == "failure"
    assert loss_res["evidence"] == "loss"

    t4 = collector.note_trade_craft_attempt_acked(
        action="list_on_angie_market",
        action_id="tc_act_4",
        step_label="confirm_trade_listing",
        acked=True,
        zone_key="hideout",
        zone_kind="hideout",
    )
    assert t4 is not None
    assert (
        collector.observe_trade_craft_outcome(
            trial_id=t4,
            executed_action="list_on_angie_market",
            reward_evidence={
                "verified": True,
                "event_id": "trade_ev_1",
                "kind": "trade_completed",
                "net_profit": 2.0,
                "session_id": "sess_tc_1",
                "action_id": "tc_act_4",
            },
        )
        is None
    )

    reloaded = VisionPerformanceEventCollector(
        tmp_path,
        session_id="sess_tc_2",
        pure_vision_ai=True,
        active=True,
        model_id="m_tc",
    )
    t5 = reloaded.note_trade_craft_attempt_acked(
        action="craft_upgrade_or_profit",
        action_id="tc_act_5",
        step_label="confirm_craft",
        acked=True,
        zone_key="hideout",
        zone_kind="hideout",
    )
    assert t5 is not None
    assert (
        reloaded.observe_trade_craft_outcome(
            trial_id=t5,
            executed_action="craft_upgrade_or_profit",
            reward_evidence={
                "verified": True,
                "event_id": "craft_ev_1",
                "kind": "craft_completed",
                "net_profit": 4.5,
                "session_id": "sess_tc_2",
                "action_id": "tc_act_5",
            },
        )
        is None
    )


def test_build_research_verified_upgrade_regression_and_dedup(tmp_path):
    wall = [1700002000.0]
    collector = VisionPerformanceEventCollector(
        tmp_path,
        session_id="sess_br_1",
        pure_vision_ai=True,
        active=True,
        model_id="m_br",
        clock=lambda: wall[0],
    )
    build_rt = BuildRLRuntime(tmp_path, seed=11)
    b_state = BuildStateFeatures(True, 0.5, 0.4, 0.3, 0.5, 0.5, 0.5)

    b1 = collector.note_build_research_attempt_acked(
        action="invest_defense_passive",
        action_id="br_act_1",
        step_label="allocate_passive_node",
        acked=True,
        zone_key="hideout",
        zone_kind="hideout",
    )
    b2 = collector.note_build_research_attempt_acked(
        action="tune_weapon_set_split",
        action_id="br_act_2",
        step_label="equip_bow_upgrade",
        acked=True,
        zone_key="hideout",
        zone_kind="hideout",
    )
    assert b1 is not None and b2 is not None and b1 != b2

    passive_proof = {
        "verified": True,
        "event_id": "passive_ev_1",
        "kind": "passive_allocated",
        "session_id": "sess_br_1",
        "action_id": "br_act_1",
    }
    wall[0] += 5.0
    up1 = collector.observe_build_research_outcome(
        action_id="br_act_1",
        executed_action="invest_defense_passive",
        reward_evidence=passive_proof,
        clear_speed_delta=0.0,
        survival_delta=0.25,
    )
    assert up1 is not None
    assert up1["axis"] == "build_research_rl"
    assert up1["outcome"] == "success"
    assert up1["evidence"] == "upgrade"

    dec = build_rt.decide(b_state, greedy=True)
    assert dec.action == "invest_defense_passive"
    rt_res = build_rt.observe_outcome(
        executed_action="invest_defense_passive",
        reward_evidence=passive_proof,
        survival_delta=0.25,
    )
    assert rt_res is not None and rt_res["reward"] > 0.0

    wall[0] += 5.0
    reg2 = collector.observe_build_research_outcome(
        action_id="br_act_2",
        executed_action="tune_weapon_set_split",
        reward_evidence={
            "verified": True,
            "event_id": "equip_ev_1",
            "kind": "build_equipped",
            "session_id": "sess_br_1",
            "action_id": "br_act_2",
        },
        clear_speed_delta=-0.20,
        survival_delta=0.05,
    )
    assert reg2 is not None
    assert reg2["outcome"] == "failure"
    assert reg2["evidence"] == "regression"

    b3 = collector.note_build_research_attempt_acked(
        action="invest_offense_passive",
        action_id="br_act_3",
        step_label="allocate_passive_node",
        acked=True,
        zone_key="hideout",
        zone_kind="hideout",
    )
    assert b3 is not None
    assert (
        collector.observe_build_research_outcome(
            trial_id=b3,
            executed_action="invest_offense_passive",
            reward_evidence={
                "verified": True,
                "event_id": "passive_ev_1",
                "kind": "passive_allocated",
                "session_id": "sess_br_1",
                "action_id": "br_act_3",
            },
            clear_speed_delta=0.30,
        )
        is None
    )


def test_missing_spoofed_and_mismatched_evidence_yield_unknown_no_credit(tmp_path):
    collector = VisionPerformanceEventCollector(
        tmp_path,
        session_id="sess_bad_1",
        pure_vision_ai=True,
        active=True,
        model_id="m_bad",
    )
    other_session = VisionPerformanceEventCollector(
        tmp_path,
        session_id="sess_bad_2",
        pure_vision_ai=True,
        active=True,
        model_id="m_bad",
    )

    bad_trade_cases = [
        ("list_on_angie_market", None),
        ("list_on_angie_market", {"verified": 1, "event_id": "e1", "kind": "trade_completed", "net_profit": 2}),
        ("list_on_angie_market", {"verified": False, "event_id": "e2", "kind": "trade_completed", "net_profit": 2}),
        ("list_on_angie_market", {"verified": True, "event_id": " ", "kind": "trade_completed", "net_profit": 2}),
        (
            "list_on_angie_market",
            {"verified": True, "event_id": "C:\\Users\\x\\KakaoClient.txt", "kind": "trade_completed", "net_profit": 2},
        ),
        ("list_on_angie_market", {"verified": True, "event_id": "e3", "kind": "craft_completed", "net_profit": 2}),
        ("list_on_angie_market", {"verified": True, "event_id": "e4", "kind": "field_pickup", "net_profit": 2}),
        ("list_on_angie_market", {"verified": True, "event_id": "e5", "kind": "trade_completed", "net_profit": 0}),
        ("list_on_angie_market", {"verified": True, "event_id": "e6", "kind": "trade_completed", "net_profit": True}),
        ("list_on_angie_market", {"verified": True, "event_id": "e7", "kind": "trade_completed", "net_profit": float("nan")}),
        ("list_on_angie_market", {"verified": True, "event_id": "e8", "kind": "trade_completed", "net_profit": "5"}),
        (
            "search_trade_upgrade",
            {"verified": True, "event_id": "e9", "kind": "trade_completed", "net_profit": 3},
        ),
        (
            "list_on_angie_market",
            {"verified": True, "event_id": "e10", "kind": "trade_completed", "net_profit": 3, "session_id": "sess_other"},
        ),
        (
            "list_on_angie_market",
            {"verified": True, "event_id": "e11", "kind": "trade_completed", "net_profit": 3, "action_id": "wrong_id"},
        ),
    ]
    for idx, (exec_act, ev) in enumerate(bad_trade_cases):
        aid = f"bad_t_{idx}"
        tid = collector.note_trade_craft_attempt_acked(
            action="list_on_angie_market",
            action_id=aid,
            step_label="confirm_trade_listing",
            acked=True,
            zone_key="hideout",
            zone_kind="hideout",
        )
        assert tid is not None
        assert (
            other_session.observe_trade_craft_outcome(
                trial_id=tid,
                executed_action="list_on_angie_market",
                reward_evidence={"verified": True, "event_id": f"cross_{idx}", "kind": "trade_completed", "net_profit": 10},
            )
            is None
        )
        res = collector.observe_trade_craft_outcome(
            action_id=aid,
            executed_action=exec_act,
            reward_evidence=ev,
        )
        assert res is not None
        assert res["outcome"] == "unknown"
        assert res["evidence"] == "unconfirmed"

    bad_build_cases = [
        ("invest_offense_passive", None, 0.3, 0.0, False, False),
        (
            "invest_offense_passive",
            {"verified": 1, "event_id": "b1", "kind": "passive_allocated"},
            0.3,
            0.0,
            False,
            False,
        ),
        (
            "invest_offense_passive",
            {"verified": True, "event_id": "b2", "kind": "build_equipped"},
            0.3,
            0.0,
            False,
            False,
        ),
        (
            "invest_defense_passive",
            {"verified": True, "event_id": "b3", "kind": "passive_allocated"},
            0.3,
            0.0,
            False,
            False,
        ),
        (
            "invest_offense_passive",
            {"verified": True, "event_id": "b4", "kind": "passive_allocated"},
            0.0,
            0.0,
            False,
            False,
        ),
        (
            "invest_offense_passive",
            {"verified": True, "event_id": "b5", "kind": "passive_allocated"},
            True,
            0.0,
            False,
            False,
        ),
        (
            "invest_offense_passive",
            {"verified": True, "event_id": "b6", "kind": "passive_allocated"},
            float("inf"),
            0.0,
            False,
            False,
        ),
        (
            "invest_offense_passive",
            {"verified": True, "event_id": "b7", "kind": "passive_allocated"},
            None,
            None,
            False,
            False,
        ),
        (
            "invest_offense_passive",
            {"verified": True, "event_id": "b8", "kind": "passive_allocated"},
            0.2,
            0.0,
            True,
            False,
        ),
        (
            "invest_offense_passive",
            {"verified": True, "event_id": "b9", "kind": "passive_allocated", "session_id": "sess_other"},
            0.2,
            0.1,
            False,
            False,
        ),
    ]
    for idx, (exec_act, ev, cs_d, sv_d, d_inc, cs_reg) in enumerate(bad_build_cases):
        aid = f"bad_b_{idx}"
        tid = collector.note_build_research_attempt_acked(
            action="invest_offense_passive",
            action_id=aid,
            step_label="allocate_passive_node",
            acked=True,
            zone_key="hideout",
            zone_kind="hideout",
        )
        assert tid is not None
        res = collector.observe_build_research_outcome(
            action_id=aid,
            executed_action=exec_act,
            reward_evidence=ev,
            clear_speed_delta=cs_d,
            survival_delta=sv_d,
            death_rate_increased=d_inc,
            clear_speed_regressed=cs_reg,
        )
        assert res is not None
        assert res["outcome"] == "unknown"
        assert res["evidence"] == "unconfirmed"

    rows = _read_rows(tmp_path)
    finals = [r for r in rows if r["outcome"] != "pending"]
    assert all(r["outcome"] == "unknown" and r["evidence"] == "unconfirmed" for r in finals)
    raw = events_path(tmp_path).read_text(encoding="utf-8")
    assert "KakaoClient" not in raw


def test_noop_guard_blocks_non_substantive_actions_ui_steps_and_disabled_collector(tmp_path):
    disabled_a = VisionPerformanceEventCollector(tmp_path, session_id="s_off_1", pure_vision_ai=False, active=True)
    disabled_b = VisionPerformanceEventCollector(tmp_path, session_id="s_off_2", pure_vision_ai=True, active=False)
    for col in (disabled_a, disabled_b):
        assert (
            col.note_trade_craft_attempt_acked(
                action="list_on_angie_market",
                step_label="confirm_trade_listing",
                acked=True,
                zone_key="hideout",
                zone_kind="hideout",
            )
            is None
        )
        assert (
            col.note_build_research_attempt_acked(
                action="invest_offense_passive",
                step_label="allocate_passive_node",
                acked=True,
                zone_key="hideout",
                zone_kind="hideout",
            )
            is None
        )
    assert not events_path(tmp_path).exists()

    collector = VisionPerformanceEventCollector(
        tmp_path,
        session_id="sess_guard_1",
        pure_vision_ai=True,
        active=True,
        model_id="m_guard",
    )

    for bad_action in ("hold_currency", "skip_trade", "skip", "stash_loot", "restock_waystones", "fake_trade", ""):
        assert (
            collector.note_trade_craft_attempt_acked(
                action=bad_action,
                step_label="confirm_trade_listing",
                acked=True,
                zone_key="hideout",
                zone_kind="hideout",
            )
            is None
        )

    for bad_action in ("keep_current_build", "skip", "stash_loot", "restock_waystones", "fake_build", ""):
        assert (
            collector.note_build_research_attempt_acked(
                action=bad_action,
                step_label="allocate_passive_node",
                acked=True,
                zone_key="hideout",
                zone_kind="hideout",
            )
            is None
        )

    ui_steps = (
        "open_trade_search",
        "close_trade_search",
        "open_angie_market",
        "close_angie_market_x",
        "open_passive_tree",
        "close_passive_tree",
        "toggle_weapon_set_arrow",
        "lookup_price",
        "select_tab",
        "timer_tick",
        "queued",
        "hideout_checklist",
        "stash_loot",
        "restock_waystones",
        "",
    )
    for step_label in ui_steps:
        assert (
            collector.note_trade_craft_attempt_acked(
                action="list_on_angie_market",
                step_label=step_label,
                acked=True,
                zone_key="hideout",
                zone_kind="hideout",
            )
            is None
        )
        assert (
            collector.note_build_research_attempt_acked(
                action="tune_weapon_set_split",
                step_label=step_label,
                acked=True,
                zone_key="hideout",
                zone_kind="hideout",
            )
            is None
        )

    assert (
        collector.note_trade_craft_attempt_acked(
            action="list_on_angie_market",
            step_label="confirm_trade_listing",
            acked=False,
            zone_key="hideout",
            zone_kind="hideout",
        )
        is None
    )
    assert (
        collector.note_build_research_attempt_acked(
            action="invest_offense_passive",
            step_label="allocate_passive_node",
            acked=True,
            zone_key="map_strand",
            zone_kind="field",
        )
        is None
    )

    for axis, action in (
        ("trade_rl", "search_trade_upgrade"),
        ("trade_rl", "list_on_angie_market"),
        ("build_rl", "invest_offense_passive"),
        ("build_rl", "invest_defense_passive"),
        ("build_rl", "tune_weapon_set_split"),
    ):
        for step in build_hideout_action_steps(axis, action, is_hideout=True):
            if axis == "trade_rl":
                assert (
                    collector.note_trade_craft_attempt_acked(
                        action=action,
                        step_label=step.label,
                        acked=True,
                        zone_key="hideout",
                        zone_kind="hideout",
                    )
                    is None
                )
            else:
                assert (
                    collector.note_build_research_attempt_acked(
                        action=action,
                        step_label=step.label,
                        acked=True,
                        zone_key="hideout",
                        zone_kind="hideout",
                    )
                    is None
                )

    assert _read_rows(tmp_path) == []

    open_tid = collector.note_trade_craft_attempt_acked(
        action="craft_upgrade_or_profit",
        action_id="open_only_1",
        step_label="apply_craft_currency",
        acked=True,
        zone_key="hideout",
        zone_kind="hideout",
    )
    assert open_tid is not None
    closed = collector.end_session()
    assert len(closed) == 1
    assert closed[0]["trial_id"] == open_tid
    assert closed[0]["outcome"] == "unknown"
    assert closed[0]["evidence"] == "session_end"


def test_vision_session_hideout_block_requires_dispatch_ack_and_avoids_synthetic_credits():
    src = (Path(__file__).resolve().parent.parent / "play_runtime" / "vision_session.py").read_text(encoding="utf-8")
    start = src.index("_h_step, _h_done, _h_axis, _h_action = hideout_executor.pop_ready_step")
    end = src.index('diag.record_gate("hideout_executor_step")', start)
    block = src[start:end]
    assert "_h_dispatch_res" in block
    assert "_is_cooldown_result(_h_dispatch_res)" in block
    assert "_h_acked" in block
    assert block.index("if _h_acked and perf_events is not None:") < block.index("note_trade_craft_attempt_acked")
    assert block.index("if _h_acked and perf_events is not None:") < block.index("note_build_research_attempt_acked")
    assert "trade_rl.observe_outcome" not in block
    assert "build_rl.observe_outcome" not in block
