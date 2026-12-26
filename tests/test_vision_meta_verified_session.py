from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from play_runtime import vision_session
from play_runtime.vision_meta_rl import MetaRLDecision, MetaRLRuntime, MetaStateFeatures
from play_runtime.vision_performance_events import (
    VisionPerformanceEventCollector,
    make_evidence_id,
)


def _field_state(enemy: float = 0.4) -> MetaStateFeatures:
    return MetaStateFeatures(
        is_hideout=False,
        is_field=True,
        enemy_count_norm=enemy,
        hp_ratio=0.9,
        recent_death_rate=0.0,
        has_waystone=True,
        inventory_free_ratio=0.8,
        currency_rate_norm=0.2,
        last_axis_reward=0.0,
    )


def _hub_state() -> MetaStateFeatures:
    return MetaStateFeatures(
        is_hideout=True,
        is_field=False,
        enemy_count_norm=0.0,
        hp_ratio=1.0,
        recent_death_rate=0.0,
        has_waystone=True,
        inventory_free_ratio=0.8,
        currency_rate_norm=0.2,
        last_axis_reward=0.0,
    )


def _finalize(collector: VisionPerformanceEventCollector, axis: str, outcome: str, evidence: str, tag: str):
    opened = collector.open_trial(
        axis=axis,
        condition="cond_test",
        trial_id=f"trial_{tag}",
        evidence_id=make_evidence_id(collector.session_id, tag, "open"),
        ts=100.0,
        mono=10.0,
    )
    assert opened is not None
    return collector.finalize_trial(
        trial_id=opened["trial_id"],
        outcome=outcome,
        evidence=evidence,
        evidence_id=make_evidence_id(collector.session_id, tag, outcome, evidence),
        ts=101.0,
    )


def test_collector_enqueues_only_persisted_verified_terminal_rows(tmp_path):
    collector = VisionPerformanceEventCollector(tmp_path, session_id="sess_q1")
    assert collector._verified_terminal_seq == 0
    assert collector._verified_terminal_queue == []

    ok_row = _finalize(collector, "combat_rl", "success", "kill", "c1")
    assert ok_row is not None
    assert collector._verified_terminal_seq == 1
    assert len(collector._verified_terminal_queue) == 1
    assert collector._verified_terminal_queue[-1] == (1, ok_row)

    unk_row = _finalize(collector, "combat_rl", "unknown", "unconfirmed", "c2")
    assert unk_row is not None and unk_row["outcome"] == "unknown"
    assert collector._verified_terminal_seq == 1

    bad_ev = _finalize(collector, "combat_rl", "success", "pickup", "c3")
    assert bad_ev is not None and bad_ev["outcome"] == "unknown"
    assert collector._verified_terminal_seq == 1

    opened_fail_io = collector.open_trial(
        axis="combat_rl",
        condition="cond_test",
        trial_id="trial_io",
        ts=102.0,
        mono=12.0,
    )
    assert opened_fail_io is not None
    orig_append = collector._append_row_locked
    collector._append_row_locked = lambda row: False
    try:
        not_persisted = collector.finalize_trial(
            trial_id="trial_io",
            outcome="success",
            evidence="kill",
            evidence_id=make_evidence_id("sess_q1", "io", "kill"),
            ts=103.0,
        )
    finally:
        collector._append_row_locked = orig_append
    assert not_persisted is None
    assert collector._verified_terminal_seq == 1

    reloaded = VisionPerformanceEventCollector(tmp_path, session_id="sess_q2")
    assert reloaded._verified_terminal_seq == 0
    assert reloaded._verified_terminal_queue == []
    replay_open = reloaded.open_trial(
        axis="combat_rl",
        condition="cond_test",
        trial_id="trial_replay",
        ts=104.0,
        mono=14.0,
    )
    assert replay_open is not None
    replayed = reloaded.finalize_trial(
        trial_id="trial_replay",
        outcome="success",
        evidence="kill",
        evidence_id=ok_row["evidence_id"],
        ts=105.0,
    )
    assert replayed is None
    assert reloaded._verified_terminal_seq == 0


def test_meta_credit_selected_axis_success_failure_and_one_time_only(tmp_path):
    rt = MetaRLRuntime(tmp_path, model_hash="meta_test", seed=7)
    collector = VisionPerformanceEventCollector(tmp_path, session_id="sess_m1")
    state = {}

    dec1 = rt.decide(_field_state(), greedy=True, exclude_legacy_route=True)
    assert dec1.active and dec1.selected_axis == "combat_rl"
    vision_session._record_meta_selection(collector, dec1, state)

    row_ok = _finalize(collector, "combat_rl", "success", "kill", "kill1")
    assert row_ok is not None

    entry1 = vision_session._credit_meta_rl_from_verified_events(rt, collector, state)
    assert entry1 is not None
    assert entry1["selected_axis"] == "combat_rl"
    assert entry1["event_id"] == row_ok["evidence_id"]
    assert entry1["reward"] == 1.0
    assert entry1["prob_after"] > entry1["prob_before"]
    assert rt.snapshot()["learns"] == 1

    dup = vision_session._credit_meta_rl_from_verified_events(rt, collector, state)
    assert dup is None
    assert rt.snapshot()["learns"] == 1

    dec2 = rt.decide(_field_state(), greedy=True, exclude_legacy_route=True)
    assert dec2.active and dec2.selected_axis == "combat_rl"
    vision_session._record_meta_selection(collector, dec2, state)

    row_death = _finalize(collector, "combat_rl", "failure", "death", "death1")
    assert row_death is not None

    entry2 = vision_session._credit_meta_rl_from_verified_events(rt, collector, state)
    assert entry2 is not None
    assert entry2["selected_axis"] == "combat_rl"
    assert entry2["event_id"] == row_death["evidence_id"]
    assert entry2["reward"] == -1.0
    assert entry2["prob_after"] < entry2["prob_before"]
    assert rt.snapshot()["learns"] == 2

    rt.agent.actor_bias = [0.0, 0.0, 0.9, 0.0, 0.0]
    dec3 = rt.decide(_hub_state(), greedy=True, exclude_legacy_route=True)
    assert dec3.active and dec3.selected_axis == "atlas_loop_rl"
    vision_session._record_meta_selection(collector, dec3, state)

    row_timeout = _finalize(collector, "atlas_loop_rl", "failure", "timeout", "to1")
    assert row_timeout is not None

    entry3 = vision_session._credit_meta_rl_from_verified_events(rt, collector, state)
    assert entry3 is not None
    assert entry3["selected_axis"] == "atlas_loop_rl"
    assert entry3["event_id"] == row_timeout["evidence_id"]
    assert entry3["reward"] == -0.5
    assert entry3["prob_after"] < entry3["prob_before"]
    assert rt.snapshot()["learns"] == 3


def test_meta_credit_blocks_prior_nonselected_legacy_unknown_absent_timer_stale(tmp_path):
    rt = MetaRLRuntime(tmp_path, model_hash="meta_guard", seed=11)
    collector = VisionPerformanceEventCollector(tmp_path, session_id="sess_g1")
    state = {}

    prior_row = _finalize(collector, "combat_rl", "success", "kill", "prior_kill")
    assert prior_row is not None

    dec1 = rt.decide(_field_state(), greedy=True, exclude_legacy_route=True)
    assert dec1.selected_axis == "combat_rl"
    vision_session._record_meta_selection(collector, dec1, state)

    assert vision_session._credit_meta_rl_from_verified_events(rt, collector, state) is None

    other_row = _finalize(collector, "atlas_loop_rl", "success", "quest", "other_q")
    assert other_row is not None
    assert vision_session._credit_meta_rl_from_verified_events(rt, collector, state) is None

    unk_row = _finalize(collector, "combat_rl", "unknown", "unconfirmed", "unk1")
    assert unk_row is not None
    assert vision_session._credit_meta_rl_from_verified_events(rt, collector, state) is None

    rt.agent.actor_bias = [0.0, 0.0, 0.9, 0.0, 0.0]
    dec2 = rt.decide(_hub_state(), greedy=True, exclude_legacy_route=True)
    assert dec2.selected_axis == "atlas_loop_rl"
    vision_session._record_meta_selection(collector, dec2, state)
    assert vision_session._credit_meta_rl_from_verified_events(rt, collector, state) is None

    rt.agent.actor_bias = [1.5, 0.0, 0.0, 0.0, 0.0]
    dec_route = rt.decide(_field_state(enemy=0.0), greedy=True, exclude_legacy_route=False)
    assert dec_route.selected_axis == "route_rl"
    vision_session._record_meta_selection(collector, dec_route, state)
    route_row = _finalize(collector, "route_rl", "success", "exit", "route1")
    assert route_row is not None
    assert vision_session._credit_meta_rl_from_verified_events(rt, collector, state) is None

    assert vision_session._credit_meta_rl_from_verified_events(rt, None, state) is None
    disabled_collector = VisionPerformanceEventCollector(tmp_path, session_id="sess_off", active=False)
    assert vision_session._credit_meta_rl_from_verified_events(rt, disabled_collector, state) is None
    assert rt.snapshot()["learns"] == 0


def test_meta_credit_concise_mock_verification(tmp_path):
    collector = VisionPerformanceEventCollector(tmp_path, session_id="sess_mock")
    mock_meta = MagicMock()
    mock_meta.observe_outcome.return_value = {"reward": 1.0}
    state = {}

    vision_session._record_meta_selection(
        collector,
        MetaRLDecision(active=True, selected_axis="trade_craft_rl"),
        state,
    )
    assert vision_session._credit_meta_rl_from_verified_events(mock_meta, collector, state) is None
    mock_meta.observe_outcome.assert_not_called()

    _finalize(collector, "build_research_rl", "success", "upgrade", "wrong_axis")
    assert vision_session._credit_meta_rl_from_verified_events(mock_meta, collector, state) is None
    mock_meta.observe_outcome.assert_not_called()

    row = _finalize(collector, "trade_craft_rl", "success", "settled", "trade_ok")
    assert row is not None
    res = vision_session._credit_meta_rl_from_verified_events(mock_meta, collector, state)
    assert res == {"reward": 1.0}
    mock_meta.observe_outcome.assert_called_once_with(
        progress_reward=1.0,
        deaths_delta=0,
        credited_axis="trade_craft_rl",
        event_id=row["evidence_id"],
    )

    mock_meta.reset_mock()
    assert vision_session._credit_meta_rl_from_verified_events(mock_meta, collector, state) is None
    mock_meta.observe_outcome.assert_not_called()

    vision_session._record_meta_selection(
        collector,
        MetaRLDecision(active=False, selected_axis="trade_craft_rl", blocked_reason="esc_pressed"),
        state,
    )
    _finalize(collector, "trade_craft_rl", "success", "crafted", "blocked_dec")
    assert vision_session._credit_meta_rl_from_verified_events(mock_meta, collector, state) is None
    mock_meta.observe_outcome.assert_not_called()

    vision_session._record_meta_selection(
        collector,
        SimpleNamespace(active=True, selected_axis="build_research_rl"),
        state,
    )
    row_b = _finalize(collector, "build_research_rl", "failure", "regression", "build_reg")
    assert row_b is not None
    vision_session._credit_meta_rl_from_verified_events(mock_meta, collector, state)
    mock_meta.observe_outcome.assert_called_once_with(
        progress_reward=-0.5,
        deaths_delta=0,
        credited_axis="build_research_rl",
        event_id=row_b["evidence_id"],
    )


def test_vision_session_meta_block_uses_verified_helper_and_preserves_scheduling():
    src = Path(vision_session.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)

    meta_if = None

    def _find_meta_if(node):
        nonlocal meta_if
        if meta_if is not None:
            return
        if isinstance(node, ast.If) and isinstance(node.test, ast.BoolOp):
            names = {n.id for n in ast.walk(node.test) if isinstance(n, ast.Name)}
            if {"meta_rl", "_MetaStateFeatures"}.issubset(names):
                meta_if = node
                return
        for child in ast.iter_child_nodes(node):
            _find_meta_if(child)

    _find_meta_if(tree)
    assert meta_if is not None

    assigned_names = set()
    called_funcs = set()
    called_attrs = set()
    for node in ast.walk(meta_if):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    assigned_names.add(t.id)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                called_funcs.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                called_attrs.add(node.func.attr)

    assert "_m_prog" not in assigned_names
    assert "_m_due" in assigned_names
    assert "observe_outcome" not in called_attrs
    assert "decide" in called_attrs
    assert "_credit_meta_rl_from_verified_events" in called_funcs
    assert "_record_meta_selection" in called_funcs
