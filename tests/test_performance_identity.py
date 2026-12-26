import json
from pathlib import Path
from types import SimpleNamespace

from play_runtime import vision_performance_exam
from play_runtime.vision_atlas_mapping import AtlasMappingController, AtlasObservation
from play_runtime.vision_exit_rl import VisionExitPolicyRL
from play_runtime.vision_move_rl import VisionMovePolicyRL
from play_runtime.vision_performance_events import (
    VisionPerformanceEventCollector,
    events_path,
    stable_condition_hash,
    stable_policy_id,
)


def _read_rows(root: Path) -> list[dict]:
    path = events_path(root)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _mock_axis_runtimes():
    return (
        SimpleNamespace(snapshot=lambda: {"policy_id": "combat_p1"}),
        SimpleNamespace(snapshot=lambda: {"policy_id": "atlas_p1", "target_tier": 1}),
        SimpleNamespace(snapshot=lambda: {"policy_id": "trade_p1"}),
        SimpleNamespace(snapshot=lambda: {"policy_id": "build_p1"}),
        SimpleNamespace(snapshot=lambda: {"policy_id": "meta_p1"}),
    )


def _record_exit_trials(
    collector: VisionPerformanceEventCollector,
    *,
    area: str,
    count: int,
    success_count: int,
    mono: list[float],
    wall: list[float],
    prefix: str,
) -> None:
    for idx in range(count):
        tid = collector.note_exit_attempt_acked(
            from_zone_key=area,
            from_zone_kind="field",
            attempt_key=f"{prefix}_{idx}",
        )
        assert tid is not None
        mono[0] += 1.0
        wall[0] += 1.0
        if idx < success_count:
            collector.observe_zone_state(
                zone_key=f"{area}_next",
                zone_kind="field",
                trusted_transition=True,
                deaths_delta=0,
                transition_seq=idx + 1,
            )
        else:
            collector.observe_zone_state(
                zone_key=area,
                zone_kind="field",
                trusted_transition=False,
                deaths_delta=1,
                transition_seq=idx + 1,
            )
        mono[0] += 1.0
        wall[0] += 1.0


def _record_policy_two_sessions(
    root: Path,
    *,
    policy_id: str,
    session_prefix: str,
    area: str,
    success_per_session: int,
    condition_context,
    mono: list[float],
    wall: list[float],
) -> None:
    for s_idx in range(2):
        col = VisionPerformanceEventCollector(
            root,
            session_id=f"{session_prefix}_{s_idx}",
            pure_vision_ai=True,
            active=True,
            policy_id=policy_id,
            condition_context=condition_context,
            clock=lambda: wall[0],
            mono_clock=lambda: mono[0],
        )
        _record_exit_trials(
            col,
            area=area,
            count=10,
            success_count=success_per_session,
            mono=mono,
            wall=wall,
            prefix=f"{session_prefix}_{s_idx}",
        )
        col.end_session(wait_timeout=2.0)


def test_policy_fingerprint_includes_move_and_exit_weights_not_counters(tmp_path):
    axes = _mock_axis_runtimes()
    move_rl = VisionMovePolicyRL(tmp_path / "m1", model_hash="mh1")
    exit_rl = VisionExitPolicyRL(tmp_path / "e1", model_hash="mh1")

    fp_base = VisionPerformanceEventCollector.build_policy_fingerprint(
        axis_runtimes=axes,
        move_runtime=move_rl,
        exit_runtime=exit_rl,
    )
    fp_repeat = VisionPerformanceEventCollector.build_policy_fingerprint(
        axis_runtimes=axes,
        move_runtime=move_rl,
        exit_runtime=exit_rl,
    )
    assert fp_base == fp_repeat
    assert isinstance(fp_base, str) and len(fp_base) == 16

    move_rl.decisions += 77
    move_rl.learns += 12
    move_rl.escape_successes += 9
    move_rl.novelty_discoveries += 5
    move_rl.revisit_penalties += 3
    move_rl.last_action = "move_right"
    move_rl.last_reward = 0.3
    move_rl.policy_changed = True
    exit_rl.decisions += 40
    exit_rl.learns += 6
    exit_rl.attempts += 15
    exit_rl.transitions += 4
    exit_rl.skips += 11
    exit_rl.last_action = "click_exit"
    exit_rl.last_reward = 0.9
    exit_rl.policy_changed = True

    fp_after_counters = VisionPerformanceEventCollector.build_policy_fingerprint(
        axis_runtimes=axes,
        move_runtime=move_rl,
        exit_runtime=exit_rl,
    )
    assert fp_after_counters == fp_base

    move_rl.weights[0][0] += 0.125
    fp_move_w = VisionPerformanceEventCollector.build_policy_fingerprint(
        axis_runtimes=axes,
        move_runtime=move_rl,
        exit_runtime=exit_rl,
    )
    assert fp_move_w != fp_base

    move_rl.bias[0] += 0.25
    fp_move_b = VisionPerformanceEventCollector.build_policy_fingerprint(
        axis_runtimes=axes,
        move_runtime=move_rl,
        exit_runtime=exit_rl,
    )
    assert fp_move_b != fp_move_w

    move_rl.critic_w[0] += 0.25
    fp_move_cw = VisionPerformanceEventCollector.build_policy_fingerprint(
        axis_runtimes=axes,
        move_runtime=move_rl,
        exit_runtime=exit_rl,
    )
    assert fp_move_cw != fp_move_b

    move_rl.critic_b += 0.25
    fp_move_cb = VisionPerformanceEventCollector.build_policy_fingerprint(
        axis_runtimes=axes,
        move_runtime=move_rl,
        exit_runtime=exit_rl,
    )
    assert fp_move_cb != fp_move_cw

    exit_rl.W[0][0] += 0.125
    fp_exit_w = VisionPerformanceEventCollector.build_policy_fingerprint(
        axis_runtimes=axes,
        move_runtime=move_rl,
        exit_runtime=exit_rl,
    )
    assert fp_exit_w != fp_move_cb

    exit_rl.b[0] += 0.125
    fp_exit_b = VisionPerformanceEventCollector.build_policy_fingerprint(
        axis_runtimes=axes,
        move_runtime=move_rl,
        exit_runtime=exit_rl,
    )
    assert fp_exit_b != fp_exit_w

    exit_rl.V[0] += 0.125
    fp_exit_v = VisionPerformanceEventCollector.build_policy_fingerprint(
        axis_runtimes=axes,
        move_runtime=move_rl,
        exit_runtime=exit_rl,
    )
    assert fp_exit_v != fp_exit_b

    exit_rl.vb += 0.125
    fp_exit_vb = VisionPerformanceEventCollector.build_policy_fingerprint(
        axis_runtimes=axes,
        move_runtime=move_rl,
        exit_runtime=exit_rl,
    )
    assert fp_exit_vb != fp_exit_v

    collector = VisionPerformanceEventCollector(
        tmp_path / "run",
        session_id="sess_startup_fp",
        pure_vision_ai=True,
        active=True,
        model_id="mh1",
        policy_fingerprint=fp_exit_vb,
    )
    startup_pol = collector.policy_id
    assert startup_pol == stable_policy_id(model_id="mh1", policy_fingerprint=fp_exit_vb)

    move_rl.weights[1][1] += 1.5
    exit_rl.W[1][1] -= 1.5
    cond = stable_condition_hash(difficulty="tier_1", task="field_play", area="map_strand")
    row = collector.open_trial(axis="route_rl", condition=cond, trial_id="t_fp_1")
    assert row is not None and row["policy_id"] == startup_pol

    rows = _read_rows(tmp_path / "run")
    assert len(rows) == 1
    for val in rows[0].values():
        assert not isinstance(val, (list, dict))


def test_condition_tier_1_vs_tier_2_vs_unknown_and_target_tier_ignored(tmp_path):
    snap_state = {
        "state": "hunting_in_map",
        "current_tier": 1,
        "target_tier": 1,
        "safe_max_tier": 16,
        "best_cleared_tier": 0,
        "last_reason": "entered_field_zone",
        "cycle_id": 1,
    }
    atlas_rl_target = {"target_tier": 1}

    def ctx_fn():
        return dict(snap_state)

    c1 = VisionPerformanceEventCollector(
        tmp_path / "c1",
        session_id="sess_t1_a",
        pure_vision_ai=True,
        active=True,
        model_id="m1",
        policy_id="pol_a",
        condition_context=ctx_fn,
    )
    r_t1 = c1.open_trial(
        axis="route_rl",
        condition=stable_condition_hash(difficulty="standard", task="field_play", area="map_strand"),
        trial_id="m_t1_1",
    )
    assert r_t1 is not None

    snap_state["target_tier"] = 9
    snap_state["safe_max_tier"] = 4
    snap_state["best_cleared_tier"] = 7
    atlas_rl_target["target_tier"] = 9
    r_t1_target_changed = c1.open_trial(
        axis="route_rl",
        condition=stable_condition_hash(difficulty="standard", task="field_play", area="map_strand"),
        trial_id="m_t1_2",
    )
    assert r_t1_target_changed is not None
    assert r_t1_target_changed["condition"] == r_t1["condition"]

    snap_state["current_tier"] = 2
    r_t2 = c1.open_trial(
        axis="route_rl",
        condition=stable_condition_hash(difficulty="standard", task="field_play", area="map_strand"),
        trial_id="m_t2_1",
    )
    assert r_t2 is not None
    assert r_t2["condition"] != r_t1["condition"]

    snap_state["current_tier"] = 0
    r_unk = c1.open_trial(
        axis="route_rl",
        condition=stable_condition_hash(difficulty="standard", task="field_play", area="map_strand"),
        trial_id="m_unk_1",
    )
    assert r_unk is not None
    assert r_unk["condition"] != r_t1["condition"]
    assert r_unk["condition"] != r_t2["condition"]

    exam_t1_vs_t2 = tmp_path / "exam_t1_vs_t2"
    mono = [100.0]
    wall = [1700000000.0]
    _record_policy_two_sessions(
        exam_t1_vs_t2,
        policy_id="pol_tier1",
        session_prefix="sess_a",
        area="map_strand",
        success_per_session=3,
        condition_context=lambda: {"state": "hunting_in_map", "current_tier": 1, "last_reason": "entered_field_zone"},
        mono=mono,
        wall=wall,
    )
    _record_policy_two_sessions(
        exam_t1_vs_t2,
        policy_id="pol_tier2",
        session_prefix="sess_b",
        area="map_strand",
        success_per_session=10,
        condition_context=lambda: {"state": "hunting_in_map", "current_tier": 2, "last_reason": "entered_field_zone"},
        mono=mono,
        wall=wall,
    )
    summary_t1_t2 = vision_performance_exam.evaluate(exam_t1_vs_t2)
    assert summary_t1_t2["axes"]["route_rl"]["verdict"] == "baseline"
    assert summary_t1_t2["axes"]["route_rl"]["delta"] is None

    exam_t1_vs_unk = tmp_path / "exam_t1_vs_unk"
    _record_policy_two_sessions(
        exam_t1_vs_unk,
        policy_id="pol_tier1",
        session_prefix="sess_tu_a",
        area="map_strand",
        success_per_session=3,
        condition_context=lambda: {"state": "hunting_in_map", "current_tier": 1, "last_reason": "entered_field_zone"},
        mono=mono,
        wall=wall,
    )
    _record_policy_two_sessions(
        exam_t1_vs_unk,
        policy_id="pol_unk",
        session_prefix="sess_tu_b",
        area="map_strand",
        success_per_session=10,
        condition_context=lambda: {"state": "hunting_in_map", "current_tier": 0, "last_reason": "entered_field_zone"},
        mono=mono,
        wall=wall,
    )
    summary_t1_unk = vision_performance_exam.evaluate(exam_t1_vs_unk)
    assert summary_t1_unk["axes"]["route_rl"]["verdict"] in ("baseline", "insufficient")
    assert summary_t1_unk["axes"]["route_rl"]["delta"] is None

    exam_t1_vs_t1 = tmp_path / "exam_t1_vs_t1"
    _record_policy_two_sessions(
        exam_t1_vs_t1,
        policy_id="pol_old",
        session_prefix="sess_c",
        area="map_strand",
        success_per_session=2,
        condition_context=lambda: {"state": "hunting_in_map", "current_tier": 1, "last_reason": "entered_field_zone"},
        mono=mono,
        wall=wall,
    )
    _record_policy_two_sessions(
        exam_t1_vs_t1,
        policy_id="pol_new",
        session_prefix="sess_d",
        area="map_strand",
        success_per_session=10,
        condition_context=lambda: {"state": "hunting_in_map", "current_tier": 1, "last_reason": "entered_field_zone"},
        mono=mono,
        wall=wall,
    )
    summary_t1_t1 = vision_performance_exam.evaluate(exam_t1_vs_t1)
    assert summary_t1_t1["axes"]["route_rl"]["verdict"] == "improved"
    assert summary_t1_t1["axes"]["route_rl"]["delta"] > 0.0

    exam_unk_vs_unk = tmp_path / "exam_unk_vs_unk"
    col_u1 = VisionPerformanceEventCollector(
        exam_unk_vs_unk,
        session_id="sess_u1",
        pure_vision_ai=True,
        active=True,
        policy_id="pol_unk_old",
        condition_context=lambda: {"state": "hunting_in_map", "current_tier": 0, "last_reason": "entered_field_zone"},
        clock=lambda: wall[0],
        mono_clock=lambda: mono[0],
    )
    _record_exit_trials(col_u1, area="map_strand", count=20, success_count=5, mono=mono, wall=wall, prefix="u1")
    col_u1.end_session(wait_timeout=2.0)

    col_u2 = VisionPerformanceEventCollector(
        exam_unk_vs_unk,
        session_id="sess_u2",
        pure_vision_ai=True,
        active=True,
        policy_id="pol_unk_new",
        condition_context=lambda: {"state": "hunting_in_map", "current_tier": 0, "last_reason": "entered_field_zone"},
        clock=lambda: wall[0],
        mono_clock=lambda: mono[0],
    )
    _record_exit_trials(col_u2, area="map_strand", count=20, success_count=19, mono=mono, wall=wall, prefix="u2")
    col_u2.end_session(wait_timeout=2.0)

    summary_unk = vision_performance_exam.evaluate(exam_unk_vs_unk)
    assert summary_unk["axes"]["route_rl"]["verdict"] == "baseline"
    assert summary_unk["axes"]["route_rl"]["delta"] is None


def test_non_map_fields_stable_area_distinct_from_maps_and_trial_difficulty_fixed(tmp_path):
    ctrl_direct = AtlasMappingController(tmp_path / "ctrl_direct")
    ctrl_direct.sync_direct_field_start(now=10.0)

    mono = [500.0]
    wall = [1700010000.0]
    exam_field = tmp_path / "exam_field"
    _record_policy_two_sessions(
        exam_field,
        policy_id="pol_f1",
        session_prefix="sess_f1",
        area="act2_deshar",
        success_per_session=2,
        condition_context=lambda: ctrl_direct.snapshot(),
        mono=mono,
        wall=wall,
    )
    _record_policy_two_sessions(
        exam_field,
        policy_id="pol_f2",
        session_prefix="sess_f2",
        area="act2_deshar",
        success_per_session=10,
        condition_context=lambda: None,
        mono=mono,
        wall=wall,
    )

    summary_field = vision_performance_exam.evaluate(exam_field)
    assert summary_field["axes"]["route_rl"]["verdict"] == "improved"
    assert summary_field["axes"]["route_rl"]["delta"] > 0.0

    tier_box = {"state": "hunting_in_map", "current_tier": 1, "last_reason": "entered_field_zone"}
    col_fix = VisionPerformanceEventCollector(
        tmp_path / "fixed_trial",
        session_id="sess_fix",
        pure_vision_ai=True,
        active=True,
        policy_id="pol_fix",
        condition_context=lambda: dict(tier_box),
    )
    tid = col_fix.note_exit_attempt_acked(
        from_zone_key="map_strand",
        from_zone_kind="field",
        attempt_key="fix_1",
    )
    assert tid is not None
    tier_box["current_tier"] = 5
    done = col_fix.observe_zone_state(
        zone_key="map_strand_2",
        zone_kind="field",
        trusted_transition=True,
        deaths_delta=0,
        transition_seq=1,
    )
    assert len(done) == 1
    rows = _read_rows(tmp_path / "fixed_trial")
    assert len(rows) == 2
    assert rows[0]["condition"] == rows[1]["condition"]

    col_non_map = VisionPerformanceEventCollector(
        tmp_path / "cmp_non_map",
        session_id="sess_nm",
        pure_vision_ai=True,
        active=True,
        policy_id="pol_nm",
        condition_context=lambda: {"state": "cleanup_items", "current_tier": 1},
    )
    r_cleanup = col_non_map.open_trial(
        axis="route_rl",
        condition=stable_condition_hash(difficulty="standard", task="field_play", area="map_strand"),
        trial_id="t_cleanup",
    )
    assert r_cleanup is not None
    assert r_cleanup["condition"] != rows[0]["condition"]

    ctrl_real = AtlasMappingController(tmp_path / "ctrl_real")
    ctrl_real.step(AtlasObservation(zone_kind="hideout", goal_text="아틀라스 매핑", atlas_ui_open=True, now=1.0))
    ctrl_real.step(AtlasObservation(zone_kind="hideout", goal_text="아틀라스 매핑", atlas_ui_open=True, atlas_node_selected=True, now=2.0))
    ctrl_real.step(
        AtlasObservation(
            zone_kind="hideout",
            goal_text="아틀라스 매핑",
            atlas_ui_open=True,
            atlas_node_selected=True,
            waystone_inserted=True,
            tier=3,
            now=3.0,
        )
    )
    ctrl_real.step(AtlasObservation(zone_kind="hideout", goal_text="아틀라스 매핑", atlas_ui_open=False, map_activated=True, now=4.0))
    ctrl_real.step(AtlasObservation(zone_kind="hideout", goal_text="아틀라스 매핑", portal_point=(0.5, 0.4), now=5.0))
    ctrl_real.step(AtlasObservation(zone_kind="field", goal_text="아틀라스 매핑", entered_field_zone=True, now=6.0))
    assert ctrl_real.snapshot()["current_tier"] == 3

    col_real = VisionPerformanceEventCollector(
        tmp_path / "real_ctrl",
        session_id="sess_real",
        pure_vision_ai=True,
        active=True,
        policy_id="pol_real",
        condition_context=lambda: ctrl_real.snapshot(),
    )
    r_real_t3 = col_real.open_trial(
        axis="combat_rl",
        condition=stable_condition_hash(difficulty="standard", task="field_play", area="map_canyon"),
        trial_id="t_real_3",
    )
    assert r_real_t3 is not None
    assert r_real_t3["condition"] != r_cleanup["condition"]


def test_backwards_compat_caller_provided_difficulty_and_session_wiring(tmp_path):
    cond_t1 = stable_condition_hash(difficulty="tier_1", task="field_play", area="act2_deshar")
    cond_t2 = stable_condition_hash(difficulty="tier_2", task="field_play", area="act2_deshar")
    col_plain = VisionPerformanceEventCollector(
        tmp_path / "plain",
        session_id="sess_plain",
        pure_vision_ai=True,
        active=True,
        model_id="m_plain",
    )
    row_plain = col_plain.open_trial(axis="route_rl", condition=cond_t1, trial_id="t_p1")
    assert row_plain is not None and row_plain["condition"] == cond_t1

    col_ctx = VisionPerformanceEventCollector(
        tmp_path / "with_ctx",
        session_id="sess_ctx",
        pure_vision_ai=True,
        active=True,
        model_id="m_ctx",
        condition_context=lambda: {"state": "idle", "current_tier": 0},
    )
    t_a = col_ctx.note_exit_attempt_acked(
        from_zone_key="act2_deshar",
        from_zone_kind="field",
        difficulty="tier_1",
        attempt_key="a",
    )
    assert t_a is not None
    col_ctx.observe_zone_state(
        zone_key="act2_spires",
        zone_kind="field",
        trusted_transition=True,
        transition_seq=1,
    )
    t_b = col_ctx.note_exit_attempt_acked(
        from_zone_key="act2_deshar",
        from_zone_kind="field",
        difficulty="tier_2",
        attempt_key="b",
    )
    assert t_b is not None
    rows_ctx = _read_rows(tmp_path / "with_ctx")
    pending_conds = [r["condition"] for r in rows_ctx if r["outcome"] == "pending"]
    assert len(pending_conds) == 2
    assert pending_conds[0] != pending_conds[1]
    assert cond_t1 != cond_t2

    src = (Path(__file__).resolve().parent.parent / "play_runtime" / "vision_session.py").read_text(encoding="utf-8")
    assert "build_policy_fingerprint" in src
    assert "move_runtime=vision_move_rl" in src
    assert "exit_runtime=vision_exit_rl" in src
    assert "condition_context=" in src
