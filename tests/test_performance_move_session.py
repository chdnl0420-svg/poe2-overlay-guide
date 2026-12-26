import ast
import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from play_runtime import vision_session as vs
from play_runtime.vision_move_rl import VisionMovePolicyRL, measure_frame_motion_mag
from play_runtime.vision_performance_events import (
    MOVE_TRIAL_TIMEOUT_SEC,
    VisionPerformanceEventCollector,
    events_path,
    normalize_pure_move_direction,
    stable_condition_hash,
)
from play_runtime.vision_performance_exam import evaluate as evaluate_exam


def _read_rows(root: Path) -> list[dict]:
    path = events_path(root)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _make_world_canvas(height: int = 420, width: int = 640) -> np.ndarray:
    rng = np.random.default_rng(20261226)
    base = rng.integers(35, 220, size=(height, width, 3), dtype=np.uint8)
    for y in range(20, height - 20, 36):
        for x in range(20, width - 20, 44):
            val = int((x * 3 + y * 5) % 200) + 30
            base[y : y + 18, x : x + 22, 0] = val
            base[y : y + 18, x : x + 22, 1] = (val + 70) % 240
            base[y : y + 18, x : x + 22, 2] = (val + 140) % 240
    return base


def _crop_frame(canvas: np.ndarray, ox: int, oy: int, h: int = 240, w: int = 360) -> np.ndarray:
    return canvas[oy : oy + h, ox : ox + w].copy()


def test_normalize_pure_move_direction_strict():
    assert normalize_pure_move_direction("move_up") == "up"
    assert normalize_pure_move_direction("move_right+move_up") == "up+right"
    assert normalize_pure_move_direction(["move_down", "move_left"]) == "down+left"
    assert normalize_pure_move_direction("up+right") == "up+right"
    for bad in (
        "",
        " ",
        None,
        123,
        [],
        "mouse_left",
        "mouse_right",
        "move_up+mouse_right",
        "up+down",
        "left+right",
        "up+up",
        "dodge",
        "click",
        ["move_up", "mouse_left"],
    ):
        assert normalize_pure_move_direction(bad) is None


def test_separate_explore_condition_and_nonoverlapping_bout(tmp_path):
    mono = [10.0]
    wall = [1700001000.0]
    inactive = VisionPerformanceEventCollector(
        tmp_path,
        session_id="sess_move_off",
        pure_vision_ai=False,
        active=True,
    )
    assert (
        inactive.note_move_action_acked(
            direction="right",
            zone_key="act2_deshar",
            zone_kind="field",
            novelty_discoveries=0,
        )
        is None
    )
    assert _read_rows(tmp_path) == []

    collector = VisionPerformanceEventCollector(
        tmp_path,
        session_id="sess_move_bout_1",
        pure_vision_ai=True,
        active=True,
        model_id="m_explore_1",
        clock=lambda: wall[0],
        mono_clock=lambda: mono[0],
    )
    exit_tid = collector.note_exit_attempt_acked(
        from_zone_key="act2_deshar",
        from_zone_kind="field",
        difficulty="tier_1",
    )
    assert exit_tid is not None

    move_tid = collector.note_move_action_acked(
        direction="move_right",
        zone_key="act2_deshar",
        zone_kind="field",
        novelty_discoveries=0,
        difficulty="tier_1",
    )
    assert move_tid is not None
    assert move_tid != exit_tid

    assert (
        collector.note_move_action_acked(
            direction="move_right",
            zone_key="act2_deshar",
            zone_kind="field",
            novelty_discoveries=0,
            difficulty="tier_1",
        )
        is None
    )

    rows = _read_rows(tmp_path)
    assert len(rows) == 2
    exit_row = next(r for r in rows if r["trial_id"] == exit_tid)
    move_row = next(r for r in rows if r["trial_id"] == move_tid)
    assert exit_row["axis"] == "route_rl"
    assert move_row["axis"] == "route_rl"
    assert move_row["condition"] == stable_condition_hash(
        difficulty="tier_1", task="explore", area="act2_deshar"
    )
    assert move_row["condition"] != exit_row["condition"]

    wall[0] += 1.0
    mono[0] += 1.0
    done = collector.observe_move_outcome(
        zone_key="act2_deshar",
        zone_kind="field",
        outcome_observed=True,
        reward_reason="verified_progress",
        novelty_discoveries=1,
    )
    assert done is not None
    assert done["trial_id"] == move_tid
    assert done["outcome"] == "success"
    assert done["evidence"] == "frontier"

    next_tid = collector.note_move_action_acked(
        direction="move_up+move_right",
        zone_key="act2_deshar",
        zone_kind="field",
        novelty_discoveries=1,
        difficulty="tier_1",
    )
    assert next_tid is not None
    assert next_tid != move_tid


def test_disallow_missing_or_invalid_ack_and_orphan_observation(tmp_path):
    collector = VisionPerformanceEventCollector(
        tmp_path,
        session_id="sess_move_guard",
        pure_vision_ai=True,
        active=True,
    )
    assert (
        collector.observe_move_outcome(
            zone_key="act2_deshar",
            zone_kind="field",
            outcome_observed=True,
            reward_reason="verified_progress",
            novelty_discoveries=3,
        )
        is None
    )

    invalid_kwargs = [
        dict(acked=False),
        dict(fresh=False),
        dict(vetoed=True),
        dict(dropped=True),
        dict(redirected=True),
        dict(combat_engaged=True),
        dict(interrupted=True),
        dict(reloaded=True),
        dict(worker_action="click"),
        dict(worker_action="walk_pulse"),
        dict(worker_action="vision_release"),
        dict(worker_action="press_key"),
        dict(attack="right"),
        dict(attack="channel:q"),
        dict(direction="mouse_left"),
        dict(direction="move_up+mouse_right"),
        dict(direction="up+down"),
        dict(zone_kind="hideout"),
        dict(zone_kind="town"),
        dict(novelty_discoveries=-1),
    ]
    for override in invalid_kwargs:
        params = dict(
            direction="right",
            zone_key="act2_deshar",
            zone_kind="field",
            novelty_discoveries=0,
        )
        params.update(override)
        assert collector.note_move_action_acked(**params) is None
    assert _read_rows(tmp_path) == []


def test_real_visit_detector_frontier_success_animated_unknown_and_stuck_failure(tmp_path):
    mono = [50.0]
    wall = [1700002000.0]
    collector = VisionPerformanceEventCollector(
        tmp_path,
        session_id="sess_move_real_rl",
        pure_vision_ai=True,
        active=True,
        clock=lambda: wall[0],
        mono_clock=lambda: mono[0],
    )
    policy = VisionMovePolicyRL(tmp_path / "train", model_hash="mv_test", seed=7)
    canvas = _make_world_canvas()

    f0 = _crop_frame(canvas, 0, 0)
    f1 = _crop_frame(canvas, 32, 0)
    f2 = _crop_frame(canvas, 64, 0)
    f3 = _crop_frame(canvas, 96, 0)

    tid1 = collector.note_move_action_acked(
        direction="right",
        zone_key="act2_deshar",
        zone_kind="field",
        novelty_discoveries=policy.novelty_discoveries,
    )
    assert tid1 is not None

    policy.decide(f0)
    assert policy.observe_outcome(12.0, frame_bgr=f1) is not None
    assert policy.last_reward_reason == "first_frame_baseline"
    assert (
        collector.observe_move_outcome(
            zone_key="act2_deshar",
            zone_kind="field",
            outcome_observed=True,
            reward_reason=policy.last_reward_reason,
            novelty_discoveries=policy.novelty_discoveries,
        )
        is None
    )

    mono[0] += 0.5
    wall[0] += 0.5
    policy.decide(f1)
    assert policy.observe_outcome(12.0, frame_bgr=f2) is not None
    assert policy.last_reward_reason == "frontier_advancing"
    assert (
        collector.observe_move_outcome(
            zone_key="act2_deshar",
            zone_kind="field",
            outcome_observed=True,
            reward_reason=policy.last_reward_reason,
            novelty_discoveries=policy.novelty_discoveries,
        )
        is None
    )

    mono[0] += 0.5
    wall[0] += 0.5
    policy.decide(f2)
    rew = policy.observe_outcome(12.0, frame_bgr=f3)
    assert rew is not None and rew > 0.0
    assert policy.last_reward_reason == "verified_progress"
    assert policy.novelty_discoveries == 1

    res1 = collector.observe_move_outcome(
        zone_key="act2_deshar",
        zone_kind="field",
        outcome_observed=True,
        reward_reason=policy.last_reward_reason,
        novelty_discoveries=policy.novelty_discoveries,
    )
    assert res1 is not None
    assert res1["outcome"] == "success"
    assert res1["evidence"] == "frontier"

    tid_stale = collector.note_move_action_acked(
        direction="right",
        zone_key="act2_deshar",
        zone_kind="field",
        novelty_discoveries=policy.novelty_discoveries,
    )
    assert tid_stale is not None
    assert (
        collector.observe_move_outcome(
            zone_key="act2_deshar",
            zone_kind="field",
            outcome_observed=False,
            reward_reason=policy.last_reward_reason,
            novelty_discoveries=policy.novelty_discoveries,
        )
        is None
    )
    no_delta = collector.observe_move_outcome(
        zone_key="act2_deshar",
        zone_kind="field",
        outcome_observed=True,
        reward_reason="verified_progress",
        novelty_discoveries=policy.novelty_discoveries,
    )
    assert no_delta is not None
    assert no_delta["outcome"] == "unknown"
    assert no_delta["evidence"] == "unconfirmed"

    tid_anim = collector.note_move_action_acked(
        direction="right",
        zone_key="act2_deshar",
        zone_kind="field",
        novelty_discoveries=policy.novelty_discoveries,
    )
    assert tid_anim is not None
    anim_frame = f3.copy()
    anim_frame[40:180, 60:300] = np.random.default_rng(99).integers(0, 255, size=(140, 240, 3), dtype=np.uint8)
    policy.decide(f3)
    assert policy.observe_outcome(10.0, frame_bgr=anim_frame) is not None
    assert policy.last_reward_reason == "no_coherent_translation"
    anim_res = collector.observe_move_outcome(
        zone_key="act2_deshar",
        zone_kind="field",
        outcome_observed=True,
        reward_reason=policy.last_reward_reason,
        novelty_discoveries=policy.novelty_discoveries,
    )
    assert anim_res is not None
    assert anim_res["outcome"] == "unknown"
    assert anim_res["evidence"] == "unconfirmed"

    tid_stuck = collector.note_move_action_acked(
        direction="right",
        zone_key="act2_deshar",
        zone_kind="field",
        novelty_discoveries=policy.novelty_discoveries,
    )
    assert tid_stuck is not None
    policy.decide(f3, static_streak=1)
    assert policy.observe_outcome(0.2, static_streak=1, frame_bgr=f3) is not None
    assert policy.last_reward_reason == "blocked_stuck"
    assert (
        collector.observe_move_outcome(
            zone_key="act2_deshar",
            zone_kind="field",
            outcome_observed=True,
            reward_reason=policy.last_reward_reason,
            novelty_discoveries=policy.novelty_discoveries,
        )
        is None
    )
    policy.decide(f3, static_streak=4)
    assert policy.observe_outcome(0.1, static_streak=4, frame_bgr=f3) is not None
    assert policy.last_reward_reason == "repeated_blocked_stuck"
    stuck_res = collector.observe_move_outcome(
        zone_key="act2_deshar",
        zone_kind="field",
        outcome_observed=True,
        reward_reason=policy.last_reward_reason,
        novelty_discoveries=policy.novelty_discoveries,
    )
    assert stuck_res is not None
    assert stuck_res["outcome"] == "failure"
    assert stuck_res["evidence"] == "stuck"


def test_combat_detour_uncertain_reload_zone_change_and_timeout_grade_unknown(tmp_path):
    mono = [100.0]
    wall = [1700003000.0]
    collector = VisionPerformanceEventCollector(
        tmp_path,
        session_id="sess_move_unknowns",
        pure_vision_ai=True,
        active=True,
        clock=lambda: wall[0],
        mono_clock=lambda: mono[0],
    )

    cases = [
        (dict(outcome_observed=True, reward_reason="detour_neutral", novelty_discoveries=0), "unconfirmed"),
        (dict(outcome_observed=True, reward_reason="escape_neutral", novelty_discoveries=0), "unconfirmed"),
        (dict(outcome_observed=True, reward_reason="revisit_penalty", novelty_discoveries=0), "unconfirmed"),
        (dict(outcome_observed=True, reward_reason="unreliable_scene", novelty_discoveries=0), "unconfirmed"),
        (dict(outcome_observed=True, reward_reason="oscillation_reversal", novelty_discoveries=0), "unconfirmed"),
        (dict(outcome_observed=True, reward_reason="combat_evade_neutral", novelty_discoveries=0), "interrupted"),
        (dict(outcome_observed=True, reward_reason="verified_progress", novelty_discoveries=5, combat_engaged=True), "interrupted"),
        (dict(outcome_observed=True, reward_reason="verified_progress", novelty_discoveries=6, reloaded=True), "interrupted"),
        (dict(outcome_observed=True, reward_reason="verified_progress", novelty_discoveries=7, zone_changed=True), "interrupted"),
        (dict(outcome_observed=True, reward_reason="verified_progress", novelty_discoveries=8, zone_key="other_zone"), "interrupted"),
    ]
    for idx, (obs_kwargs, expected_ev) in enumerate(cases):
        mono[0] += 1.0
        wall[0] += 1.0
        tid = collector.note_move_action_acked(
            direction="left",
            zone_key="act2_deshar",
            zone_kind="field",
            novelty_discoveries=0,
        )
        assert tid is not None
        params = dict(zone_key="act2_deshar", zone_kind="field")
        params.update(obs_kwargs)
        res = collector.observe_move_outcome(**params)
        assert res is not None, f"case {idx}"
        assert res["outcome"] == "unknown"
        assert res["evidence"] == expected_ev

    mono[0] += 1.0
    wall[0] += 1.0
    tid_to = collector.note_move_action_acked(
        direction="up",
        zone_key="act2_deshar",
        zone_kind="field",
        novelty_discoveries=0,
    )
    assert tid_to is not None
    mono[0] += MOVE_TRIAL_TIMEOUT_SEC + 0.1
    wall[0] += MOVE_TRIAL_TIMEOUT_SEC + 0.1
    res_to = collector.observe_move_outcome(
        zone_key="act2_deshar",
        zone_kind="field",
        outcome_observed=True,
        reward_reason="frontier_advancing",
        novelty_discoveries=0,
    )
    assert res_to is not None
    assert res_to["outcome"] == "unknown"
    assert res_to["evidence"] == "unconfirmed"

    tid_zone = collector.note_move_action_acked(
        direction="down",
        zone_key="act2_deshar",
        zone_kind="field",
        novelty_discoveries=0,
    )
    assert tid_zone is not None
    z_rows = collector.observe_zone_state(
        zone_key="act2_spires",
        zone_kind="field",
        trusted_transition=True,
        transition_seq=2,
    )
    assert any(r["trial_id"] == tid_zone and r["outcome"] == "unknown" and r["evidence"] == "interrupted" for r in z_rows)


def test_replay_dedup_by_evidence_and_trial_across_reload(tmp_path):
    collector_a = VisionPerformanceEventCollector(
        tmp_path,
        session_id="sess_move_replay",
        pure_vision_ai=True,
        active=True,
        model_id="m_replay",
    )
    tid1 = collector_a.note_move_action_acked(
        direction="right",
        zone_key="act2_deshar",
        zone_kind="field",
        novelty_discoveries=0,
        attempt_key="bout_alpha",
    )
    assert tid1 is not None
    res1 = collector_a.observe_move_outcome(
        zone_key="act2_deshar",
        zone_kind="field",
        outcome_observed=True,
        reward_reason="verified_progress",
        novelty_discoveries=1,
        evidence_key="disc_1",
    )
    assert res1 is not None and res1["outcome"] == "success"

    assert (
        collector_a.note_move_action_acked(
            direction="right",
            zone_key="act2_deshar",
            zone_kind="field",
            novelty_discoveries=1,
            attempt_key="bout_alpha",
        )
        is None
    )

    tid2 = collector_a.note_move_action_acked(
        direction="right",
        zone_key="act2_deshar",
        zone_kind="field",
        novelty_discoveries=0,
        attempt_key="bout_beta",
    )
    assert tid2 is not None
    assert (
        collector_a.observe_move_outcome(
            zone_key="act2_deshar",
            zone_kind="field",
            outcome_observed=True,
            reward_reason="verified_progress",
            novelty_discoveries=2,
            evidence_key="disc_1",
        )
        is None
    )

    collector_b = VisionPerformanceEventCollector(
        tmp_path,
        session_id="sess_move_replay",
        pure_vision_ai=True,
        active=True,
        model_id="m_replay",
    )
    assert (
        collector_b.note_move_action_acked(
            direction="right",
            zone_key="act2_deshar",
            zone_kind="field",
            novelty_discoveries=0,
            attempt_key="bout_alpha",
        )
        is None
    )
    tid3 = collector_b.note_move_action_acked(
        direction="right",
        zone_key="act2_deshar",
        zone_kind="field",
        novelty_discoveries=0,
        attempt_key="bout_gamma",
    )
    assert tid3 is not None
    assert (
        collector_b.observe_move_outcome(
            zone_key="act2_deshar",
            zone_kind="field",
            outcome_observed=True,
            reward_reason="verified_progress",
            novelty_discoveries=1,
            evidence_key="disc_1",
        )
        is None
    )
    rows = _read_rows(tmp_path)
    success_rows = [r for r in rows if r["outcome"] == "success"]
    assert len(success_rows) == 1
    assert success_rows[0]["evidence"] == "frontier"

    exam_out = evaluate_exam(tmp_path)
    assert exam_out is not None


def test_rejected_or_missing_ack_cancels_pending_no_false_learning(tmp_path):
    policy = VisionMovePolicyRL(tmp_path / "train", model_hash="mv_cancel", seed=3)
    canvas = _make_world_canvas()
    f0 = _crop_frame(canvas, 0, 0)
    f1 = _crop_frame(canvas, 30, 0)

    policy.decide(f0)
    assert policy._pending is not None
    policy.clear_pending()
    assert policy._pending is None
    assert policy.observe_outcome(14.0, frame_bgr=f1) is None
    assert policy.learns == 0
    assert not policy.policy_path.exists()


def _ast_contains_name(node, name: str) -> bool:
    return any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(node))


def _ast_contains_attr(node, attr: str) -> bool:
    return any(isinstance(n, ast.Attribute) and n.attr == attr for n in ast.walk(node))


def _load_live_move_session_harness():
    src = Path(vs.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(vs.__file__))
    target_block = None
    for node in ast.walk(tree):
        for body_attr in ("body", "orelse", "finalbody"):
            stmts = getattr(node, body_attr, None)
            if not isinstance(stmts, list):
                continue
            has_move_obs = any(
                isinstance(s, ast.If)
                and _ast_contains_name(s.test, "vision_move_rl")
                and _ast_contains_attr(s, "observe_move_outcome")
                for s in stmts
            )
            has_worker = any(isinstance(s, ast.FunctionDef) and s.name == "worker" for s in stmts)
            if has_move_obs and has_worker:
                target_block = stmts
                break
        if target_block is not None:
            break
    assert target_block is not None

    obs_stmt = next(
        s
        for s in target_block
        if isinstance(s, ast.If)
        and _ast_contains_name(s.test, "vision_move_rl")
        and _ast_contains_attr(s, "observe_move_outcome")
    )
    decide_start = next(
        i
        for i, s in enumerate(target_block)
        if isinstance(s, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "_move_rl_candidate" for t in s.targets)
    )
    decide_if = next(
        s
        for s in target_block[decide_start : decide_start + 5]
        if isinstance(s, ast.If) and _ast_contains_attr(s, "decide")
    )
    decide_stmts = [target_block[decide_start], target_block[decide_start + 1], decide_if]
    worker_def = next(s for s in target_block if isinstance(s, ast.FunctionDef) and s.name == "worker")
    commit_idx = next(
        i
        for i, s in enumerate(target_block)
        if isinstance(s, ast.If)
        and _ast_contains_name(s.test, "_move_rl_candidate")
        and _ast_contains_attr(s, "note_move_action_acked")
    )
    commit_stmts = [target_block[commit_idx - 1], target_block[commit_idx]]

    wrapper_src = """
def _run_move_turn(ctx):
    pure_vision_ai = ctx["pure_vision_ai"]
    vision_move_rl = ctx["vision_move_rl"]
    perf_events = ctx["perf_events"]
    zone_tracker = ctx["zone_tracker"]
    screen_check_exc = ctx["screen_check_exc"]
    pre_changed = ctx["pre_changed"]
    zone_changed = ctx["zone_changed"]
    perf_zone_transition_seq = ctx["perf_zone_transition_seq"]
    zone_kind = ctx["zone_kind"]
    combat_rl_engaged_now = ctx["combat_rl_engaged_now"]
    _atlas_map_done = ctx["_atlas_map_done"]
    move_rl_prev_frame = ctx["move_rl_prev_frame"]
    move_rl_last_flow = ctx["move_rl_last_flow"]
    frame = ctx["frame"]
    shot = ctx["shot"]
    rect = ctx["rect"]
    cur_static = ctx["cur_static"]
    left_only_click_streak = ctx["left_only_click_streak"]
    diag = ctx["diag"]
    _perf_deaths_delta = ctx.get("_perf_deaths_delta", 0)
    _portal_rl_handled = ctx.get("_portal_rl_handled", False)
    _loot_rl_handled = ctx.get("_loot_rl_handled", False)
    _exit_rl_handled = ctx.get("_exit_rl_handled", False)
    after = ctx["after"]
    ranged = ctx["ranged"]
    bindings = ctx["bindings"]
    clicks = ctx["clicks"]
    reset_opportunity = ctx["reset_opportunity"]
    _point = ctx["_point"]
    _plan = ctx["_plan"]
    prediction = ctx["prediction"]
    keys = ctx["keys"]
    target_pixel = ctx["target_pixel"]
    drop = ctx["drop"]
    has_left = ctx["has_left"]
    has_right = ctx["has_right"]
    has_click = ctx["has_click"]
    has_move = ctx["has_move"]
    atlas_controller = None
    has_active_town_goal = False
    hub_empty_streak = 0
    hub_explore_active = False
    hub_scan_frames = 0
    hub_oscillations = 0
    route_runtime = None
    route_map_obs = None
    field_empty_streak = 0
    before = None
    completed = 0.0
    veto_hit = ctx.get("veto_hit", False)
    cooldown_hit = ctx.get("cooldown_hit", False)
    no_frame_gap_hit = ctx.get("no_frame_gap_hit", False)
    worker_cooldown_until = ctx.get("worker_cooldown_until", 0.0)
    mouse_curve_dispatched = ctx.get("mouse_curve_dispatched", False)
    _aux_click_ack = None
    aim_checked = True
    last_screen = (frame, after + 0.01)
    aim = None
    decision = None
    ppo_active = False
    eff_keys = []
    slots = {}
    verified_roles = {}
    demo = ctx["demo"]
    hwnd = 1
    guard = ctx["guard"]
    liveness = ctx["liveness"]
    raise_liveness_block = ctx["raise_liveness_block"]
    actions = ctx["actions"]
    route_decision_active = False
    _aux_ev_instances = ()
    release_held_inputs = ctx["release_held_inputs"]
    clear_transient_lost = ctx["clear_transient_lost"]
    record_sticky = ctx["record_sticky"]
    record_lost = ctx["record_lost"]
    session = ctx["session"]
    executed = ctx["executed"]
    bot = ctx["bot"]
    lost = ctx["lost"]
    followups = []
    sent = []
    use_sustained = ctx.get("use_sustained", True)
    success = ctx.get("success", True)
    __OBS_PLACEHOLDER__
    if ctx.get("skip_decide"):
        ctx["move_rl_prev_frame"] = move_rl_prev_frame
        ctx["move_rl_last_flow"] = move_rl_last_flow
        return ctx
    __DECIDE_PLACEHOLDER__
    eff_prediction = prediction
    eff_target_pixel = target_pixel
    eff_keys = list(eff_prediction.get("keys", [])) if isinstance(eff_prediction, dict) else []
    redirect = ctx.get("redirect")
    if redirect is not None:
        eff_prediction, eff_target_pixel = redirect(eff_prediction, eff_target_pixel)
        eff_keys = list(eff_prediction.get("keys", [])) if isinstance(eff_prediction, dict) else []
    if ctx.get("early_continue"):
        ctx["move_rl_prev_frame"] = move_rl_prev_frame
        ctx["move_rl_last_flow"] = move_rl_last_flow
        return ctx
    if ctx.get("stale_before_worker"):
        after = after - 1.0
    __WORKER_PLACEHOLDER__
    worker_results = []
    for act, prm in (ctx.get("worker_calls") or []):
        worker_results.append(worker(act, prm))
    __COMMIT_PLACEHOLDER__
    ctx["move_rl_prev_frame"] = move_rl_prev_frame
    ctx["move_rl_last_flow"] = move_rl_last_flow
    ctx["prediction"] = prediction
    ctx["keys"] = keys
    ctx["sent"] = sent
    ctx["worker_results"] = worker_results
    return ctx
"""
    wrapper_mod = ast.parse(wrapper_src)
    wrapper_fn = wrapper_mod.body[0]
    new_body = []
    for stmt in wrapper_fn.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Name):
            if stmt.value.id == "__OBS_PLACEHOLDER__":
                new_body.append(obs_stmt)
                continue
            if stmt.value.id == "__DECIDE_PLACEHOLDER__":
                new_body.extend(decide_stmts)
                continue
            if stmt.value.id == "__WORKER_PLACEHOLDER__":
                new_body.append(worker_def)
                continue
            if stmt.value.id == "__COMMIT_PLACEHOLDER__":
                new_body.extend(commit_stmts)
                continue
        new_body.append(stmt)
    wrapper_fn.body = new_body
    ast.fix_missing_locations(wrapper_mod)

    ns = dict(vs.__dict__)
    ns["_measure_frame_motion_mag"] = measure_frame_motion_mag
    exec(compile(wrapper_mod, str(vs.__file__), "exec"), ns)
    return ns["_run_move_turn"]


def _make_move_ctx(policy, perf_events, frame, prev_frame, *, after, call_worker, zone_name="act2_deshar", **overrides):
    class _Diag:
        def record_vision_move_rl(self, _s):
            pass

        def record_prediction(self, _p):
            pass

        def record_gate(self, _g):
            pass

        def record_liveness(self, _s):
            pass

        def record_attack_response(self, *_a, **_k):
            pass

        def record_input(self, *_a, **_k):
            pass

        def record_drop(self, *_a, **_k):
            pass

        def record_veto(self, *_a, **_k):
            pass

    ctx = {
        "pure_vision_ai": True,
        "vision_move_rl": policy,
        "perf_events": perf_events,
        "zone_tracker": SimpleNamespace(log_zone_name=zone_name, zone_name=zone_name),
        "screen_check_exc": None,
        "pre_changed": False,
        "zone_changed": False,
        "perf_zone_transition_seq": 1,
        "zone_kind": "field",
        "combat_rl_engaged_now": False,
        "_atlas_map_done": False,
        "move_rl_prev_frame": prev_frame,
        "move_rl_last_flow": (0.0, 0.0, 0.0),
        "frame": frame,
        "shot": {"left": 0, "top": 0, "width": 360, "height": 240},
        "rect": (0, 0, 360, 240),
        "cur_static": 0,
        "left_only_click_streak": 0,
        "diag": _Diag(),
        "after": after,
        "ranged": SimpleNamespace(permit=None),
        "bindings": {87: "move_up", 83: "move_down", 65: "move_left", 68: "move_right"},
        "clicks": SimpleNamespace(reset_pair=lambda: None),
        "reset_opportunity": lambda: None,
        "_point": lambda pred, _shot, _frame: {"x": 180, "y": 120},
        "_plan": lambda keys, _bindings, _pt: [("vision_hold", keys)],
        "prediction": {"keys": [], "cursor": [0.5, 0.5], "confidence": 0.9},
        "keys": [],
        "target_pixel": None,
        "drop": "",
        "has_left": False,
        "has_right": False,
        "has_click": False,
        "has_move": False,
        "demo": SimpleNamespace(_client=lambda _h: (0, 0, 360, 240)),
        "guard": lambda: None,
        "liveness": SimpleNamespace(preflight=lambda: SimpleNamespace(allow_play=True)),
        "raise_liveness_block": lambda _s: None,
        "actions": SimpleNamespace(last_hold_was_keep=False, held_keys=set()),
        "release_held_inputs": lambda: None,
        "clear_transient_lost": lambda: None,
        "record_sticky": lambda *_a, **_k: None,
        "record_lost": lambda *_a, **_k: None,
        "session": SimpleNamespace(worker=None),
        "executed": lambda *_a, **_k: [],
        "bot": SimpleNamespace(call_worker=call_worker),
        "lost": threading.Event(),
        "use_sustained": True,
        "success": True,
        "worker_calls": [],
    }
    ctx.update(overrides)
    return ctx


def test_live_session_move_harness_ack_cancel_and_frontier_grading(tmp_path):
    run_turn = _load_live_move_session_harness()
    canvas = _make_world_canvas()
    f0 = _crop_frame(canvas, 0, 0)
    f1 = _crop_frame(canvas, 32, 0)
    f2 = _crop_frame(canvas, 64, 0)
    f3 = _crop_frame(canvas, 96, 0)

    def _hold_params(direction="right", attack="", seq_num=1):
        return {
            "direction": direction,
            "attack": attack,
            "leaseMs": 350,
            "seq": seq_num,
            "owner": "a" * 32,
        }

    def _run_rejected(name, **overrides):
        pol = VisionMovePolicyRL(tmp_path / f"rej_{name}", model_hash=f"m_{name}", seed=11)
        pol.bias = [-4.0, -4.0, 4.0, -4.0, -4.0, -4.0, -4.0, -4.0]
        perf = VisionPerformanceEventCollector(
            tmp_path / f"rej_{name}",
            session_id=f"sess_rej_{name}",
            pure_vision_ai=True,
            active=True,
        )
        now = time.monotonic()

        def _ok_worker(act, prm):
            if act == "vision_hold":
                return {"ok": True, "direction": prm.get("direction"), "attack": prm.get("attack", ""), "seq": prm.get("seq", 1)}
            return {"ok": True}

        worker_fn = overrides.pop("call_worker", _ok_worker)
        after_val = overrides.pop("after", now)
        ctx = _make_move_ctx(pol, perf, f0, f0, after=after_val, call_worker=worker_fn, **overrides)
        try:
            run_turn(ctx)
        except vs._Stop:
            pass
        if not overrides.get("early_continue") and not overrides.get("expect_stop"):
            assert pol._pending is None, name
        ctx2 = _make_move_ctx(pol, perf, f1, f0, after=time.monotonic(), call_worker=worker_fn, skip_decide=True)
        run_turn(ctx2)
        assert pol._pending is None, name
        assert pol.learns == 0, name
        assert _read_rows(tmp_path / f"rej_{name}") == [], name

    _run_rejected("no_worker_call")
    _run_rejected("dropped_success_false", success=False, worker_calls=[("vision_hold", _hold_params())])
    _run_rejected("early_continue", early_continue=True)
    _run_rejected("cooldown", call_worker=lambda a, p: {"ok": False, "cooldown": True}, worker_calls=[("vision_hold", _hold_params())])
    _run_rejected("stale", stale_before_worker=True, worker_calls=[("vision_hold", _hold_params())])
    _run_rejected("click_nonmove", expect_stop=True, worker_calls=[("click", {"button": "left", "x": 180, "y": 120, "holdMs": 40})])
    _run_rejected("attack_mixed", expect_stop=True, worker_calls=[("vision_hold", _hold_params(attack="right"))])
    _run_rejected("wrong_direction", expect_stop=True, call_worker=lambda a, p: {"ok": True, "direction": "left", "attack": "", "seq": 1}, worker_calls=[("vision_hold", _hold_params())])
    _run_rejected("skipped_result", call_worker=lambda a, p: {"ok": True, "direction": "right", "attack": "", "seq": 1, "skipped": "busy"}, worker_calls=[("vision_hold", _hold_params())])
    _run_rejected("redirect", redirect=lambda pred, pt: ({"keys": ["move_left"], "cursor": [0.5, 0.5], "confidence": 0.9}, pt), worker_calls=[("vision_hold", _hold_params(direction="left"))])
    _run_rejected("combat", combat_rl_engaged_now=True, worker_calls=[("vision_hold", _hold_params())])
    _run_rejected("non_sustained", expect_stop=True, use_sustained=False, worker_calls=[("walk_pulse", {"keys": "d", "holdMs": 120})])
    _run_rejected("veto", veto_hit=True, worker_calls=[("vision_hold", _hold_params())])

    pol_ok = VisionMovePolicyRL(tmp_path / "ok_run", model_hash="m_ok", seed=11)
    pol_ok.bias = [-4.0, -4.0, 4.0, -4.0, -4.0, -4.0, -4.0, -4.0]
    perf_ok = VisionPerformanceEventCollector(
        tmp_path / "ok_run",
        session_id="sess_live_ok",
        pure_vision_ai=True,
        active=True,
    )
    seq = [0]

    def _good_worker(act, prm):
        return {"ok": True, "direction": prm.get("direction"), "attack": "", "seq": prm.get("seq")}

    prev_f = f0
    for idx, cur_f in enumerate((f0, f1, f2, f3)):
        seq[0] += 1
        ctx = _make_move_ctx(
            pol_ok,
            perf_ok,
            cur_f,
            prev_f,
            after=time.monotonic(),
            call_worker=_good_worker,
            worker_calls=[("vision_hold", _hold_params(direction="right", attack="", seq_num=seq[0]))],
            skip_decide=(idx == 3),
        )
        run_turn(ctx)
        prev_f = ctx["move_rl_prev_frame"]

    rows = _read_rows(tmp_path / "ok_run")
    assert len(rows) == 2
    assert rows[0]["outcome"] == "pending"
    assert rows[0]["axis"] == "route_rl"
    assert rows[0]["condition"] == stable_condition_hash(difficulty="standard", task="explore", area="act2_deshar")
    assert rows[1]["outcome"] == "success"
    assert rows[1]["evidence"] == "frontier"
    assert rows[0]["trial_id"] == rows[1]["trial_id"]
    assert pol_ok.novelty_discoveries == 1
    assert pol_ok.learns == 1


def test_vision_session_wires_pure_move_ack_pending_cancel_and_preserves_legacy():
    src = (Path(__file__).resolve().parent.parent / "play_runtime" / "vision_session.py").read_text(encoding="utf-8")
    assert "note_move_action_acked" in src
    assert "observe_move_outcome" in src
    assert "_session_move_ack" in src
    assert "_move_rl_candidate" in src
    assert "_move_rl_step_cand" in src
    assert "vision_move_rl.clear_pending()" in src
    assert "if route_runtime is not None and not pure_vision_ai:" in src
