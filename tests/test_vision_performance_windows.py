from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re

from play_runtime.vision_meta_rl import META_AXES
from play_runtime import vision_performance_exam as exam
from play_runtime.vision_performance_events import (
    VisionPerformanceEventCollector,
    make_evidence_id,
    stable_condition_hash,
)

OPAQUE_HEX_RE = re.compile(r"[0-9a-f]{16,64}")

EXPECTED_TOP_KEYS = {
    "version",
    "exam_id",
    "conditions_id",
    "policy_id",
    "evaluated_at",
    "compared_at",
    "minimum_samples",
    "axes",
}

EXPECTED_AXIS_KEYS = {
    "samples",
    "successes",
    "failures",
    "pending",
    "unknown",
    "score",
    "score_min",
    "score_max",
    "ci_low",
    "ci_high",
    "delta",
    "verdict",
    "conditions_id",
    "policy_id",
    "compared_at",
}


class _ManualClock:
    def __init__(self, start: float) -> None:
        self.now = float(start)

    def __call__(self) -> float:
        return self.now

    def advance(self, delta: float) -> float:
        self.now += float(delta)
        return self.now


def _iso_utc(ts: float) -> str:
    return (datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=ts)).isoformat()


def _make_collector(
    root: Path,
    *,
    session_id: str,
    policy_id: str,
    clock: _ManualClock,
    mono: _ManualClock,
) -> VisionPerformanceEventCollector:
    return VisionPerformanceEventCollector(
        root,
        session_id=session_id,
        pure_vision_ai=True,
        active=True,
        policy_id=policy_id,
        evaluate_fn=lambda _p: None,
        clock=clock,
        mono_clock=mono,
    )


def _assert_v353_shape(summary: dict[str, object]) -> None:
    assert set(summary.keys()) == EXPECTED_TOP_KEYS
    assert summary["version"] == 1
    assert summary["minimum_samples"] == 20
    assert OPAQUE_HEX_RE.fullmatch(str(summary["exam_id"]))
    assert OPAQUE_HEX_RE.fullmatch(str(summary["conditions_id"]))
    assert OPAQUE_HEX_RE.fullmatch(str(summary["policy_id"]))
    datetime.fromisoformat(str(summary["evaluated_at"]))
    if summary["compared_at"] is not None:
        datetime.fromisoformat(str(summary["compared_at"]))
    axes = summary["axes"]
    assert isinstance(axes, dict)
    assert tuple(axes.keys()) == META_AXES
    for ax in META_AXES:
        row = axes[ax]
        assert set(row.keys()) == EXPECTED_AXIS_KEYS
        if row["samples"] == 0:
            assert row["conditions_id"] is None
            assert row["policy_id"] is None
            assert row["compared_at"] is None
        else:
            assert OPAQUE_HEX_RE.fullmatch(str(row["conditions_id"]))
            assert OPAQUE_HEX_RE.fullmatch(str(row["policy_id"]))
            if row["verdict"] in ("insufficient", "baseline"):
                assert row["compared_at"] is None
            else:
                assert isinstance(row["compared_at"], str)
                datetime.fromisoformat(row["compared_at"])


def _record_generic_trials(
    collectors: list[VisionPerformanceEventCollector],
    *,
    axis: str,
    condition: str,
    outcomes: list[tuple[str, str]],
    clock: _ManualClock,
    mono: _ManualClock,
    prefix: str,
) -> float:
    last_ts = clock.now
    for idx, (outcome, evidence) in enumerate(outcomes):
        collector = collectors[idx % len(collectors)]
        tid = f"{prefix}_{idx}"
        open_ts = clock.advance(2.0)
        mono.advance(2.0)
        opened = collector.open_trial(
            axis=axis,
            condition=condition,
            trial_id=tid,
            ts=open_ts,
            mono=mono.now,
        )
        assert opened is not None
        last_ts = open_ts
        if outcome != "pending":
            term_ts = clock.advance(1.0)
            mono.advance(1.0)
            done = collector.finalize_trial(
                trial_id=tid,
                outcome=outcome,
                evidence=evidence,
                evidence_id=make_evidence_id(prefix, axis, idx, outcome, evidence),
                ts=term_ts,
            )
            assert done is not None
            last_ts = term_ts
    return last_ts


def test_five_axes_distinct_conditions_via_real_collector(tmp_path: Path) -> None:
    clock = _ManualClock(1700000000.0)
    mono = _ManualClock(100.0)
    c1 = _make_collector(tmp_path, session_id="sess_all_1", policy_id="pol_v1", clock=clock, mono=mono)
    c2 = _make_collector(tmp_path, session_id="sess_all_2", policy_id="pol_v1", clock=clock, mono=mono)
    collectors = [c1, c2]

    for idx in range(20):
        col = collectors[idx % 2]
        t_open = clock.advance(2.0)
        m_open = mono.advance(2.0)
        tid = col.note_exit_attempt_acked(
            from_zone_key="route_zone_alpha",
            from_zone_kind="field",
            difficulty="tier_1",
            task="route_task",
            attempt_key=f"exit_{idx}",
            ts=t_open,
            mono=m_open,
        )
        assert tid is not None
        t_done = clock.advance(1.0)
        m_done = mono.advance(1.0)
        emitted = col.observe_zone_state(
            zone_key="route_zone_beta",
            zone_kind="field",
            trusted_transition=True,
            transition_seq=idx + 1,
            ts=t_done,
            mono=m_done,
        )
        assert len(emitted) == 1 and emitted[0]["outcome"] == "success"

    for idx in range(20):
        col = collectors[idx % 2]
        step = idx // 2
        start_xp = 0.05 + step * 0.05
        end_xp = start_xp + 0.04
        t_open = clock.advance(2.0)
        m_open = mono.advance(2.0)
        tid = col.note_combat_action_acked(
            action="attack_burst",
            zone_key="combat_zone_gamma",
            zone_kind="field",
            target_xy=(0.5, 0.5),
            had_target=True,
            had_healthbar=True,
            enemy_count=2,
            hp_ratio=0.95,
            xp_fill=start_xp,
            difficulty="tier_2",
            task="combat_task",
            attempt_key=f"cmb_{idx}",
            ts=t_open,
            mono=m_open,
        )
        assert tid is not None
        t_done = clock.advance(1.0)
        m_done = mono.advance(1.0)
        done = col.observe_combat_state(
            zone_key="combat_zone_gamma",
            zone_kind="field",
            enemy_count=1,
            healthbar_count=0,
            target_xy=None,
            xp_fill=end_xp,
            ts=t_done,
            mono=m_done,
        )
        assert done is not None and done["outcome"] == "success"

    for idx in range(20):
        col = collectors[idx % 2]
        t_open = clock.advance(2.0)
        m_open = mono.advance(2.0)
        tid = col.note_map_entry_confirmed(
            from_zone_kind="hideout",
            to_zone_key="atlas_zone_delta",
            to_zone_kind="field",
            trusted_transition=True,
            committed_portal_entry=True,
            difficulty="tier_3",
            task="atlas_task",
            entry_key=f"map_{idx}",
            ts=t_open,
            mono=m_open,
        )
        assert tid is not None
        t_done = clock.advance(1.0)
        m_done = mono.advance(1.0)
        done = col.observe_map_run_state(
            zone_key="atlas_zone_delta",
            zone_kind="field",
            map_clear_verified=True,
            clear_event_key=f"clr_{idx}",
            ts=t_done,
            mono=m_done,
        )
        assert done is not None and done["outcome"] == "success"

    trade_cond = stable_condition_hash(difficulty="tier_4", task="trade_task", area="trade_zone_eps")
    _record_generic_trials(
        collectors,
        axis="trade_craft_rl",
        condition=trade_cond,
        outcomes=[("success", "settled")] * 20,
        clock=clock,
        mono=mono,
        prefix="trade_ok",
    )

    build_cond = stable_condition_hash(difficulty="tier_5", task="build_task", area="build_zone_zeta")
    _record_generic_trials(
        collectors,
        axis="build_research_rl",
        condition=build_cond,
        outcomes=[("success", "upgrade")] * 20,
        clock=clock,
        mono=mono,
        prefix="build_ok",
    )

    summary = exam.evaluate(tmp_path)
    _assert_v353_shape(summary)
    assert exam.read_summary(tmp_path) == summary
    assert summary["compared_at"] is None

    axis_cond_ids = set()
    for ax in META_AXES:
        row = summary["axes"][ax]
        assert row["samples"] == 20
        assert row["successes"] == 20
        assert row["failures"] == 0
        assert row["pending"] == 0
        assert row["unknown"] == 0
        assert row["score"] == 100.0
        assert row["score_min"] == 100.0
        assert row["score_max"] == 100.0
        assert row["delta"] is None
        assert row["verdict"] == "baseline"
        assert row["compared_at"] is None
        axis_cond_ids.add(row["conditions_id"])

    assert len(axis_cond_ids) == 5

    raw_dump = json.dumps(summary, ensure_ascii=False)
    for secret in ("pol_v1", "route_zone_alpha", "combat_zone_gamma", "atlas_zone_delta", trade_cond, build_cond):
        assert secret not in raw_dump


def test_cohort_rollover_holds_first20_until_40_then_replaces_and_stays_idempotent(tmp_path: Path) -> None:
    clock = _ManualClock(1700010000.0)
    mono = _ManualClock(10.0)
    c1 = _make_collector(tmp_path, session_id="roll_s1", policy_id="pol_roll", clock=clock, mono=mono)
    c2 = _make_collector(tmp_path, session_id="roll_s2", policy_id="pol_roll", clock=clock, mono=mono)
    collectors = [c1, c2]
    cond = stable_condition_hash(difficulty="standard", task="route_roll", area="zone_roll")

    _record_generic_trials(
        collectors,
        axis="route_rl",
        condition=cond,
        outcomes=[("success", "exit")] * 5 + [("failure", "stuck")] * 15,
        clock=clock,
        mono=mono,
        prefix="cohort0",
    )
    at_20 = exam.evaluate(tmp_path)
    _assert_v353_shape(at_20)
    assert at_20["axes"]["route_rl"]["samples"] == 20
    assert at_20["axes"]["route_rl"]["successes"] == 5
    assert at_20["axes"]["route_rl"]["failures"] == 15
    assert at_20["axes"]["route_rl"]["score"] == 25.0
    assert at_20["axes"]["route_rl"]["verdict"] == "baseline"

    results_path = tmp_path / "vision_performance" / "results.jsonl"
    assert len(results_path.read_text(encoding="utf-8").splitlines()) == 1

    _record_generic_trials(
        collectors,
        axis="route_rl",
        condition=cond,
        outcomes=[("success", "exit")],
        clock=clock,
        mono=mono,
        prefix="cohort1_a",
    )
    at_21 = exam.evaluate(tmp_path)
    assert at_21 == at_20
    assert at_21["exam_id"] == at_20["exam_id"]
    assert len(results_path.read_text(encoding="utf-8").splitlines()) == 1

    _record_generic_trials(
        collectors,
        axis="route_rl",
        condition=cond,
        outcomes=[("success", "exit")] * 18,
        clock=clock,
        mono=mono,
        prefix="cohort1_b",
    )
    at_39 = exam.evaluate(tmp_path)
    assert at_39 == at_20
    assert at_39["axes"]["route_rl"]["score"] == 25.0
    assert len(results_path.read_text(encoding="utf-8").splitlines()) == 1

    t40_open = clock.advance(2.0)
    m40_open = mono.advance(2.0)
    opened_40 = c2.open_trial(
        axis="route_rl",
        condition=cond,
        trial_id="cohort1_last",
        ts=t40_open,
        mono=m40_open,
    )
    assert opened_40 is not None
    at_40_pending = exam.evaluate(tmp_path)
    assert at_40_pending == at_20
    assert len(results_path.read_text(encoding="utf-8").splitlines()) == 1

    t40_done = clock.advance(1.0)
    done_40 = c2.finalize_trial(
        trial_id="cohort1_last",
        outcome="success",
        evidence="exit",
        evidence_id=make_evidence_id("cohort1_last", "exit"),
        ts=t40_done,
    )
    assert done_40 is not None

    at_40 = exam.evaluate(tmp_path)
    _assert_v353_shape(at_40)
    assert at_40["exam_id"] != at_20["exam_id"]
    assert at_40["axes"]["route_rl"]["samples"] == 20
    assert at_40["axes"]["route_rl"]["successes"] == 20
    assert at_40["axes"]["route_rl"]["failures"] == 0
    assert at_40["axes"]["route_rl"]["pending"] == 0
    assert at_40["axes"]["route_rl"]["unknown"] == 0
    assert at_40["axes"]["route_rl"]["score"] == 100.0
    assert at_40["axes"]["route_rl"]["score_min"] == 100.0
    assert at_40["axes"]["route_rl"]["score_max"] == 100.0
    assert at_40["axes"]["route_rl"]["verdict"] == "baseline"
    assert len(results_path.read_text(encoding="utf-8").splitlines()) == 2

    _record_generic_trials(
        collectors,
        axis="route_rl",
        condition=cond,
        outcomes=[("failure", "death")],
        clock=clock,
        mono=mono,
        prefix="cohort2_a",
    )
    at_41 = exam.evaluate(tmp_path)
    assert at_41 == at_40
    assert at_41["exam_id"] == at_40["exam_id"]
    assert len(results_path.read_text(encoding="utf-8").splitlines()) == 2


def test_first20_unknown_remains_until_39_then_next20_verified_replaces_and_compares(tmp_path: Path) -> None:
    clock = _ManualClock(1700020000.0)
    mono = _ManualClock(10.0)
    cond = stable_condition_hash(difficulty="tier_1", task="combat_roll", area="arena_1")

    old_c1 = _make_collector(tmp_path, session_id="old_s1", policy_id="pol_old", clock=clock, mono=mono)
    old_c2 = _make_collector(tmp_path, session_id="old_s2", policy_id="pol_old", clock=clock, mono=mono)
    prior_end_ts = _record_generic_trials(
        [old_c1, old_c2],
        axis="combat_rl",
        condition=cond,
        outcomes=[("success", "kill")] * 2 + [("failure", "death")] * 18,
        clock=clock,
        mono=mono,
        prefix="old_cmb",
    )
    expected_prior_iso = _iso_utc(prior_end_ts)

    clock.advance(500.0)
    mono.advance(500.0)
    new_c1 = _make_collector(tmp_path, session_id="new_s1", policy_id="pol_new", clock=clock, mono=mono)
    new_c2 = _make_collector(tmp_path, session_id="new_s2", policy_id="pol_new", clock=clock, mono=mono)

    _record_generic_trials(
        [new_c1, new_c2],
        axis="combat_rl",
        condition=cond,
        outcomes=[("unknown", "unconfirmed")] * 20,
        clock=clock,
        mono=mono,
        prefix="new_unk",
    )
    at_20 = exam.evaluate(tmp_path)
    _assert_v353_shape(at_20)
    row_20 = at_20["axes"]["combat_rl"]
    assert row_20["samples"] == 20
    assert row_20["unknown"] == 20
    assert row_20["score"] is None
    assert row_20["score_min"] == 0.0
    assert row_20["score_max"] == 100.0
    assert row_20["delta"] is None
    assert row_20["verdict"] == "insufficient"
    assert row_20["compared_at"] is None
    assert at_20["compared_at"] is None

    _record_generic_trials(
        [new_c1, new_c2],
        axis="combat_rl",
        condition=cond,
        outcomes=[("success", "kill")] * 19,
        clock=clock,
        mono=mono,
        prefix="new_ver_part",
    )
    at_39 = exam.evaluate(tmp_path)
    assert at_39 == at_20
    assert at_39["axes"]["combat_rl"]["unknown"] == 20
    assert at_39["axes"]["combat_rl"]["verdict"] == "insufficient"
    assert at_39["axes"]["combat_rl"]["compared_at"] is None

    _record_generic_trials(
        [new_c1, new_c2],
        axis="combat_rl",
        condition=cond,
        outcomes=[("success", "kill")],
        clock=clock,
        mono=mono,
        prefix="new_ver_last",
    )
    at_40 = exam.evaluate(tmp_path)
    _assert_v353_shape(at_40)
    row_40 = at_40["axes"]["combat_rl"]
    assert row_40["samples"] == 20
    assert row_40["successes"] == 20
    assert row_40["failures"] == 0
    assert row_40["unknown"] == 0
    assert row_40["pending"] == 0
    assert row_40["score"] == 100.0
    assert row_40["score_min"] == 100.0
    assert row_40["score_max"] == 100.0
    assert row_40["delta"] == 90.0
    assert row_40["verdict"] == "improved"
    assert row_40["compared_at"] == expected_prior_iso
    assert at_40["compared_at"] == expected_prior_iso
    assert exam.read_summary(tmp_path) == at_40


def test_per_axis_compared_at_prior_window_end_iso_and_sanitization(tmp_path: Path) -> None:
    clock = _ManualClock(1700030000.0)
    mono = _ManualClock(10.0)

    cond_route = stable_condition_hash(difficulty="tier_1", task="route", area="area_r")
    cond_combat = stable_condition_hash(difficulty="tier_2", task="combat", area="area_c")
    cond_atlas = stable_condition_hash(difficulty="tier_3", task="atlas", area="area_a")

    r_old_1 = _make_collector(tmp_path, session_id="ro1", policy_id="pol_r_old", clock=clock, mono=mono)
    r_old_2 = _make_collector(tmp_path, session_id="ro2", policy_id="pol_r_old", clock=clock, mono=mono)
    route_prior_end = _record_generic_trials(
        [r_old_1, r_old_2],
        axis="route_rl",
        condition=cond_route,
        outcomes=[("success", "exit")] * 2 + [("failure", "stuck")] * 18,
        clock=clock,
        mono=mono,
        prefix="r_old",
    )

    clock.advance(400.0)
    mono.advance(400.0)
    c_old_1 = _make_collector(tmp_path, session_id="co1", policy_id="pol_c_old", clock=clock, mono=mono)
    c_old_2 = _make_collector(tmp_path, session_id="co2", policy_id="pol_c_old", clock=clock, mono=mono)
    combat_prior_end = _record_generic_trials(
        [c_old_1, c_old_2],
        axis="combat_rl",
        condition=cond_combat,
        outcomes=[("success", "kill")] * 18 + [("failure", "death")] * 2,
        clock=clock,
        mono=mono,
        prefix="c_old",
    )

    clock.advance(600.0)
    mono.advance(600.0)
    r_new_1 = _make_collector(tmp_path, session_id="rn1", policy_id="pol_r_new", clock=clock, mono=mono)
    r_new_2 = _make_collector(tmp_path, session_id="rn2", policy_id="pol_r_new", clock=clock, mono=mono)
    _record_generic_trials(
        [r_new_1, r_new_2],
        axis="route_rl",
        condition=cond_route,
        outcomes=[("success", "exit")] * 18 + [("failure", "stuck")] * 2,
        clock=clock,
        mono=mono,
        prefix="r_new",
    )

    c_new_1 = _make_collector(tmp_path, session_id="cn1", policy_id="pol_c_new", clock=clock, mono=mono)
    c_new_2 = _make_collector(tmp_path, session_id="cn2", policy_id="pol_c_new", clock=clock, mono=mono)
    _record_generic_trials(
        [c_new_1, c_new_2],
        axis="combat_rl",
        condition=cond_combat,
        outcomes=[("success", "kill")] * 2 + [("failure", "death")] * 18,
        clock=clock,
        mono=mono,
        prefix="c_new",
    )

    a_1 = _make_collector(tmp_path, session_id="a1", policy_id="pol_a_only", clock=clock, mono=mono)
    a_2 = _make_collector(tmp_path, session_id="a2", policy_id="pol_a_only", clock=clock, mono=mono)
    _record_generic_trials(
        [a_1, a_2],
        axis="atlas_loop_rl",
        condition=cond_atlas,
        outcomes=[("success", "quest")] * 20,
        clock=clock,
        mono=mono,
        prefix="a_only",
    )

    summary = exam.evaluate(tmp_path)
    _assert_v353_shape(summary)
    assert exam.read_summary(tmp_path) == summary

    route_iso = _iso_utc(route_prior_end)
    combat_iso = _iso_utc(combat_prior_end)
    assert route_iso != combat_iso
    assert summary["axes"]["route_rl"]["verdict"] == "improved"
    assert summary["axes"]["route_rl"]["compared_at"] == route_iso
    assert summary["axes"]["combat_rl"]["verdict"] == "regressed"
    assert summary["axes"]["combat_rl"]["compared_at"] == combat_iso
    assert summary["axes"]["atlas_loop_rl"]["verdict"] == "baseline"
    assert summary["axes"]["atlas_loop_rl"]["compared_at"] is None
    assert summary["axes"]["trade_craft_rl"]["conditions_id"] is None
    assert summary["axes"]["trade_craft_rl"]["policy_id"] is None
    assert summary["axes"]["trade_craft_rl"]["compared_at"] is None
    assert summary["compared_at"] == combat_iso

    assert len({
        summary["axes"]["route_rl"]["conditions_id"],
        summary["axes"]["combat_rl"]["conditions_id"],
        summary["axes"]["atlas_loop_rl"]["conditions_id"],
    }) == 3
    assert len({
        summary["axes"]["route_rl"]["policy_id"],
        summary["axes"]["combat_rl"]["policy_id"],
        summary["axes"]["atlas_loop_rl"]["policy_id"],
    }) == 3

    latest_path = tmp_path / "vision_performance" / "latest.json"

    with_extra = json.loads(latest_path.read_text(encoding="utf-8"))
    with_extra["cohort_progress"] = 19
    with_extra["axes"]["route_rl"]["total_samples"] = 40
    latest_path.write_text(json.dumps(with_extra), encoding="utf-8")
    cleaned = exam.read_summary(tmp_path)
    _assert_v353_shape(cleaned)
    assert cleaned == summary

    bad_cases = [
        lambda d: d["axes"]["route_rl"].__setitem__("conditions_id", "raw_secret_cond"),
        lambda d: d["axes"]["route_rl"].__setitem__("policy_id", "raw_secret_pol"),
        lambda d: d["axes"]["route_rl"].__setitem__("compared_at", "not-an-iso"),
        lambda d: d["axes"]["route_rl"].__setitem__("compared_at", None),
        lambda d: d["axes"]["atlas_loop_rl"].__setitem__("compared_at", route_iso),
        lambda d: d["axes"]["trade_craft_rl"].__setitem__("conditions_id", "a" * 24),
        lambda d: d["axes"]["trade_craft_rl"].__setitem__("policy_id", "b" * 24),
    ]
    for mutate in bad_cases:
        tampered = json.loads(json.dumps(summary))
        mutate(tampered)
        latest_path.write_text(json.dumps(tampered), encoding="utf-8")
        fallback = exam.read_summary(tmp_path)
        _assert_v353_shape(fallback)
        assert fallback["axes"]["route_rl"]["samples"] == 0
        assert "raw_secret" not in json.dumps(fallback)


def test_prior_rollover_from_first20_unknown_and_third_cohort_at_60(tmp_path: Path) -> None:
    clock = _ManualClock(1700040000.0)
    mono = _ManualClock(10.0)
    cond = stable_condition_hash(difficulty="tier_1", task="trade_roll", area="hideout_1")

    old_c1 = _make_collector(tmp_path, session_id="to1", policy_id="pol_t_old", clock=clock, mono=mono)
    old_c2 = _make_collector(tmp_path, session_id="to2", policy_id="pol_t_old", clock=clock, mono=mono)
    _record_generic_trials(
        [old_c1, old_c2],
        axis="trade_craft_rl",
        condition=cond,
        outcomes=[("unknown", "unconfirmed")] * 20,
        clock=clock,
        mono=mono,
        prefix="t_old_unk",
    )
    prior_verified_end = _record_generic_trials(
        [old_c1, old_c2],
        axis="trade_craft_rl",
        condition=cond,
        outcomes=[("success", "crafted")] * 2 + [("failure", "loss")] * 18,
        clock=clock,
        mono=mono,
        prefix="t_old_ver",
    )

    clock.advance(500.0)
    mono.advance(500.0)
    new_c1 = _make_collector(tmp_path, session_id="tn1", policy_id="pol_t_new", clock=clock, mono=mono)
    new_c2 = _make_collector(tmp_path, session_id="tn2", policy_id="pol_t_new", clock=clock, mono=mono)
    _record_generic_trials(
        [new_c1, new_c2],
        axis="trade_craft_rl",
        condition=cond,
        outcomes=[("unknown", "unconfirmed")] * 20
        + [("success", "crafted")] * 10
        + [("failure", "loss")] * 10,
        clock=clock,
        mono=mono,
        prefix="t_new_40",
    )
    at_40 = exam.evaluate(tmp_path)
    _assert_v353_shape(at_40)
    assert at_40["axes"]["trade_craft_rl"]["score"] == 50.0
    assert at_40["axes"]["trade_craft_rl"]["compared_at"] == _iso_utc(prior_verified_end)

    _record_generic_trials(
        [new_c1, new_c2],
        axis="trade_craft_rl",
        condition=cond,
        outcomes=[("success", "crafted")] * 20,
        clock=clock,
        mono=mono,
        prefix="t_new_60",
    )
    at_60 = exam.evaluate(tmp_path)
    _assert_v353_shape(at_60)
    assert at_60["axes"]["trade_craft_rl"]["samples"] == 20
    assert at_60["axes"]["trade_craft_rl"]["successes"] == 20
    assert at_60["axes"]["trade_craft_rl"]["score"] == 100.0
    assert at_60["axes"]["trade_craft_rl"]["delta"] == 90.0
    assert at_60["axes"]["trade_craft_rl"]["verdict"] == "improved"
    assert at_60["axes"]["trade_craft_rl"]["compared_at"] == _iso_utc(prior_verified_end)
