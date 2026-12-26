from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import re

from play_runtime.vision_meta_rl import META_AXES
from play_runtime import vision_performance_exam as exam


OPAQUE_HEX_RE = re.compile(r"[0-9a-f]{16,64}")


def _write_lines(root: Path, lines: list[object]) -> Path:
    perf_dir = root / "vision_performance"
    perf_dir.mkdir(parents=True, exist_ok=True)
    events_path = perf_dir / "events.jsonl"
    raw_lines: list[str] = []
    for item in lines:
        if isinstance(item, str):
            raw_lines.append(item)
        else:
            raw_lines.append(json.dumps(item, ensure_ascii=False))
    events_path.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
    return events_path


def _event(
    *,
    axis: str,
    session_id: str,
    trial_id: str,
    evidence_id: str,
    condition: str,
    policy_id: str,
    ts: float,
    outcome: str,
    evidence: str,
    version: object = 1,
) -> dict[str, object]:
    return {
        "version": version,
        "axis": axis,
        "session_id": session_id,
        "trial_id": trial_id,
        "evidence_id": evidence_id,
        "condition": condition,
        "policy_id": policy_id,
        "ts": ts,
        "outcome": outcome,
        "evidence": evidence,
    }


def _make_trials(
    *,
    axis: str,
    session_id: str,
    condition: str,
    policy_id: str,
    start_ts: float,
    outcomes: list[tuple[str, str]],
    trial_prefix: str = "t",
    evidence_prefix: str = "ev",
) -> list[dict[str, object]]:
    return _make_multi_session_trials(
        axis=axis,
        session_ids=[session_id],
        condition=condition,
        policy_id=policy_id,
        start_ts=start_ts,
        outcomes=outcomes,
        trial_prefix=trial_prefix,
        evidence_prefix=evidence_prefix,
    )


def _make_multi_session_trials(
    *,
    axis: str,
    session_ids: list[str],
    condition: str,
    policy_id: str,
    start_ts: float,
    outcomes: list[tuple[str, str]],
    trial_prefix: str = "t",
    evidence_prefix: str = "ev",
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for idx, (outcome, evidence) in enumerate(outcomes):
        sess = session_ids[idx % len(session_ids)]
        t_id = f"{trial_prefix}_{idx}"
        ts_open = start_ts + idx * 2.0
        rows.append(
            _event(
                axis=axis,
                session_id=sess,
                trial_id=t_id,
                evidence_id=f"{evidence_prefix}_open_{idx}",
                condition=condition,
                policy_id=policy_id,
                ts=ts_open,
                outcome="pending",
                evidence="",
            )
        )
        if outcome != "pending":
            rows.append(
                _event(
                    axis=axis,
                    session_id=sess,
                    trial_id=t_id,
                    evidence_id=f"{evidence_prefix}_term_{idx}",
                    condition=condition,
                    policy_id=policy_id,
                    ts=ts_open + 1.0,
                    outcome=outcome,
                    evidence=evidence,
                )
            )
    return rows


def _assert_valid_summary_shape(summary: dict[str, object]) -> None:
    expected_top = {
        "version",
        "exam_id",
        "conditions_id",
        "policy_id",
        "evaluated_at",
        "compared_at",
        "minimum_samples",
        "axes",
    }
    assert set(summary.keys()) == expected_top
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
    expected_axis_keys = {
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
    for ax in META_AXES:
        row = axes[ax]
        assert set(row.keys()) == expected_axis_keys
        assert row["samples"] == (
            row["successes"] + row["failures"] + row["pending"] + row["unknown"]
        )
        confirmed = row["successes"] + row["failures"]
        if row["samples"] == 0:
            assert row["score_min"] is None
            assert row["score_max"] is None
        else:
            assert 0.0 <= row["score_min"] <= row["score_max"] <= 100.0
        if confirmed == 0:
            assert row["score"] is None
            assert row["ci_low"] is None
            assert row["ci_high"] is None
        else:
            assert row["score_min"] <= row["score"] <= row["score_max"]
            assert row["ci_low"] <= row["score"] <= row["ci_high"]


def test_empty_and_missing_events_and_readonly_summary(tmp_path: Path) -> None:
    before = exam.read_summary(tmp_path)
    _assert_valid_summary_shape(before)
    assert before["compared_at"] is None
    assert not (tmp_path / "vision_performance").exists()
    for ax in META_AXES:
        row = before["axes"][ax]
        assert row["samples"] == 0
        assert row["score"] is None
        assert row["score_min"] is None
        assert row["score_max"] is None
        assert row["ci_low"] is None
        assert row["ci_high"] is None
        assert row["delta"] is None
        assert row["verdict"] == "insufficient"

    evaluated = exam.evaluate(tmp_path)
    _assert_valid_summary_shape(evaluated)
    assert (tmp_path / "vision_performance" / "latest.json").is_file()
    assert (tmp_path / "vision_performance" / "results.jsonl").is_file()
    loaded = exam.read_summary(tmp_path)
    assert loaded == evaluated


def test_opaque_hashed_ids_no_raw_leakage_and_korean_identifiers(tmp_path: Path) -> None:
    raw_cond = "액트2_데샤르.조건-1:v2"
    raw_policy = "정책_비밀모델-01:alpha"
    raw_session = "세션_001.run"
    raw_trial = "시행_001"
    raw_ev = "증거_비밀_001"
    rows = [
        _event(
            axis="route_rl",
            session_id=raw_session,
            trial_id=raw_trial,
            evidence_id="open_001",
            condition=raw_cond,
            policy_id=raw_policy,
            ts=1000.0,
            outcome="pending",
            evidence="",
        ),
        _event(
            axis="route_rl",
            session_id=raw_session,
            trial_id=raw_trial,
            evidence_id=raw_ev,
            condition=raw_cond,
            policy_id=raw_policy,
            ts=1001.0,
            outcome="success",
            evidence="frontier",
        ),
    ]
    _write_lines(tmp_path, rows)
    summary = exam.evaluate(tmp_path)
    _assert_valid_summary_shape(summary)
    assert summary["axes"]["route_rl"]["samples"] == 1
    assert summary["axes"]["route_rl"]["successes"] == 1
    assert summary["axes"]["route_rl"]["score"] == 100.0
    assert summary["axes"]["route_rl"]["score_min"] == 100.0
    assert summary["axes"]["route_rl"]["score_max"] == 100.0
    assert summary["axes"]["route_rl"]["verdict"] == "insufficient"

    serialized = json.dumps(summary, ensure_ascii=False)
    latest_text = (tmp_path / "vision_performance" / "latest.json").read_text(encoding="utf-8")
    results_text = (tmp_path / "vision_performance" / "results.jsonl").read_text(encoding="utf-8")
    for raw_token in (raw_cond, raw_policy, raw_session, raw_trial, raw_ev, "frontier"):
        assert raw_token not in serialized
        assert raw_token not in latest_text
        assert raw_token not in results_text


def test_pending_first_and_exact_terminal_matching(tmp_path: Path) -> None:
    rows = [
        _event(
            axis="route_rl",
            session_id="s1",
            trial_id="orphan",
            evidence_id="ev_orphan",
            condition="c1",
            policy_id="p1",
            ts=10.0,
            outcome="success",
            evidence="exit",
        ),
        _event(
            axis="route_rl",
            session_id="s1",
            trial_id="t1",
            evidence_id="ev_open_1",
            condition="c1",
            policy_id="p1",
            ts=20.0,
            outcome="pending",
            evidence="opp",
        ),
        _event(
            axis="route_rl",
            session_id="s1",
            trial_id="t1",
            evidence_id="ev_early",
            condition="c1",
            policy_id="p1",
            ts=19.0,
            outcome="success",
            evidence="exit",
        ),
        _event(
            axis="combat_rl",
            session_id="s1",
            trial_id="t1",
            evidence_id="ev_wrong_axis",
            condition="c1",
            policy_id="p1",
            ts=21.0,
            outcome="success",
            evidence="kill",
        ),
        _event(
            axis="route_rl",
            session_id="s1",
            trial_id="t1",
            evidence_id="ev_wrong_cond",
            condition="c2",
            policy_id="p1",
            ts=22.0,
            outcome="success",
            evidence="exit",
        ),
        _event(
            axis="route_rl",
            session_id="s1",
            trial_id="t1",
            evidence_id="ev_wrong_pol",
            condition="c1",
            policy_id="p2",
            ts=23.0,
            outcome="success",
            evidence="exit",
        ),
        _event(
            axis="route_rl",
            session_id="s1",
            trial_id="t1",
            evidence_id="ev_diff_terminal_id",
            condition="c1",
            policy_id="p1",
            ts=24.0,
            outcome="success",
            evidence="distance",
        ),
        _event(
            axis="route_rl",
            session_id="s1",
            trial_id="t1",
            evidence_id="ev_second_overwrite",
            condition="c1",
            policy_id="p1",
            ts=25.0,
            outcome="failure",
            evidence="death",
        ),
    ]
    _write_lines(tmp_path, rows)
    summary = exam.evaluate(tmp_path)
    route = summary["axes"]["route_rl"]
    assert route["samples"] == 1
    assert route["successes"] == 1
    assert route["failures"] == 0
    assert route["pending"] == 0
    assert summary["axes"]["combat_rl"]["samples"] == 0


def test_evidence_whitelists_and_no_action_or_rl_score_as_success(tmp_path: Path) -> None:
    valid_by_axis = {
        "route_rl": ["frontier", "distance", "exit"],
        "combat_rl": ["kill", "evade"],
        "atlas_loop_rl": ["quest", "map_clear"],
        "trade_craft_rl": ["settled", "crafted"],
        "build_research_rl": ["upgrade"],
    }
    invalid_success_evidence = {
        "route_rl": ["kill", "action", "rl_score", "reward", ""],
        "combat_rl": ["frontier", "action", "rl_score"],
        "atlas_loop_rl": ["exit", "rl_score"],
        "trade_craft_rl": ["upgrade", "action"],
        "build_research_rl": ["crafted", "rl_score"],
    }
    failure_valid = ["death", "timeout", "stuck", "loss", "regression"]

    rows: list[dict[str, object]] = []
    ts = 100.0
    counter = 0
    for axis in META_AXES:
        for ev in valid_by_axis[axis]:
            counter += 1
            rows.extend(
                _make_trials(
                    axis=axis,
                    session_id="s1",
                    condition="c1",
                    policy_id="p1",
                    start_ts=ts,
                    outcomes=[("success", ev)],
                    trial_prefix=f"ok_{axis}_{counter}",
                    evidence_prefix=f"ev_ok_{counter}",
                )
            )
            ts += 5.0
        for ev in invalid_success_evidence[axis]:
            counter += 1
            rows.extend(
                _make_trials(
                    axis=axis,
                    session_id="s1",
                    condition="c1",
                    policy_id="p1",
                    start_ts=ts,
                    outcomes=[("success", ev)],
                    trial_prefix=f"bad_{axis}_{counter}",
                    evidence_prefix=f"ev_bad_{counter}",
                )
            )
            ts += 5.0
    for ev in failure_valid:
        counter += 1
        rows.extend(
            _make_trials(
                axis="combat_rl",
                session_id="s1",
                condition="c1",
                policy_id="p1",
                start_ts=ts,
                outcomes=[("failure", ev)],
                trial_prefix=f"fail_{counter}",
                evidence_prefix=f"ev_fail_{counter}",
            )
        )
        ts += 5.0
    counter += 1
    rows.extend(
        _make_trials(
            axis="combat_rl",
            session_id="s1",
            condition="c1",
            policy_id="p1",
            start_ts=ts,
            outcomes=[("failure", "not_a_failure_reason")],
            trial_prefix=f"fail_bad_{counter}",
            evidence_prefix=f"ev_fail_bad_{counter}",
        )
    )

    _write_lines(tmp_path, rows)
    summary = exam.evaluate(tmp_path)
    _assert_valid_summary_shape(summary)
    assert summary["axes"]["route_rl"]["successes"] == 3
    assert summary["axes"]["route_rl"]["unknown"] == 5
    assert summary["axes"]["route_rl"]["score"] == 100.0
    assert summary["axes"]["route_rl"]["score_min"] == 37.5
    assert summary["axes"]["route_rl"]["score_max"] == 100.0
    assert summary["axes"]["combat_rl"]["successes"] == 2
    assert summary["axes"]["combat_rl"]["failures"] == 5
    assert summary["axes"]["combat_rl"]["unknown"] == 4
    assert summary["axes"]["combat_rl"]["score"] == round((2.0 / 7.0) * 100.0, 4)
    assert summary["axes"]["combat_rl"]["score_min"] == round((2.0 / 11.0) * 100.0, 4)
    assert summary["axes"]["combat_rl"]["score_max"] == round((6.0 / 11.0) * 100.0, 4)
    assert summary["axes"]["atlas_loop_rl"]["successes"] == 2
    assert summary["axes"]["atlas_loop_rl"]["unknown"] == 2
    assert summary["axes"]["trade_craft_rl"]["successes"] == 2
    assert summary["axes"]["trade_craft_rl"]["unknown"] == 2
    assert summary["axes"]["build_research_rl"]["successes"] == 1
    assert summary["axes"]["build_research_rl"]["unknown"] == 2


def test_one_terminal_evidence_cannot_credit_or_penalize_twice_across_axes(tmp_path: Path) -> None:
    rows = [
        _event(
            axis="route_rl",
            session_id="s1",
            trial_id="t1",
            evidence_id="shared_credit_ev",
            condition="c1",
            policy_id="p1",
            ts=10.0,
            outcome="pending",
            evidence="",
        ),
        _event(
            axis="combat_rl",
            session_id="s1",
            trial_id="t2",
            evidence_id="open_t2",
            condition="c1",
            policy_id="p1",
            ts=11.0,
            outcome="pending",
            evidence="",
        ),
        _event(
            axis="route_rl",
            session_id="s1",
            trial_id="t1",
            evidence_id="shared_credit_ev",
            condition="c1",
            policy_id="p1",
            ts=12.0,
            outcome="success",
            evidence="exit",
        ),
        _event(
            axis="combat_rl",
            session_id="s1",
            trial_id="t2",
            evidence_id="shared_credit_ev",
            condition="c1",
            policy_id="p1",
            ts=13.0,
            outcome="success",
            evidence="kill",
        ),
        _event(
            axis="atlas_loop_rl",
            session_id="s1",
            trial_id="t3",
            evidence_id="open_t3",
            condition="c1",
            policy_id="p1",
            ts=14.0,
            outcome="pending",
            evidence="",
        ),
        _event(
            axis="trade_craft_rl",
            session_id="s1",
            trial_id="t4",
            evidence_id="open_t4",
            condition="c1",
            policy_id="p1",
            ts=15.0,
            outcome="pending",
            evidence="",
        ),
        _event(
            axis="atlas_loop_rl",
            session_id="s1",
            trial_id="t3",
            evidence_id="shared_penalty_ev",
            condition="c1",
            policy_id="p1",
            ts=16.0,
            outcome="failure",
            evidence="death",
        ),
        _event(
            axis="trade_craft_rl",
            session_id="s1",
            trial_id="t4",
            evidence_id="shared_penalty_ev",
            condition="c1",
            policy_id="p1",
            ts=17.0,
            outcome="failure",
            evidence="death",
        ),
    ]
    _write_lines(tmp_path, rows)
    summary = exam.evaluate(tmp_path)
    _assert_valid_summary_shape(summary)
    assert summary["axes"]["route_rl"]["successes"] == 1
    assert summary["axes"]["combat_rl"]["successes"] == 0
    assert summary["axes"]["combat_rl"]["pending"] == 1
    assert summary["axes"]["combat_rl"]["score"] is None
    assert summary["axes"]["combat_rl"]["score_min"] == 0.0
    assert summary["axes"]["combat_rl"]["score_max"] == 100.0
    assert summary["axes"]["atlas_loop_rl"]["failures"] == 1
    assert summary["axes"]["trade_craft_rl"]["failures"] == 0
    assert summary["axes"]["trade_craft_rl"]["pending"] == 1
    assert summary["axes"]["trade_craft_rl"]["score"] is None


def test_fixed_first_20_chronological_and_no_cherry_picking_or_hiding_pending(tmp_path: Path) -> None:
    later_successes = _make_trials(
        axis="route_rl",
        session_id="s1",
        condition="c1",
        policy_id="p1",
        start_ts=500.0,
        outcomes=[("success", "frontier")] * 10,
        trial_prefix="late",
        evidence_prefix="ev_late",
    )
    first_20_outcomes = [("success", "frontier")] * 5 + [("failure", "stuck")] * 15
    earlier = _make_trials(
        axis="route_rl",
        session_id="s1",
        condition="c1",
        policy_id="p1",
        start_ts=100.0,
        outcomes=first_20_outcomes,
        trial_prefix="early",
        evidence_prefix="ev_early",
    )
    combat_outcomes = (
        [("success", "kill")] * 10
        + [("pending", "")]
        + [("success", "kill")] * 14
    )
    combat_rows = _make_trials(
        axis="combat_rl",
        session_id="s1",
        condition="c1",
        policy_id="p1",
        start_ts=100.0,
        outcomes=combat_outcomes,
        trial_prefix="cmb",
        evidence_prefix="ev_cmb",
    )
    _write_lines(tmp_path, later_successes + earlier + combat_rows)
    summary = exam.evaluate(tmp_path)
    _assert_valid_summary_shape(summary)

    route = summary["axes"]["route_rl"]
    assert route["samples"] == 20
    assert route["successes"] == 5
    assert route["failures"] == 15
    assert route["score"] == 25.0
    assert route["score_min"] == 25.0
    assert route["score_max"] == 25.0
    assert route["verdict"] == "baseline"

    combat = summary["axes"]["combat_rl"]
    assert combat["samples"] == 20
    assert combat["successes"] == 19
    assert combat["failures"] == 0
    assert combat["pending"] == 1
    assert combat["score"] == 100.0
    assert combat["score_min"] == 95.0
    assert combat["score_max"] == 100.0
    assert combat["delta"] is None
    assert combat["verdict"] == "insufficient"


def test_wilson_comparison_multi_session_and_unknown_insufficient(tmp_path: Path) -> None:
    rows: list[dict[str, object]] = []
    old_sessions = ["s_old_1", "s_old_2"]
    new_sessions = ["s_new_1", "s_new_2"]
    rows.extend(
        _make_multi_session_trials(
            axis="route_rl",
            session_ids=old_sessions,
            condition="cond_a",
            policy_id="pol_v1",
            start_ts=100.0,
            outcomes=[("success", "exit")] * 2 + [("failure", "timeout")] * 18,
            trial_prefix="r1",
            evidence_prefix="er1",
        )
    )
    rows.extend(
        _make_multi_session_trials(
            axis="combat_rl",
            session_ids=old_sessions,
            condition="cond_a",
            policy_id="pol_v1",
            start_ts=100.0,
            outcomes=[("success", "kill")] * 18 + [("failure", "death")] * 2,
            trial_prefix="c1",
            evidence_prefix="ec1",
        )
    )
    rows.extend(
        _make_multi_session_trials(
            axis="atlas_loop_rl",
            session_ids=old_sessions,
            condition="cond_a",
            policy_id="pol_v1",
            start_ts=100.0,
            outcomes=[("success", "map_clear")] * 10 + [("failure", "timeout")] * 10,
            trial_prefix="a1",
            evidence_prefix="ea1",
        )
    )
    rows.extend(
        _make_multi_session_trials(
            axis="trade_craft_rl",
            session_ids=old_sessions,
            condition="cond_a",
            policy_id="pol_v1",
            start_ts=100.0,
            outcomes=[("success", "settled")] * 2 + [("failure", "loss")] * 18,
            trial_prefix="t1",
            evidence_prefix="et1",
        )
    )
    rows.extend(
        _make_multi_session_trials(
            axis="build_research_rl",
            session_ids=old_sessions,
            condition="cond_a",
            policy_id="pol_v1",
            start_ts=100.0,
            outcomes=[("success", "upgrade")] * 19 + [("failure", "regression")] * 1,
            trial_prefix="b1",
            evidence_prefix="eb1",
        )
    )

    rows.extend(
        _make_multi_session_trials(
            axis="route_rl",
            session_ids=new_sessions,
            condition="cond_a",
            policy_id="pol_v2",
            start_ts=500.0,
            outcomes=[("success", "exit")] * 18 + [("failure", "timeout")] * 2,
            trial_prefix="r2",
            evidence_prefix="er2",
        )
    )
    rows.extend(
        _make_multi_session_trials(
            axis="combat_rl",
            session_ids=new_sessions,
            condition="cond_a",
            policy_id="pol_v2",
            start_ts=500.0,
            outcomes=[("success", "kill")] * 2 + [("failure", "death")] * 18,
            trial_prefix="c2",
            evidence_prefix="ec2",
        )
    )
    rows.extend(
        _make_multi_session_trials(
            axis="atlas_loop_rl",
            session_ids=new_sessions,
            condition="cond_a",
            policy_id="pol_v2",
            start_ts=500.0,
            outcomes=[("success", "map_clear")] * 13 + [("failure", "timeout")] * 7,
            trial_prefix="a2",
            evidence_prefix="ea2",
        )
    )
    rows.extend(
        _make_multi_session_trials(
            axis="trade_craft_rl",
            session_ids=new_sessions,
            condition="cond_a",
            policy_id="pol_v2",
            start_ts=500.0,
            outcomes=[("success", "settled")] * 19 + [("unknown", "ambiguous")],
            trial_prefix="t2",
            evidence_prefix="et2",
        )
    )
    rows.extend(
        _make_multi_session_trials(
            axis="build_research_rl",
            session_ids=new_sessions,
            condition="cond_a",
            policy_id="pol_v2",
            start_ts=500.0,
            outcomes=[("success", "upgrade")] * 1 + [("failure", "regression")] * 18 + [("unknown", "unclear")],
            trial_prefix="b2",
            evidence_prefix="eb2",
        )
    )

    _write_lines(tmp_path, rows)
    summary = exam.evaluate(tmp_path)
    _assert_valid_summary_shape(summary)
    assert summary["compared_at"] is not None

    route = summary["axes"]["route_rl"]
    assert route["score"] == 90.0
    assert route["score_min"] == 90.0
    assert route["score_max"] == 90.0
    assert route["delta"] == 80.0
    assert route["verdict"] == "improved"
    assert route["ci_low"] > 65.0 and route["ci_high"] < 100.0

    combat = summary["axes"]["combat_rl"]
    assert combat["score"] == 10.0
    assert combat["delta"] == -80.0
    assert combat["verdict"] == "regressed"

    atlas = summary["axes"]["atlas_loop_rl"]
    assert atlas["score"] == 65.0
    assert atlas["delta"] == 15.0
    assert atlas["verdict"] == "inconclusive"

    trade = summary["axes"]["trade_craft_rl"]
    assert trade["score"] == 100.0
    assert trade["score_min"] == 95.0
    assert trade["score_max"] == 100.0
    assert trade["unknown"] == 1
    assert trade["delta"] is None
    assert trade["verdict"] == "insufficient"

    build = summary["axes"]["build_research_rl"]
    assert build["score"] == round((1.0 / 19.0) * 100.0, 4)
    assert build["score_min"] == 5.0
    assert build["score_max"] == 10.0
    assert build["unknown"] == 1
    assert build["delta"] is None
    assert build["verdict"] == "insufficient"


def test_comparison_requires_identical_condition_and_disjoint_completed_trials(tmp_path: Path) -> None:
    diff_cond_dir = tmp_path / "diff_cond"
    rows_diff = _make_multi_session_trials(
        axis="route_rl",
        session_ids=["s1a", "s1b"],
        condition="cond_a",
        policy_id="pol_1",
        start_ts=100.0,
        outcomes=[("success", "exit")] * 2 + [("failure", "stuck")] * 18,
        trial_prefix="p1",
        evidence_prefix="e1",
    ) + _make_multi_session_trials(
        axis="route_rl",
        session_ids=["s2a", "s2b"],
        condition="cond_b",
        policy_id="pol_2",
        start_ts=200.0,
        outcomes=[("success", "exit")] * 19 + [("failure", "stuck")] * 1,
        trial_prefix="p2",
        evidence_prefix="e2",
    )
    _write_lines(diff_cond_dir, rows_diff)
    s_diff = exam.evaluate(diff_cond_dir)
    assert s_diff["compared_at"] is None
    assert s_diff["axes"]["route_rl"]["verdict"] == "baseline"
    assert s_diff["axes"]["route_rl"]["delta"] is None

    overlap_dir = tmp_path / "overlap"
    rows_overlap = _make_trials(
        axis="route_rl",
        session_id="same_sess",
        condition="cond_a",
        policy_id="pol_1",
        start_ts=100.0,
        outcomes=[("success", "exit")] * 2 + [("failure", "stuck")] * 18,
        trial_prefix="shared_trial",
        evidence_prefix="e1",
    ) + _make_trials(
        axis="route_rl",
        session_id="same_sess",
        condition="cond_a",
        policy_id="pol_2",
        start_ts=200.0,
        outcomes=[("success", "exit")] * 19 + [("failure", "stuck")] * 1,
        trial_prefix="shared_trial",
        evidence_prefix="e2",
    )
    _write_lines(overlap_dir, rows_overlap)
    s_overlap = exam.evaluate(overlap_dir)
    assert s_overlap["compared_at"] is None
    assert s_overlap["axes"]["route_rl"]["verdict"] == "baseline"
    assert s_overlap["axes"]["route_rl"]["delta"] is None

    incomplete_prior_dir = tmp_path / "incomplete_prior"
    rows_incomplete = _make_multi_session_trials(
        axis="route_rl",
        session_ids=["s1a", "s1b"],
        condition="cond_a",
        policy_id="pol_1",
        start_ts=100.0,
        outcomes=[("success", "exit")] * 19 + [("pending", "")],
        trial_prefix="p1",
        evidence_prefix="e1",
    ) + _make_multi_session_trials(
        axis="route_rl",
        session_ids=["s2a", "s2b"],
        condition="cond_a",
        policy_id="pol_2",
        start_ts=200.0,
        outcomes=[("success", "exit")] * 20,
        trial_prefix="p2",
        evidence_prefix="e2",
    )
    _write_lines(incomplete_prior_dir, rows_incomplete)
    s_inc = exam.evaluate(incomplete_prior_dir)
    assert s_inc["compared_at"] is None
    assert s_inc["axes"]["route_rl"]["verdict"] == "baseline"
    assert s_inc["axes"]["route_rl"]["delta"] is None


def test_malformed_logs_invalid_identifiers_and_duplicates_safe(tmp_path: Path) -> None:
    valid_pair = _make_trials(
        axis="combat_rl",
        session_id="sess_1",
        condition="cond_1",
        policy_id="pol_1",
        start_ts=50.0,
        outcomes=[("success", "evade")],
        trial_prefix="ok",
        evidence_prefix="evok",
    )
    bad_lines: list[object] = [
        "{partial json without end",
        "[]",
        "123",
        '{"version":1,"version":1,"axis":"combat_rl"}',
        '{"version":1,"axis":"combat_rl","session_id":"s","trial_id":"t","evidence_id":"e","condition":"c","policy_id":"p","ts":NaN,"outcome":"pending","evidence":""}',
        _event(axis="combat_rl", session_id="s", trial_id="t1", evidence_id="e1", condition="c1", policy_id="p1", ts=1.0, outcome="pending", evidence="", version=2),
        _event(axis="combat_rl", session_id="s", trial_id="t2", evidence_id="e2", condition="c1", policy_id="p1", ts=1.0, outcome="pending", evidence="", version=True),
        _event(axis="unknown_axis", session_id="s", trial_id="t3", evidence_id="e3", condition="c1", policy_id="p1", ts=1.0, outcome="pending", evidence=""),
        _event(axis="combat_rl", session_id="", trial_id="t4", evidence_id="e4", condition="c1", policy_id="p1", ts=1.0, outcome="pending", evidence=""),
        _event(axis="combat_rl", session_id="a" * 129, trial_id="t5", evidence_id="e5", condition="c1", policy_id="p1", ts=1.0, outcome="pending", evidence=""),
        _event(axis="combat_rl", session_id="bad space", trial_id="t6", evidence_id="e6", condition="c1", policy_id="p1", ts=1.0, outcome="pending", evidence=""),
        _event(axis="combat_rl", session_id="../escape", trial_id="t7", evidence_id="e7", condition="c1", policy_id="p1", ts=1.0, outcome="pending", evidence=""),
        _event(axis="combat_rl", session_id="s", trial_id="t8", evidence_id="e8", condition="c1", policy_id="p1", ts=-5.0, outcome="pending", evidence=""),
        _event(axis="combat_rl", session_id="s", trial_id="t9", evidence_id="e9", condition="c1", policy_id="p1", ts=True, outcome="pending", evidence=""),
        _event(axis="combat_rl", session_id="s", trial_id="t10", evidence_id="e10", condition="c1", policy_id="p1", ts=1.0, outcome="invalid_outcome", evidence=""),
    ]
    _write_lines(tmp_path, bad_lines + valid_pair + valid_pair)
    summary = exam.evaluate(tmp_path)
    _assert_valid_summary_shape(summary)
    assert summary["axes"]["combat_rl"]["samples"] == 1
    assert summary["axes"]["combat_rl"]["successes"] == 1
    assert math.isclose(summary["axes"]["combat_rl"]["score"], 100.0)


def test_history_idempotent_append_partial_results_and_sanitized_read(tmp_path: Path) -> None:
    perf_dir = tmp_path / "vision_performance"
    perf_dir.mkdir(parents=True, exist_ok=True)
    (perf_dir / "results.jsonl").write_text('{"corrupt_partial":', encoding="utf-8")

    rows = _make_multi_session_trials(
        axis="route_rl",
        session_ids=["s1a", "s1b"],
        condition="c1",
        policy_id="p1",
        start_ts=10.0,
        outcomes=[("success", "frontier")] * 20,
        trial_prefix="t",
        evidence_prefix="ev",
    )
    _write_lines(tmp_path, rows)

    first = exam.evaluate(tmp_path)
    second = exam.evaluate(tmp_path)
    assert first == second
    assert exam.read_summary(tmp_path) == first

    result_lines = [
        ln for ln in (perf_dir / "results.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(result_lines) == 2
    parsed_valid = json.loads(result_lines[1])
    assert parsed_valid == first
    tmp_leftovers = [p for p in perf_dir.iterdir() if p.name.endswith(".tmp")]
    assert tmp_leftovers == []

    rows_v2 = rows + _make_multi_session_trials(
        axis="route_rl",
        session_ids=["s2a", "s2b"],
        condition="c1",
        policy_id="p2",
        start_ts=200.0,
        outcomes=[("failure", "death")] * 20,
        trial_prefix="t2",
        evidence_prefix="ev2",
    )
    _write_lines(tmp_path, rows_v2)
    third = exam.evaluate(tmp_path)
    assert third["exam_id"] != first["exam_id"]
    assert third["axes"]["route_rl"]["verdict"] == "regressed"
    assert exam.read_summary(tmp_path) == third
    result_lines_after = [
        ln for ln in (perf_dir / "results.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(result_lines_after) == 3

    tampered = dict(third)
    tampered["raw_secret"] = "should_not_appear"
    tampered["axes"] = dict(third["axes"])
    tampered["axes"]["extra_axis"] = {"samples": 99}
    (perf_dir / "latest.json").write_text(json.dumps(tampered), encoding="utf-8")
    sanitized = exam.read_summary(tmp_path)
    _assert_valid_summary_shape(sanitized)
    assert "raw_secret" not in sanitized
    assert "extra_axis" not in sanitized["axes"]

    tampered_id = dict(third)
    tampered_id["policy_id"] = "raw_secret_policy_name"
    (perf_dir / "latest.json").write_text(json.dumps(tampered_id), encoding="utf-8")
    fallback = exam.read_summary(tmp_path)
    _assert_valid_summary_shape(fallback)
    assert fallback["axes"]["route_rl"]["samples"] == 0
    assert "raw_secret_policy_name" not in json.dumps(fallback)

    (perf_dir / "latest.json").write_text("{broken json", encoding="utf-8")
    fallback_broken = exam.read_summary(tmp_path)
    _assert_valid_summary_shape(fallback_broken)
    assert fallback_broken["axes"]["route_rl"]["samples"] == 0

    tampered_verdict = json.loads(json.dumps(third))
    tampered_verdict["axes"]["route_rl"]["unknown"] = 1
    tampered_verdict["axes"]["route_rl"]["failures"] = 19
    tampered_verdict["axes"]["route_rl"]["verdict"] = "inconclusive"
    (perf_dir / "latest.json").write_text(json.dumps(tampered_verdict), encoding="utf-8")
    fallback_verdict = exam.read_summary(tmp_path)
    _assert_valid_summary_shape(fallback_verdict)
    assert fallback_verdict["axes"]["route_rl"]["samples"] == 0

    tampered_bounds = json.loads(json.dumps(third))
    tampered_bounds["axes"]["route_rl"]["score_min"] = 50.0
    (perf_dir / "latest.json").write_text(json.dumps(tampered_bounds), encoding="utf-8")
    fallback_bounds = exam.read_summary(tmp_path)
    _assert_valid_summary_shape(fallback_bounds)
    assert fallback_bounds["axes"]["route_rl"]["samples"] == 0


def test_invalid_utf8_exact_128_identifier_and_post20_idempotency(tmp_path: Path) -> None:
    perf_dir = tmp_path / "vision_performance"
    perf_dir.mkdir(parents=True, exist_ok=True)
    id_128 = "가" * 64 + "a1._:-" * 10 + "abcd"
    assert len(id_128) == 128

    rows = _make_trials(
        axis="atlas_loop_rl",
        session_id=id_128,
        condition=id_128,
        policy_id=id_128,
        start_ts=100.0,
        outcomes=[("success", "quest")] * 20,
        trial_prefix="q",
        evidence_prefix="evq",
    )
    raw_bytes = b"\xff\xfe\x80\n" + "\n".join(
        json.dumps(r, ensure_ascii=False) for r in rows
    ).encode("utf-8") + b"\n"
    (perf_dir / "events.jsonl").write_bytes(raw_bytes)

    first = exam.evaluate(tmp_path)
    assert first["axes"]["atlas_loop_rl"]["samples"] == 20
    assert first["axes"]["atlas_loop_rl"]["verdict"] == "baseline"
    assert id_128 not in json.dumps(first, ensure_ascii=False)

    extra_21st = _make_trials(
        axis="atlas_loop_rl",
        session_id=id_128,
        condition=id_128,
        policy_id=id_128,
        start_ts=900.0,
        outcomes=[("failure", "death")],
        trial_prefix="q21",
        evidence_prefix="evq21",
    )
    (perf_dir / "events.jsonl").write_bytes(
        raw_bytes
        + "\n".join(json.dumps(r, ensure_ascii=False) for r in extra_21st).encode("utf-8")
        + b"\n"
    )
    (perf_dir / "latest.json").unlink()
    second = exam.evaluate(tmp_path)
    assert second == first
    assert (perf_dir / "latest.json").is_file()
    lines = [
        ln for ln in (perf_dir / "results.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(lines) == 1

    (perf_dir / "latest.json").write_bytes(b"\xff\xfe")
    fallback_utf8 = exam.read_summary(tmp_path)
    _assert_valid_summary_shape(fallback_utf8)
    assert fallback_utf8["axes"]["atlas_loop_rl"]["samples"] == 0


def test_prior_unknown_is_insufficient_and_not_compared(tmp_path: Path) -> None:
    rows = _make_multi_session_trials(
        axis="build_research_rl",
        session_ids=["s1a", "s1b"],
        condition="c1",
        policy_id="pol_old",
        start_ts=100.0,
        outcomes=[("success", "upgrade")] * 2 + [("unknown", "missing_signal")] * 18,
        trial_prefix="b1",
        evidence_prefix="eb1",
    ) + _make_multi_session_trials(
        axis="build_research_rl",
        session_ids=["s2a", "s2b"],
        condition="c1",
        policy_id="pol_new",
        start_ts=500.0,
        outcomes=[("success", "upgrade")] * 20,
        trial_prefix="b2",
        evidence_prefix="eb2",
    )
    _write_lines(tmp_path, rows)
    summary = exam.evaluate(tmp_path)
    _assert_valid_summary_shape(summary)
    assert summary["compared_at"] is None
    build = summary["axes"]["build_research_rl"]
    assert build["score"] == 100.0
    assert build["score_min"] == 100.0
    assert build["score_max"] == 100.0
    assert build["delta"] is None
    assert build["verdict"] == "baseline"


def test_independent_latest_policy_and_condition_per_axis_and_combined_top_ids(tmp_path: Path) -> None:
    rows = (
        _make_multi_session_trials(
            axis="combat_rl",
            session_ids=["sc1a", "sc1b"],
            condition="cond_combat",
            policy_id="pol_combat_v1",
            start_ts=100.0,
            outcomes=[("success", "kill")] * 15 + [("failure", "death")] * 5,
            trial_prefix="c1",
            evidence_prefix="ec1",
        )
        + _make_trials(
            axis="atlas_loop_rl",
            session_id="sa1",
            condition="cond_atlas",
            policy_id="pol_atlas_v1",
            start_ts=150.0,
            outcomes=[("success", "quest")] * 8 + [("pending", "")] * 2,
            trial_prefix="a1",
            evidence_prefix="ea1",
        )
        + _make_multi_session_trials(
            axis="route_rl",
            session_ids=["sr1a", "sr1b"],
            condition="cond_route",
            policy_id="pol_route_v1",
            start_ts=200.0,
            outcomes=[("success", "exit")] * 2 + [("failure", "stuck")] * 18,
            trial_prefix="r1",
            evidence_prefix="er1",
        )
        + _make_multi_session_trials(
            axis="route_rl",
            session_ids=["sr2a", "sr2b"],
            condition="cond_route",
            policy_id="pol_route_v2",
            start_ts=500.0,
            outcomes=[("success", "exit")] * 18 + [("failure", "stuck")] * 2,
            trial_prefix="r2",
            evidence_prefix="er2",
        )
    )
    _write_lines(tmp_path, rows)
    first = exam.evaluate(tmp_path)
    _assert_valid_summary_shape(first)
    assert first["compared_at"] is not None

    assert first["axes"]["route_rl"]["samples"] == 20
    assert first["axes"]["route_rl"]["verdict"] == "improved"
    assert first["axes"]["route_rl"]["delta"] == 80.0

    assert first["axes"]["combat_rl"]["samples"] == 20
    assert first["axes"]["combat_rl"]["score"] == 75.0
    assert first["axes"]["combat_rl"]["verdict"] == "baseline"
    assert first["axes"]["combat_rl"]["delta"] is None

    assert first["axes"]["atlas_loop_rl"]["samples"] == 10
    assert first["axes"]["atlas_loop_rl"]["score"] == 100.0
    assert first["axes"]["atlas_loop_rl"]["score_min"] == 80.0
    assert first["axes"]["atlas_loop_rl"]["score_max"] == 100.0
    assert first["axes"]["atlas_loop_rl"]["verdict"] == "insufficient"

    rows_new_combat_policy = rows + _make_multi_session_trials(
        axis="combat_rl",
        session_ids=["sc2a", "sc2b"],
        condition="cond_combat",
        policy_id="pol_combat_v2",
        start_ts=600.0,
        outcomes=[("success", "kill")] * 15 + [("failure", "death")] * 5,
        trial_prefix="c2",
        evidence_prefix="ec2",
    )
    _write_lines(tmp_path, rows_new_combat_policy)
    second = exam.evaluate(tmp_path)
    _assert_valid_summary_shape(second)
    assert second["policy_id"] != first["policy_id"]
    assert second["conditions_id"] == first["conditions_id"]
    assert second["axes"]["route_rl"]["verdict"] == "improved"
    assert second["axes"]["combat_rl"]["verdict"] == "inconclusive"
    assert second["axes"]["combat_rl"]["delta"] == 0.0

    rows_new_atlas_cond = rows_new_combat_policy + _make_trials(
        axis="atlas_loop_rl",
        session_id="sa2",
        condition="cond_atlas_v2",
        policy_id="pol_atlas_v1",
        start_ts=700.0,
        outcomes=[("success", "quest")] * 5,
        trial_prefix="a2",
        evidence_prefix="ea2",
    )
    _write_lines(tmp_path, rows_new_atlas_cond)
    third = exam.evaluate(tmp_path)
    _assert_valid_summary_shape(third)
    assert third["conditions_id"] != second["conditions_id"]
    assert third["policy_id"] == second["policy_id"]
    for raw in ("cond_combat", "cond_route", "cond_atlas_v2", "pol_route_v2", "pol_combat_v2"):
        assert raw not in json.dumps(third)


def test_strictly_earlier_independent_time_windows_required(tmp_path: Path) -> None:
    overlap_dir = tmp_path / "overlap_time"
    rows_overlap = _make_multi_session_trials(
        axis="route_rl",
        session_ids=["s1a", "s1b"],
        condition="c1",
        policy_id="p1",
        start_ts=100.0,
        outcomes=[("success", "exit")] * 2 + [("failure", "stuck")] * 18,
        trial_prefix="p1",
        evidence_prefix="e1",
    ) + _make_multi_session_trials(
        axis="route_rl",
        session_ids=["s2a", "s2b"],
        condition="c1",
        policy_id="p2",
        start_ts=130.0,
        outcomes=[("success", "exit")] * 18 + [("failure", "stuck")] * 2,
        trial_prefix="p2",
        evidence_prefix="e2",
    )
    _write_lines(overlap_dir, rows_overlap)
    s_ov = exam.evaluate(overlap_dir)
    assert s_ov["compared_at"] is None
    assert s_ov["axes"]["route_rl"]["verdict"] == "baseline"
    assert s_ov["axes"]["route_rl"]["delta"] is None

    touch_dir = tmp_path / "touch_time"
    rows_touch = _make_multi_session_trials(
        axis="route_rl",
        session_ids=["s1a", "s1b"],
        condition="c1",
        policy_id="p1",
        start_ts=100.0,
        outcomes=[("success", "exit")] * 2 + [("failure", "stuck")] * 18,
        trial_prefix="p1",
        evidence_prefix="e1",
    ) + _make_multi_session_trials(
        axis="route_rl",
        session_ids=["s2a", "s2b"],
        condition="c1",
        policy_id="p2",
        start_ts=139.0,
        outcomes=[("success", "exit")] * 18 + [("failure", "stuck")] * 2,
        trial_prefix="p2",
        evidence_prefix="e2",
    )
    _write_lines(touch_dir, rows_touch)
    s_touch = exam.evaluate(touch_dir)
    assert s_touch["compared_at"] is None
    assert s_touch["axes"]["route_rl"]["verdict"] == "baseline"
    assert s_touch["axes"]["route_rl"]["delta"] is None

    slow_tail_dir = tmp_path / "slow_tail"
    prior_slow = _make_multi_session_trials(
        axis="route_rl",
        session_ids=["s1a", "s1b"],
        condition="c1",
        policy_id="p1",
        start_ts=100.0,
        outcomes=[("success", "exit")] * 2 + [("failure", "stuck")] * 18,
        trial_prefix="p1",
        evidence_prefix="e1",
    )
    prior_slow[1]["ts"] = 250.0
    latest_after = _make_multi_session_trials(
        axis="route_rl",
        session_ids=["s2a", "s2b"],
        condition="c1",
        policy_id="p2",
        start_ts=200.0,
        outcomes=[("success", "exit")] * 18 + [("failure", "stuck")] * 2,
        trial_prefix="p2",
        evidence_prefix="e2",
    )
    _write_lines(slow_tail_dir, prior_slow + latest_after)
    s_slow = exam.evaluate(slow_tail_dir)
    assert s_slow["compared_at"] is None
    assert s_slow["axes"]["route_rl"]["verdict"] == "baseline"
    assert s_slow["axes"]["route_rl"]["delta"] is None

    strict_dir = tmp_path / "strict_earlier"
    rows_strict = _make_multi_session_trials(
        axis="route_rl",
        session_ids=["s1a", "s1b"],
        condition="c1",
        policy_id="p1",
        start_ts=100.0,
        outcomes=[("success", "exit")] * 2 + [("failure", "stuck")] * 18,
        trial_prefix="p1",
        evidence_prefix="e1",
    ) + _make_multi_session_trials(
        axis="route_rl",
        session_ids=["s2a", "s2b"],
        condition="c1",
        policy_id="p2",
        start_ts=140.0,
        outcomes=[("success", "exit")] * 18 + [("failure", "stuck")] * 2,
        trial_prefix="p2",
        evidence_prefix="e2",
    )
    _write_lines(strict_dir, rows_strict)
    s_strict = exam.evaluate(strict_dir)
    assert s_strict["compared_at"] is not None
    assert s_strict["axes"]["route_rl"]["verdict"] == "improved"
    assert s_strict["axes"]["route_rl"]["delta"] == 80.0

    rollback_dir = tmp_path / "rollback"
    rows_rollback = rows_strict + _make_trials(
        axis="route_rl",
        session_id="s1c",
        condition="c1",
        policy_id="p1",
        start_ts=500.0,
        outcomes=[("success", "exit")],
        trial_prefix="p1_late",
        evidence_prefix="e1_late",
    )
    _write_lines(rollback_dir, rows_rollback)
    s_rb = exam.evaluate(rollback_dir)
    assert s_rb["compared_at"] is None
    assert s_rb["axes"]["route_rl"]["verdict"] == "baseline"
    assert s_rb["axes"]["route_rl"]["delta"] is None


def test_score_wilson_confirmed_only_and_score_min_max_roundtrip(tmp_path: Path) -> None:
    rows = _make_trials(
        axis="route_rl",
        session_id="s1",
        condition="c1",
        policy_id="p1",
        start_ts=100.0,
        outcomes=[("pending", "")] * 4 + [("unknown", "unclear")] * 6,
        trial_prefix="r",
        evidence_prefix="er",
    ) + _make_trials(
        axis="combat_rl",
        session_id="s1",
        condition="c1",
        policy_id="p1",
        start_ts=200.0,
        outcomes=(
            [("success", "kill")] * 10
            + [("failure", "death")] * 5
            + [("unknown", "unclear")] * 3
            + [("pending", "")] * 2
        ),
        trial_prefix="c",
        evidence_prefix="ec",
    )
    _write_lines(tmp_path, rows)
    summary = exam.evaluate(tmp_path)
    _assert_valid_summary_shape(summary)
    assert exam.read_summary(tmp_path) == summary

    route = summary["axes"]["route_rl"]
    assert route["samples"] == 10
    assert route["score"] is None
    assert route["ci_low"] is None
    assert route["ci_high"] is None
    assert route["score_min"] == 0.0
    assert route["score_max"] == 100.0
    assert route["delta"] is None
    assert route["verdict"] == "insufficient"

    combat = summary["axes"]["combat_rl"]
    assert combat["samples"] == 20
    assert combat["successes"] == 10
    assert combat["failures"] == 5
    assert combat["unknown"] == 3
    assert combat["pending"] == 2
    assert combat["score"] == round((10.0 / 15.0) * 100.0, 4)
    expected_low, expected_high = exam._wilson_interval_pct(10, 15)
    assert combat["ci_low"] == round(expected_low, 4)
    assert combat["ci_high"] == round(expected_high, 4)
    assert combat["score_min"] == 50.0
    assert combat["score_max"] == 75.0
    assert combat["delta"] is None
    assert combat["verdict"] == "insufficient"


def test_multi_session_independence_for_claims_and_one_session_inconclusive(tmp_path: Path) -> None:
    one_each_dir = tmp_path / "one_each"
    rows_one = _make_trials(
        axis="route_rl",
        session_id="s1",
        condition="c1",
        policy_id="p1",
        start_ts=100.0,
        outcomes=[("success", "exit")] * 2 + [("failure", "stuck")] * 18,
        trial_prefix="p1",
        evidence_prefix="e1",
    ) + _make_trials(
        axis="route_rl",
        session_id="s2",
        condition="c1",
        policy_id="p2",
        start_ts=300.0,
        outcomes=[("success", "exit")] * 18 + [("failure", "stuck")] * 2,
        trial_prefix="p2",
        evidence_prefix="e2",
    )
    _write_lines(one_each_dir, rows_one)
    s_one = exam.evaluate(one_each_dir)
    _assert_valid_summary_shape(s_one)
    assert s_one["compared_at"] is not None
    assert s_one["axes"]["route_rl"]["delta"] == 80.0
    assert s_one["axes"]["route_rl"]["verdict"] == "inconclusive"

    two_vs_one_dir = tmp_path / "two_vs_one"
    rows_two_one = _make_multi_session_trials(
        axis="combat_rl",
        session_ids=["s1a", "s1b"],
        condition="c1",
        policy_id="p1",
        start_ts=100.0,
        outcomes=[("success", "kill")] * 18 + [("failure", "death")] * 2,
        trial_prefix="p1",
        evidence_prefix="e1",
    ) + _make_trials(
        axis="combat_rl",
        session_id="s2a",
        condition="c1",
        policy_id="p2",
        start_ts=300.0,
        outcomes=[("success", "kill")] * 2 + [("failure", "death")] * 18,
        trial_prefix="p2",
        evidence_prefix="e2",
    )
    _write_lines(two_vs_one_dir, rows_two_one)
    s_two_one = exam.evaluate(two_vs_one_dir)
    assert s_two_one["compared_at"] is not None
    assert s_two_one["axes"]["combat_rl"]["delta"] == -80.0
    assert s_two_one["axes"]["combat_rl"]["verdict"] == "inconclusive"

    shared_sess_dir = tmp_path / "shared_session"
    rows_shared = _make_multi_session_trials(
        axis="route_rl",
        session_ids=["s1", "s_shared"],
        condition="c1",
        policy_id="p1",
        start_ts=100.0,
        outcomes=[("success", "exit")] * 2 + [("failure", "stuck")] * 18,
        trial_prefix="p1",
        evidence_prefix="e1",
    ) + _make_multi_session_trials(
        axis="route_rl",
        session_ids=["s_shared", "s3"],
        condition="c1",
        policy_id="p2",
        start_ts=300.0,
        outcomes=[("success", "exit")] * 18 + [("failure", "stuck")] * 2,
        trial_prefix="p2",
        evidence_prefix="e2",
    ) + _make_multi_session_trials(
        axis="combat_rl",
        session_ids=["c1", "c_shared"],
        condition="c1",
        policy_id="p1",
        start_ts=100.0,
        outcomes=[("success", "kill")] * 18 + [("failure", "death")] * 2,
        trial_prefix="cp1",
        evidence_prefix="ce1",
    ) + _make_multi_session_trials(
        axis="combat_rl",
        session_ids=["c_shared", "c3"],
        condition="c1",
        policy_id="p2",
        start_ts=300.0,
        outcomes=[("success", "kill")] * 2 + [("failure", "death")] * 18,
        trial_prefix="cp2",
        evidence_prefix="ce2",
    )
    _write_lines(shared_sess_dir, rows_shared)
    s_shared = exam.evaluate(shared_sess_dir)
    assert s_shared["compared_at"] is not None
    assert s_shared["axes"]["route_rl"]["delta"] == 80.0
    assert s_shared["axes"]["route_rl"]["verdict"] == "inconclusive"
    assert s_shared["axes"]["combat_rl"]["delta"] == -80.0
    assert s_shared["axes"]["combat_rl"]["verdict"] == "inconclusive"

    independent_dir = tmp_path / "independent_multi"
    rows_indep = _make_multi_session_trials(
        axis="route_rl",
        session_ids=["s1", "s2"],
        condition="c1",
        policy_id="p1",
        start_ts=100.0,
        outcomes=[("success", "exit")] * 2 + [("failure", "stuck")] * 18,
        trial_prefix="p1",
        evidence_prefix="e1",
    ) + _make_multi_session_trials(
        axis="route_rl",
        session_ids=["s3", "s4"],
        condition="c1",
        policy_id="p2",
        start_ts=300.0,
        outcomes=[("success", "exit")] * 18 + [("failure", "stuck")] * 2,
        trial_prefix="p2",
        evidence_prefix="e2",
    ) + _make_multi_session_trials(
        axis="combat_rl",
        session_ids=["c1", "c2"],
        condition="c1",
        policy_id="p1",
        start_ts=100.0,
        outcomes=[("success", "kill")] * 18 + [("failure", "death")] * 2,
        trial_prefix="cp1",
        evidence_prefix="ce1",
    ) + _make_multi_session_trials(
        axis="combat_rl",
        session_ids=["c3", "c4"],
        condition="c1",
        policy_id="p2",
        start_ts=300.0,
        outcomes=[("success", "kill")] * 2 + [("failure", "death")] * 18,
        trial_prefix="cp2",
        evidence_prefix="ce2",
    )
    _write_lines(independent_dir, rows_indep)
    s_indep = exam.evaluate(independent_dir)
    _assert_valid_summary_shape(s_indep)
    assert s_indep["compared_at"] is not None
    assert s_indep["axes"]["route_rl"]["delta"] == 80.0
    assert s_indep["axes"]["route_rl"]["verdict"] == "improved"
    assert s_indep["axes"]["combat_rl"]["delta"] == -80.0
    assert s_indep["axes"]["combat_rl"]["verdict"] == "regressed"
