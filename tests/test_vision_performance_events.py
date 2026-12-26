import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from play_runtime.vision_meta_rl import META_AXES
from play_runtime.vision_performance_events import (
    FAILURE_EVIDENCE,
    SUCCESS_EVIDENCE_BY_AXIS,
    VisionPerformanceEventCollector,
    events_path,
    make_evidence_id,
    stable_condition_hash,
    stable_policy_id,
)


def _read_rows(root: Path) -> list[dict]:
    path = events_path(root)
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_schema_inactive_guard_and_utf8_jsonl(tmp_path):
    inactive = VisionPerformanceEventCollector(
        tmp_path,
        session_id="session_20261226T000000Z_000001_abcdef",
        pure_vision_ai=False,
        active=True,
    )
    assert inactive.open_trial(axis="route_rl", condition=stable_condition_hash(difficulty="t1", task="exit", area="zone_a")) is None
    assert not events_path(tmp_path).exists()

    not_active = VisionPerformanceEventCollector(
        tmp_path,
        session_id="session_20261226T000000Z_000002_abcdef",
        pure_vision_ai=True,
        active=False,
    )
    assert not_active.open_trial(axis="combat_rl", condition=stable_condition_hash(difficulty="t1", task="combat", area="zone_a")) is None
    assert not events_path(tmp_path).exists()

    now = [1700000000.5]
    collector = VisionPerformanceEventCollector(
        tmp_path,
        session_id="session_20261226T000000Z_000003_abcdef",
        pure_vision_ai=True,
        active=True,
        model_id="ed23b488db07d5c1",
        clock=lambda: now[0],
        mono_clock=lambda: 10.0,
    )
    cond = stable_condition_hash(difficulty="tier_1", task="exit_transition", area="act2_deshar")
    pending = collector.open_trial(axis="route_rl", condition=cond, trial_id="trial_1")
    assert pending is not None
    now[0] = 1700000002.25
    final = collector.finalize_trial(
        trial_id="trial_1",
        outcome="success",
        evidence="exit",
        evidence_id=make_evidence_id("route_exit", "trial_1"),
    )
    assert final is not None
    rows = _read_rows(tmp_path)
    assert len(rows) == 2
    expected_keys = {
        "version",
        "axis",
        "session_id",
        "trial_id",
        "evidence_id",
        "condition",
        "policy_id",
        "ts",
        "outcome",
        "evidence",
    }
    for row in rows:
        assert set(row.keys()) == expected_keys
        assert type(row["version"]) is int and row["version"] == 1
        assert row["axis"] in META_AXES
        assert isinstance(row["ts"], float)
    assert rows[0]["outcome"] == "pending"
    assert rows[1]["outcome"] == "success"
    assert rows[1]["evidence"] == "exit"
    assert rows[0]["trial_id"] == rows[1]["trial_id"] == "trial_1"
    assert rows[0]["policy_id"] == rows[1]["policy_id"]
    assert rows[0]["condition"] == rows[1]["condition"] == cond
    assert rows[1]["ts"] >= rows[0]["ts"]


def test_pending_first_at_most_one_final_and_clock_monotonicity(tmp_path):
    now = [1700000100.0]
    collector = VisionPerformanceEventCollector(
        tmp_path,
        session_id="sess_order_1",
        pure_vision_ai=True,
        active=True,
        model_id="mhash1234",
        clock=lambda: now[0],
    )
    cond = stable_condition_hash(difficulty="t1", task="combat", area="map_a")
    assert collector.finalize_trial(
        trial_id="missing_trial",
        outcome="success",
        evidence="kill",
        evidence_id="ev_orphan_1",
    ) is None
    assert _read_rows(tmp_path) == []

    collector.open_trial(axis="combat_rl", condition=cond, trial_id="t_combat_1")
    now[0] = 1700000090.0
    first_final = collector.finalize_trial(
        trial_id="t_combat_1",
        outcome="success",
        evidence="kill",
        evidence_id="ev_kill_1",
    )
    assert first_final is not None
    assert first_final["ts"] >= 1700000100.0

    second_final = collector.finalize_trial(
        trial_id="t_combat_1",
        outcome="failure",
        evidence="death",
        evidence_id="ev_death_dup",
    )
    assert second_final is None
    rows = _read_rows(tmp_path)
    assert len(rows) == 2
    assert [r["outcome"] for r in rows] == ["pending", "success"]


def test_evidence_taxonomy_and_forgery_downgrade(tmp_path):
    collector = VisionPerformanceEventCollector(
        tmp_path,
        session_id="sess_tax_1",
        pure_vision_ai=True,
        active=True,
        model_id="mhash5678",
    )
    cond = stable_condition_hash(difficulty="t2", task="mixed", area="map_b")
    idx = 0
    for axis, valid_evidences in SUCCESS_EVIDENCE_BY_AXIS.items():
        for ev in sorted(valid_evidences):
            idx += 1
            tid = f"ok_s_{idx}"
            collector.open_trial(axis=axis, condition=cond, trial_id=tid)
            res = collector.finalize_trial(
                trial_id=tid,
                outcome="success",
                evidence=ev,
                evidence_id=f"ev_ok_s_{idx}",
            )
            assert res is not None and res["outcome"] == "success" and res["evidence"] == ev

    for ev in sorted(FAILURE_EVIDENCE):
        idx += 1
        tid = f"ok_f_{idx}"
        collector.open_trial(axis="combat_rl", condition=cond, trial_id=tid)
        res = collector.finalize_trial(
            trial_id=tid,
            outcome="failure",
            evidence=ev,
            evidence_id=f"ev_ok_f_{idx}",
        )
        assert res is not None and res["outcome"] == "failure" and res["evidence"] == ev

    forged_cases = [
        ("route_rl", "success", "kill"),
        ("route_rl", "success", "repeated_move"),
        ("combat_rl", "success", "exit"),
        ("combat_rl", "success", "self_reward"),
        ("atlas_loop_rl", "success", "loot_pickup"),
        ("trade_craft_rl", "success", "timer_tick"),
        ("build_research_rl", "success", "attempt_count"),
        ("combat_rl", "failure", "low_score"),
        ("route_rl", "unknown", "C:\\Users\\secret\\KakaoClient.txt"),
    ]
    for axis, outcome, bad_ev in forged_cases:
        idx += 1
        tid = f"forged_{idx}"
        collector.open_trial(axis=axis, condition=cond, trial_id=tid)
        res = collector.finalize_trial(
            trial_id=tid,
            outcome=outcome,
            evidence=bad_ev,
            evidence_id=f"ev_forged_{idx}",
        )
        assert res is not None
        assert res["outcome"] == "unknown"
        assert res["evidence"] == "unconfirmed"

    raw_text = events_path(tmp_path).read_text(encoding="utf-8")
    assert "KakaoClient" not in raw_text
    assert "Users" not in raw_text


def test_condition_hash_fixed_policy_id_and_replay_dedup(tmp_path):
    c1 = stable_condition_hash(difficulty="Tier 5", task="Map Clear", area="  Act3_Jungle  ")
    c2 = stable_condition_hash(difficulty="tier 5", task="map clear", area="act3_jungle")
    c3 = stable_condition_hash(difficulty="tier 6", task="map clear", area="act3_jungle")
    assert c1 == c2
    assert c1 != c3
    assert "act3" not in c1.lower()
    assert "jungle" not in c1.lower()

    p_fixed = stable_policy_id(model_id="ed23b488db07d5c1", policy_fingerprint="abc123")
    collector_a = VisionPerformanceEventCollector(
        tmp_path,
        session_id="sess_replay_1",
        pure_vision_ai=True,
        active=True,
        model_id="ed23b488db07d5c1",
        policy_id=p_fixed,
    )
    collector_a.open_trial(axis="route_rl", condition=c1, trial_id="t_r1")
    collector_a.finalize_trial(
        trial_id="t_r1",
        outcome="success",
        evidence="exit",
        evidence_id="ev_replay_same_1",
    )
    collector_a.open_trial(axis="combat_rl", condition=c1, trial_id="t_c1")
    collector_a.finalize_trial(
        trial_id="t_c1",
        outcome="success",
        evidence="kill",
        evidence_id="ev_replay_same_2",
    )

    rows_before = _read_rows(tmp_path)
    assert len(rows_before) == 4
    assert len({r["policy_id"] for r in rows_before}) == 1
    assert rows_before[0]["policy_id"] == p_fixed

    collector_b = VisionPerformanceEventCollector(
        tmp_path,
        session_id="sess_replay_1",
        pure_vision_ai=True,
        active=True,
        model_id="ed23b488db07d5c1",
        policy_id=p_fixed,
    )
    assert collector_b.open_trial(axis="route_rl", condition=c1, trial_id="t_r1") is None
    collector_b.open_trial(axis="combat_rl", condition=c1, trial_id="t_c2")
    assert collector_b.finalize_trial(
        trial_id="t_c2",
        outcome="success",
        evidence="kill",
        evidence_id="ev_replay_same_2",
    ) is None
    rows_after = _read_rows(tmp_path)
    assert [r["evidence_id"] for r in rows_after].count("ev_replay_same_2") == 1


def test_route_exit_observation_trusted_transition_timeout_and_death(tmp_path):
    mono = [100.0]
    wall = [1700000200.0]
    collector = VisionPerformanceEventCollector(
        tmp_path,
        session_id="sess_route_1",
        pure_vision_ai=True,
        active=True,
        model_id="model_route",
        clock=lambda: wall[0],
        mono_clock=lambda: mono[0],
    )
    assert collector.observe_zone_state(
        zone_key="zone_a",
        zone_kind="field",
        trusted_transition=True,
        deaths_delta=0,
        transition_seq=1,
    ) == []
    assert _read_rows(tmp_path) == []

    tid = collector.note_exit_attempt_acked(
        from_zone_key="zone_a",
        from_zone_kind="field",
        difficulty="tier_1",
        attempt_key="exit_1",
    )
    assert tid is not None
    mono[0] += 1.0
    wall[0] += 1.0
    assert collector.observe_zone_state(
        zone_key="zone_b",
        zone_kind="field",
        trusted_transition=False,
        deaths_delta=0,
        transition_seq=2,
    ) == []
    mono[0] += 1.0
    wall[0] += 1.0
    done = collector.observe_zone_state(
        zone_key="zone_b",
        zone_kind="field",
        trusted_transition=True,
        deaths_delta=0,
        transition_seq=3,
    )
    assert len(done) == 1
    assert done[0]["axis"] == "route_rl"
    assert done[0]["outcome"] == "success"
    assert done[0]["evidence"] == "exit"

    mono[0] += 2.0
    wall[0] += 2.0
    tid2 = collector.note_exit_attempt_acked(
        from_zone_key="zone_b",
        from_zone_kind="field",
        difficulty="tier_1",
        attempt_key="exit_2",
    )
    assert tid2 is not None
    mono[0] += 20.0
    wall[0] += 20.0
    timed_out = collector.observe_zone_state(
        zone_key="zone_b",
        zone_kind="field",
        trusted_transition=False,
        deaths_delta=0,
        transition_seq=3,
    )
    assert len(timed_out) == 1
    assert timed_out[0]["outcome"] == "failure"
    assert timed_out[0]["evidence"] == "timeout"

    mono[0] += 2.0
    wall[0] += 2.0
    tid3 = collector.note_exit_attempt_acked(
        from_zone_key="zone_b",
        from_zone_kind="field",
        difficulty="tier_1",
        attempt_key="exit_3",
    )
    assert tid3 is not None
    mono[0] += 1.0
    wall[0] += 1.0
    died = collector.observe_zone_state(
        zone_key="zone_b",
        zone_kind="field",
        trusted_transition=False,
        deaths_delta=1,
        transition_seq=3,
    )
    assert len(died) == 1
    assert died[0]["outcome"] == "failure"
    assert died[0]["evidence"] == "death"


def test_combat_observation_ack_same_target_xp_death_and_anti_cumulative(tmp_path):
    mono = [200.0]
    wall = [1700000500.0]
    collector = VisionPerformanceEventCollector(
        tmp_path,
        session_id="sess_combat_1",
        pure_vision_ai=True,
        active=True,
        model_id="model_combat",
        clock=lambda: wall[0],
        mono_clock=lambda: mono[0],
    )
    assert collector.observe_combat_state(
        zone_key="zone_c",
        zone_kind="field",
        enemy_count=0,
        healthbar_count=0,
        target_xy=None,
        xp_fill=0.40,
        deaths_delta=0,
    ) is None
    assert _read_rows(tmp_path) == []

    assert collector.note_combat_action_acked(
        action="attack_burst",
        zone_key="zone_c",
        zone_kind="field",
        target_xy=(0.6, 0.4),
        had_target=False,
        had_healthbar=False,
        enemy_count=0,
        hp_ratio=0.95,
        xp_fill=0.40,
        attempt_key="idle_atk",
    ) is None

    t1 = collector.note_combat_action_acked(
        action="attack_burst",
        zone_key="zone_c",
        zone_kind="field",
        target_xy=(0.6, 0.4),
        had_target=True,
        had_healthbar=True,
        enemy_count=1,
        hp_ratio=0.95,
        xp_fill=0.40,
        attempt_key="atk_1",
    )
    assert t1 is not None
    mono[0] += 0.5
    wall[0] += 0.5
    assert collector.observe_combat_state(
        zone_key="zone_c",
        zone_kind="field",
        enemy_count=0,
        healthbar_count=0,
        target_xy=None,
        xp_fill=0.40,
        deaths_delta=0,
    ) is None
    mono[0] += 7.0
    wall[0] += 7.0
    unconfirmed = collector.observe_combat_state(
        zone_key="zone_c",
        zone_kind="field",
        enemy_count=0,
        healthbar_count=0,
        target_xy=None,
        xp_fill=0.40,
        deaths_delta=0,
    )
    assert unconfirmed is not None
    assert unconfirmed["outcome"] == "unknown"
    assert unconfirmed["evidence"] == "unconfirmed"

    t2 = collector.note_combat_action_acked(
        action="kite_attack",
        zone_key="zone_c",
        zone_kind="field",
        target_xy=(0.55, 0.42),
        had_target=True,
        had_healthbar=True,
        enemy_count=1,
        hp_ratio=0.90,
        xp_fill=0.40,
        attempt_key="atk_2",
    )
    assert t2 is not None
    mono[0] += 0.5
    wall[0] += 0.5
    assert collector.observe_combat_state(
        zone_key="zone_c",
        zone_kind="field",
        enemy_count=1,
        healthbar_count=1,
        target_xy=(0.55, 0.42),
        xp_fill=0.42,
        deaths_delta=0,
    ) is None
    mono[0] += 0.5
    wall[0] += 0.5
    killed = collector.observe_combat_state(
        zone_key="zone_c",
        zone_kind="field",
        enemy_count=0,
        healthbar_count=0,
        target_xy=None,
        xp_fill=0.42,
        deaths_delta=0,
    )
    assert killed is not None
    assert killed["outcome"] == "success"
    assert killed["evidence"] == "kill"

    t3 = collector.note_combat_action_acked(
        action="attack_burst",
        zone_key="zone_c",
        zone_kind="field",
        target_xy=(0.62, 0.40),
        had_target=True,
        had_healthbar=True,
        enemy_count=1,
        hp_ratio=0.80,
        xp_fill=0.42,
        attempt_key="atk_3",
    )
    assert t3 is not None
    mono[0] += 0.5
    wall[0] += 0.5
    assert collector.observe_combat_state(
        zone_key="zone_c",
        zone_kind="field",
        enemy_count=0,
        healthbar_count=0,
        target_xy=None,
        xp_fill=0.42,
        deaths_delta=0,
    ) is None
    mono[0] += 0.5
    wall[0] += 0.5
    death_row = collector.observe_combat_state(
        zone_key="zone_c",
        zone_kind="field",
        enemy_count=1,
        healthbar_count=1,
        target_xy=(0.62, 0.40),
        xp_fill=0.42,
        deaths_delta=1,
    )
    assert death_row is not None
    assert death_row["outcome"] == "failure"
    assert death_row["evidence"] == "death"


def test_atlas_quest_and_map_clear_observations(tmp_path):
    mono = [300.0]
    wall = [1700001000.0]
    collector = VisionPerformanceEventCollector(
        tmp_path,
        session_id="sess_atlas_1",
        pure_vision_ai=True,
        active=True,
        model_id="model_atlas",
        clock=lambda: wall[0],
        mono_clock=lambda: mono[0],
    )
    started = collector.observe_quest_state(
        active_quest_id="qhash_1",
        completed_quest=None,
        zone_key="act2_deshar",
    )
    assert len(started) == 1 and started[0]["outcome"] == "pending"

    mono[0] += 5.0
    wall[0] += 5.0
    completed = collector.observe_quest_state(
        active_quest_id=None,
        completed_quest={
            "verified": True,
            "completed": True,
            "quest_id": "qhash_1",
            "event_id": "qev_1",
        },
        zone_key="act2_deshar",
    )
    assert len(completed) == 1
    assert completed[0]["axis"] == "atlas_loop_rl"
    assert completed[0]["outcome"] == "success"
    assert completed[0]["evidence"] == "quest"

    dup_completed = collector.observe_quest_state(
        active_quest_id=None,
        completed_quest={
            "verified": True,
            "completed": True,
            "quest_id": "qhash_1",
            "event_id": "qev_1",
        },
        zone_key="act2_deshar",
    )
    assert dup_completed == []

    assert collector.note_map_entry_confirmed(
        from_zone_kind="hideout",
        to_zone_key="map_strand",
        to_zone_kind="field",
        trusted_transition=False,
        committed_portal_entry=True,
        entry_key="entry_untrusted",
    ) is None

    map_tid = collector.note_map_entry_confirmed(
        from_zone_kind="hideout",
        to_zone_key="map_strand",
        to_zone_kind="field",
        trusted_transition=True,
        committed_portal_entry=True,
        entry_key="entry_1",
    )
    assert map_tid is not None
    mono[0] += 10.0
    wall[0] += 10.0
    cleared = collector.observe_map_run_state(
        zone_key="map_strand",
        zone_kind="field",
        map_clear_verified=True,
        clear_event_key="clear_1",
    )
    assert cleared is not None
    assert cleared["outcome"] == "success"
    assert cleared["evidence"] == "map_clear"


def test_async_evaluate_interval_only_if_changed_end_session_and_defensive_exceptions(tmp_path, monkeypatch):
    mono = [1000.0]
    wall = [1700002000.0]
    calls = []
    started_ev = threading.Event()
    release_ev = threading.Event()

    def slow_eval(root):
        calls.append(Path(root))
        started_ev.set()
        release_ev.wait(timeout=2.0)

    monkeypatch.setitem(
        sys.modules,
        "play_runtime.vision_performance_exam",
        SimpleNamespace(evaluate=slow_eval),
    )

    collector = VisionPerformanceEventCollector(
        tmp_path,
        session_id="sess_eval_1",
        pure_vision_ai=True,
        active=True,
        model_id="model_eval",
        clock=lambda: wall[0],
        mono_clock=lambda: mono[0],
    )
    assert collector.maybe_schedule_evaluate() is False
    mono[0] += 120.0
    assert collector.maybe_schedule_evaluate() is False

    cond = stable_condition_hash(difficulty="t1", task="exit", area="zone_e")
    collector.open_trial(axis="route_rl", condition=cond, trial_id="t_open_1")
    t0 = time.monotonic()
    scheduled = collector.maybe_schedule_evaluate()
    assert scheduled is True
    assert (time.monotonic() - t0) < 0.5
    assert started_ev.wait(timeout=1.0)
    release_ev.set()
    collector.wait_for_evaluate(timeout=2.0)
    assert calls == [tmp_path]

    mono[0] += 30.0
    wall[0] += 30.0
    collector.open_trial(axis="combat_rl", condition=cond, trial_id="t_open_2")
    assert collector.maybe_schedule_evaluate() is False

    mono[0] += 35.0
    wall[0] += 35.0
    started_ev.clear()
    release_ev.set()
    assert collector.maybe_schedule_evaluate() is True
    collector.wait_for_evaluate(timeout=2.0)
    assert len(calls) == 2

    assert collector.end_session(wait_timeout=2.0) != []
    assert len(calls) == 3
    rows = _read_rows(tmp_path)
    final_by_tid = {r["trial_id"]: r for r in rows if r["outcome"] != "pending"}
    assert final_by_tid["t_open_1"]["outcome"] == "unknown"
    assert final_by_tid["t_open_1"]["evidence"] == "session_end"
    assert final_by_tid["t_open_2"]["outcome"] == "unknown"
    assert final_by_tid["t_open_2"]["evidence"] == "session_end"

    assert collector.end_session(wait_timeout=2.0) == []
    assert len(calls) == 3

    def exploding_eval(_root):
        raise RuntimeError("grader exploded")

    monkeypatch.setitem(
        sys.modules,
        "play_runtime.vision_performance_exam",
        SimpleNamespace(evaluate=exploding_eval),
    )
    collector2 = VisionPerformanceEventCollector(
        tmp_path,
        session_id="sess_eval_2",
        pure_vision_ai=True,
        active=True,
        model_id="model_eval",
        clock=lambda: wall[0],
        mono_clock=lambda: mono[0],
    )
    collector2.open_trial(axis="route_rl", condition=cond, trial_id="t_boom_1")
    collector2.end_session(wait_timeout=2.0)


def test_end_to_end_integration_with_sibling_vision_performance_exam(tmp_path):
    from play_runtime import vision_performance_exam

    mono = [500.0]
    wall = [1700003000.0]
    collector = VisionPerformanceEventCollector(
        tmp_path,
        session_id="sess_e2e_1",
        pure_vision_ai=True,
        active=True,
        model_id="ed23b488db07d5c1",
        policy_id="pol_fixed_checkpoint_1",
        clock=lambda: wall[0],
        mono_clock=lambda: mono[0],
    )
    for idx in range(20):
        tid = collector.note_exit_attempt_acked(
            from_zone_key="act2_deshar",
            from_zone_kind="field",
            difficulty="tier_1",
            attempt_key=f"e2e_exit_{idx}",
        )
        assert tid is not None
        mono[0] += 1.0
        wall[0] += 1.0
        collector.observe_zone_state(
            zone_key="act2_spires",
            zone_kind="field",
            trusted_transition=True,
            deaths_delta=0,
            transition_seq=idx + 1,
        )
        mono[0] += 1.0
        wall[0] += 1.0

    collector.end_session(wait_timeout=3.0)
    latest = vision_performance_exam.read_summary(tmp_path)
    assert latest["version"] == 1
    assert latest["axes"]["route_rl"]["samples"] == 20
    assert latest["axes"]["route_rl"]["successes"] == 20
    assert latest["axes"]["route_rl"]["verdict"] == "baseline"
    assert latest["axes"]["trade_craft_rl"]["samples"] == 0
    assert latest["axes"]["build_research_rl"]["samples"] == 0


def test_xp_flicker_and_training_subdir_and_nan_ts_defensive(tmp_path):
    training_root = tmp_path / "training"
    mono = [400.0]
    wall = [1700004000.0]
    collector = VisionPerformanceEventCollector(
        training_root,
        session_id="sess_xp_flicker_1",
        pure_vision_ai=True,
        active=True,
        model_id="m_xp",
        clock=lambda: wall[0],
        mono_clock=lambda: mono[0],
    )
    assert events_path(training_root) == training_root / "vision_performance" / "events.jsonl"

    t1 = collector.note_combat_action_acked(
        action="attack_burst",
        zone_key="zone_x",
        zone_kind="field",
        target_xy=(0.55, 0.42),
        had_target=True,
        had_healthbar=True,
        enemy_count=1,
        hp_ratio=0.95,
        xp_fill=0.40,
        attempt_key="k1",
    )
    assert t1 is not None
    mono[0] += 0.5
    wall[0] += 0.5
    killed = collector.observe_combat_state(
        zone_key="zone_x",
        zone_kind="field",
        enemy_count=0,
        healthbar_count=0,
        target_xy=None,
        xp_fill=0.42,
        deaths_delta=0,
    )
    assert killed is not None and killed["outcome"] == "success" and killed["evidence"] == "kill"

    t2 = collector.note_combat_action_acked(
        action="attack_burst",
        zone_key="zone_x",
        zone_kind="field",
        target_xy=(0.58, 0.41),
        had_target=True,
        had_healthbar=True,
        enemy_count=1,
        hp_ratio=0.95,
        xp_fill=0.40,
        attempt_key="k2",
    )
    assert t2 is not None
    mono[0] += 0.5
    wall[0] += 0.5
    assert collector.observe_combat_state(
        zone_key="zone_x",
        zone_kind="field",
        enemy_count=0,
        healthbar_count=0,
        target_xy=None,
        xp_fill=0.42,
        deaths_delta=0,
    ) is None

    nan_row = collector.open_trial(
        axis="route_rl",
        condition=stable_condition_hash(difficulty="t1", task="exit", area="zone_x"),
        trial_id="t_nan",
        ts=float("nan"),
    )
    assert nan_row is not None and isinstance(nan_row["ts"], float) and nan_row["ts"] > 0.0
    collector.end_session(wait_timeout=2.0)


def test_vision_session_caller_has_no_fabricated_positive_outcomes_and_wires_collector():
    src = (Path(__file__).resolve().parent.parent / "play_runtime" / "vision_session.py").read_text(encoding="utf-8")
    assert "VisionPerformanceEventCollector" in src
    assert "end_session" in src
    for bad in (
        "currency_delta_exalted=float(_arl_delta_pickups) * 0.5",
        "restocked_count=2",
        'stashed_count=1 if _h_action == "stash_loot" else 0',
        "profitable_craft_or_upgrade=True",
        "profitable_craft_or_upgrade=(_curr_delta_exalt > 0.0 or _tb_delta_pickups > 0)",
        "clear_speed_delta=0.10, survival_delta=0.10",
        "min(0.5, _tb_delta_pickups * 0.15)",
    ):
        assert bad not in src
