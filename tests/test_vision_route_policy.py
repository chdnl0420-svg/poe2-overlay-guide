from pathlib import Path
import json

from play_runtime.vision_route_policy import (
    ROUTE_ACTION_DIM,
    ROUTE_ACTION_SCHEMA,
    ROUTE_INPUT_SCHEMA,
    ROUTE_OBS_DIM,
    RouteCandidateMetrics,
    RoutePolicyWorker,
    evaluate_route_candidate,
    load_route_policy,
)

MODEL_HASH = "a" * 64


def _obs(val: float = 0.5):
    return [val] * ROUTE_OBS_DIM


def _mask(*indices):
    m = [False] * ROUTE_ACTION_DIM
    for idx in indices:
        m[idx] = True
    return m


def test_single_legal_direction_is_forced_and_not_learnable(tmp_path):
    worker = RoutePolicyWorker(tmp_path, MODEL_HASH)
    res = worker.request({"op": "route_act", "obs": _obs(), "mask": _mask(3)})
    assert res["ok"] is True
    assert res["action"] == 3
    assert res["learnable"] is False
    assert res["legal_count"] == 1

    # Trying to learn from a forced single-direction decision must be rejected
    learn = worker.request(
        {
            "op": "route_learn",
            "decisions": [
                {
                    "obs": _obs(),
                    "mask": _mask(3),
                    "next_obs": _obs(0.6),
                    "action": 3,
                    "old_logprob": res["old_logprob"],
                    "policy_id": res["policy_id"],
                }
            ],
            "rewards": [{"reward": 1.0}],
        }
    )
    assert learn == {"ok": False}


def test_route_act_learn_persists_policy_with_sha256_and_changes_probability(tmp_path):
    worker = RoutePolicyWorker(tmp_path, MODEL_HASH)
    mask = _mask(0, 2, 5)
    act = worker.request({"op": "route_act", "obs": _obs(0.4), "mask": mask})
    assert act["ok"] is True
    assert act["learnable"] is True
    assert act["legal_count"] == 3
    assert mask[act["action"]] is True

    learn = worker.request(
        {
            "op": "route_learn",
            "decisions": [
                {
                    "obs": _obs(0.4),
                    "mask": mask,
                    "next_obs": _obs(0.5),
                    "action": act["action"],
                    "old_logprob": act["old_logprob"],
                    "policy_id": act["policy_id"],
                }
            ],
            "rewards": [{"reward": 1.5}],
        }
    )
    assert learn["ok"] is True
    assert learn["after"] > learn["before"]
    assert learn["policy_id"] != act["policy_id"]

    # Policy file is isolated under ppo_route_experiment and passes SHA256 reload
    policy_path = tmp_path / "ppo_route_experiment" / MODEL_HASH / "policy.json"
    assert policy_path.is_file()
    reloaded = load_route_policy(policy_path, MODEL_HASH)
    assert reloaded.policy_id == learn["policy_id"]

    # Tampering with policy.json must fail SHA256 verification
    raw = json.loads(policy_path.read_text(encoding="utf-8"))
    raw["actor_bias"][0] += 0.123
    policy_path.write_text(json.dumps(raw), encoding="utf-8")
    try:
        load_route_policy(policy_path, MODEL_HASH)
        assert False, "tampered policy must raise ValueError"
    except ValueError:
        pass


def test_evaluate_route_candidate_enforces_safety_and_sample_gates():
    base = RouteCandidateMetrics(
        eval_set_id="eval_v1",
        sessions=("s1", "s2"),
        sample_count=30,
        new_progress_dist=100.0,
        arrivals=5,
        avg_arrival_sec=18.0,
        loop_ratio=0.15,
        lost_count=2,
        evade_false_penalty=0,
        deaths=0,
        safety_regressions=0,
        input_guard_failures=0,
    )

    good = RouteCandidateMetrics(
        eval_set_id="eval_v1",
        sessions=("s1", "s2"),
        sample_count=30,
        new_progress_dist=140.0,
        arrivals=7,
        avg_arrival_sec=15.0,
        loop_ratio=0.10,
        lost_count=1,
        evade_false_penalty=0,
        deaths=0,
        safety_regressions=0,
        input_guard_failures=0,
    )
    ok = evaluate_route_candidate("h0", "h1", base, good, min_samples=20)
    assert ok.promoted is True
    assert ok.reject_reasons == ()
    assert ok.input_schema == ROUTE_INPUT_SCHEMA
    assert ok.action_schema == ROUTE_ACTION_SCHEMA

    unsafe = RouteCandidateMetrics(
        eval_set_id="eval_v1",
        sessions=("s1", "s2"),
        sample_count=10,
        new_progress_dist=150.0,
        arrivals=8,
        avg_arrival_sec=14.0,
        loop_ratio=0.10,
        lost_count=1,
        evade_false_penalty=0,
        deaths=1,
        safety_regressions=1,
        input_guard_failures=1,
    )
    bad = evaluate_route_candidate("h0", "h2", base, unsafe, min_samples=20)
    assert bad.promoted is False
    for expected in ("insufficient_samples", "safety_regression", "death_increase", "input_guard_failure"):
        assert expected in bad.reject_reasons
